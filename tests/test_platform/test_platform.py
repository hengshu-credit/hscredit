"""验证平台 API、实际分析语义、持久化以及可下载模型的预测一致性。"""

import io
import time

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

from hscredit.web import create_app, launch
from hscredit.web.storage import Workspace


@pytest.fixture
def frame():
    rng = np.random.default_rng(52)
    x = rng.normal(size=240)
    y = (x + rng.normal(scale=0.4, size=240) > 0.25).astype(int)
    return pd.DataFrame({"评分": x, "渠道": np.where(x > 0, "线上", "线下"), "空字段": np.nan, "日期": pd.date_range("2025-01-01", periods=240), "金额": rng.integers(100, 10000, 240), "逾期天数": np.where(y, 30, 0), "标签": y})


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as value:
        yield value


def upload(client, frame, name="测试数据"):
    response = client.post("/api/datasets", files={"file": ("data.csv", frame.to_csv(index=False).encode("utf-8-sig"), "text/csv")}, data={"name": name})
    assert response.status_code == 200, response.text
    return response.json()


def run_job(client, identifier, kind, **kwargs):
    response = client.post("/api/jobs", json={"dataset_id": identifier, "kind": kind, "target": "标签", "positive_label": 1, "features": ["评分", "渠道"], **kwargs})
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"成功", "失败"}:
            assert job["status"] == "成功", job.get("message", job)
            return job
        time.sleep(0.05)
    pytest.fail("后台任务超时")


def test_dataset_round_trip_preview_schema_and_persistence(client, frame, tmp_path):
    dataset = upload(client, frame, "<数据集>")
    assert dataset["rows"] == len(frame)
    columns = {c["name"]: c for c in dataset["columns"]}
    assert columns["日期"]["kind"] == "date"
    assert columns["标签"]["unique"] == 2
    assert columns["空字段"]["missing"] == len(frame)
    result = client.get(f"/api/datasets/{dataset['id']}/preview", params={"query": "线上", "page_size": 7}).json()
    assert len(result["rows"]) == 7
    assert result["total"] == int((frame["渠道"] == "线上").sum())
    assert all(row["渠道"] == "线上" for row in result["rows"])
    assert client.patch(f"/api/datasets/{dataset['id']}", json={"name": "新名称"}).status_code == 200
    assert Workspace(tmp_path).list("datasets")[0]["name"] == "新名称"
    assert client.delete(f"/api/datasets/{dataset['id']}").status_code == 200
    assert not Workspace(tmp_path).list("datasets")


@pytest.mark.parametrize("extension", ["xlsx", "parquet"])
def test_dataset_upload_reads_file_stream(client, extension):
    data = pd.DataFrame({"评分": [632, 710], "标签": [1, 0]})
    content = io.BytesIO()
    if extension == "xlsx":
        with pd.ExcelWriter(content, engine="openpyxl") as writer:
            pd.DataFrame({"说明": ["封面"]}).to_excel(writer, index=False)
            data.to_excel(writer, sheet_name="数据", index=False)
    else:
        data.to_parquet(content, index=False)
    response = client.post("/api/datasets", files={"file": ("样本." + extension, content)}, data={"sheet": "数据"})
    assert response.status_code == 200, response.text
    pd.testing.assert_frame_equal(client.app.state.workspace.read_dataset(response.json()["id"]), data)


@pytest.mark.slow
def test_dataset_upload_over_100_mib(client, tmp_path):
    path = tmp_path / "大样本.csv"
    # 重复的文本列易压缩，保留末行标记以确认文件未被截断。
    block = (b"x" * 1023 + b"\n") * 1024
    with path.open("wb") as output:
        output.write(b"field\n")
        for _ in range(101):
            output.write(block)
        output.write(b"last\n")
    with path.open("rb") as source:
        response = client.post("/api/datasets", files={"file": (path.name, source)})
    assert response.status_code == 200, response.text
    data = client.app.state.workspace.read_dataset(response.json()["id"])
    assert len(data) == 101 * 1024 + 1
    assert data["field"].iloc[-1] == "last"


def test_preview_preserves_large_customer_identifiers(client, frame):
    frame["用户编码"] = 19859456400262761 + np.arange(len(frame), dtype=np.int64)
    dataset = upload(client, frame)
    row = client.get(f"/api/datasets/{dataset['id']}/preview").json()["rows"][0]
    assert row["用户编码"] == "19859456400262761"
    stored = client.app.state.workspace.read_dataset(dataset["id"])
    assert stored["用户编码"].iloc[0] == 19859456400262761


def test_import_and_preview_beyond_two_million_rows(client):
    count = 2_000_001
    content = pd.DataFrame({"序号": np.arange(count, dtype=np.int32)}).to_parquet(index=False)
    response = client.post("/api/datasets", files={"file": ("明细.parquet", content)})
    assert response.status_code == 200, response.text
    dataset = response.json()
    assert dataset["rows"] == count
    last = client.get(f"/api/datasets/{dataset['id']}/preview", params={"page": count, "page_size": 1})
    assert last.json() == {"total": count, "rows": [{"序号": count - 1}]}


def test_wide_upload_preview_and_dictionary_keep_all_fields(client):
    fields = [f"x{i}" for i in range(2001)]
    dataset = upload(client, pd.DataFrame([range(len(fields))], columns=fields))
    path = "/api/datasets/" + dataset["id"]
    preview = client.post(path + "/preview", json={"columns": fields})
    assert preview.status_code == 200, preview.text
    assert preview.json()["rows"][0] == dict(zip(fields, range(len(fields))))
    entries = [{"field": field, "name": f"变量{i}"} for i, field in enumerate(fields)]
    saved = client.put(path + "/dictionary", json={"expected_revision": 1, "expected_dictionary_revision": 0, "entries": entries})
    assert saved.status_code == 200 and saved.json()["dictionary"][-1]["field"] == fields[-1]
    exported = client.post(path + "/dictionary/export", json={"entries": entries})
    assert exported.status_code == 200
    assert pd.read_excel(io.BytesIO(exported.content)).iloc[-1, 0] == fields[-1]


def test_explore_preview_uses_selected_version_without_creating_job(client, frame, monkeypatch):
    ws = client.app.state.workspace
    identifier = ws.add_dataset(frame, "探索预览")["id"]
    ws.replace_dataset(identifier, frame.iloc[:10], expected_revision=1, processing={"description": "缩小样本"})
    reads = []
    read_dataset = ws.read_dataset

    def projected_read(identifier, revision, *, columns):
        reads.append((revision, set(columns)))
        return read_dataset(identifier, revision, columns=columns)

    monkeypatch.setattr(ws, "read_dataset", projected_read)
    url = f"/api/datasets/{identifier}/explore-preview"
    config = {"revision": 1, "features": ["评分", "金额"], "group": "渠道", "labels": {"targets": ["标签"]}}
    response = client.post(url, json=config)
    assert response.status_code == 200, response.text
    charts = response.json()
    assert charts["total"] == len(frame)
    assert charts["distributions"][0]["five_number"] == pytest.approx(frame["评分"].quantile([0, 0.25, 0.5, 0.75, 1]))
    assert charts["pairs"][0]["pearson"] == pytest.approx(frame["评分"].corr(frame["金额"]))
    assert charts["target_counts"][0]["坏样本"] == frame["标签"].sum()
    bad = client.post(url, params={"target": "标签", "population": "bad"}, json=config).json()
    assert bad["total"] == frame["标签"].sum()
    pivot = {"rows": ["评分"], "columns": ["金额"], "target": "标签", "population": "bad", "group": "线上"}
    table = client.post(url, json={**config, "pivot": pivot}).json()
    assert table["total"] == len(frame[(frame["标签"] == 1) & (frame["渠道"] == "线上")])
    assert reads == [(1, {"评分", "金额", "渠道", "标签"})] * 3
    assert client.get("/api/jobs").json() == []
    assert not (ws.path("datasets", identifier) / "summary-cache").exists()


def test_target_preview_accepts_tag_operator_dpd_alias(client, frame):
    identifier = client.app.state.workspace.add_dataset(frame, "标签别名验证")["id"]
    response = client.post(
        f"/api/datasets/{identifier}/target-preview",
        json={"tag": "逾期天数", "operator": ">", "dpd": 7},
    )
    assert response.status_code == 200, response.text
    assert response.json()[0]["坏样本"] == int((frame["逾期天数"] > 7).sum())


def test_explore_axis_settings_and_target_bins(client):
    frame = pd.DataFrame({"金额": [1, 2, 3, 4, 5, 6], "期限": [1, 4, 4, 5, 5, 8], "渠道": list("AABABC"), "逾期": [0, 8, 0, 9, 0, 10]})
    identifier = client.app.state.workspace.add_dataset(frame, "分轴目标验证")["id"]
    url = f"/api/datasets/{identifier}/explore-preview"
    body = {"revision": 1, "features": ["金额", "期限", "渠道"], "labels": {"overdue": ["逾期"], "dpds": [7]}, "axis_options": {"金额": {"bins": 2}, "期限": {"bins": 4}, "渠道": {"top_n": 1}}}
    view = client.post(url, params={"target": "逾期_7+"}, json=body).json()
    amount, term, channel = view["distributions"]
    assert [row["样本数"] for row in amount["distribution"]] == [3, 3]
    assert [row["坏样本"] for row in amount["distribution"]] == [1, 2]
    assert [row["坏样本"] for row in channel["distribution"]] == [2, 1]
    assert len(term["distribution"]) == 4
    assert amount["target_boxes"]["坏样本"][2] == 4
    assert {p["label"] for p in view["points"]} == {"好样本", "坏样本"}
    assert list(map(len, view["pairs"][0]["order"])) == [2, 4]
    assert client.post(url, json={**body, "axis_options": {"金额": {"bins": 101}}}).status_code == 422


def test_preview_filters_before_pagination_and_preserves_value_identity(client):
    workspace = client.app.state.workspace
    frame = pd.DataFrame({"编号": np.arange(150) + 2**54, "渠道": [None, "", "缺失值"] * 50, "标签": [True, False] * 75})
    identifier = workspace.add_dataset(frame, "筛选样本")["id"]
    url = f"/api/datasets/{identifier}"
    old_id = str(frame["编号"].iloc[-1])
    workspace.replace_dataset(identifier, frame.assign(渠道="新渠道"), expected_revision=1, processing={"description": "更新渠道"})

    def options(field, query=""):
        return client.get(url + "/preview-values", params={"field": field, "revision": 1, "query": query}).json()

    assert len(options("编号")) == 80
    assert options("编号", old_id) == [old_id]
    assert options("渠道") == [None, "", "缺失值"]
    assert options("渠道", "空字符串") == [""]
    assert client.get(url + "/preview-values", params={"field": "渠道"}).json() == ["新渠道"]
    assert client.get(url + "/preview-values", params={"field": "不存在"}).status_code == 400

    def preview(filters, **kwargs):
        return client.post(url + "/preview", params={"revision": 1, **kwargs}, json={"filters": filters}).json()

    assert preview({"编号": [old_id]})["rows"] == [{"编号": old_id, "渠道": "缺失值", "标签": False}]
    result = preview({"渠道": [None, ""], "标签": ["True"]}, page=2, page_size=7)
    expected = frame.loc[frame["渠道"].isin([None, ""]) & frame["标签"], "编号"]
    assert result["total"] == len(expected)
    assert [row["编号"] for row in result["rows"]] == expected.iloc[7:14].astype(str).tolist()
    response = client.post(url + "/preview?revision=1", json={"filters": {"渠道": [None]}, "query": old_id})
    assert response.json() == {"rows": [], "total": 0}


def test_eda_counts_correlation_and_scatter(client, frame):
    identifier = upload(client, frame)["id"]
    result = client.get(f"/api/datasets/{identifier}/explore", params={"feature": "评分", "other": "金额", "bins": 8}).json()
    assert sum(row["样本数"] for row in result["distribution"]) == len(frame)
    assert len(result["scatter"]) == len(frame)
    corr = result["correlation"]
    idx = corr["columns"].index("评分")
    assert corr["values"][idx][idx] == pytest.approx(1)
    assert client.get(f"/api/datasets/{identifier}/explore", params={"feature": "渠道", "other": "评分"}).status_code == 400


@pytest.mark.parametrize("targets", [[], ["标签"], ["标签", "另一标签"]])
def test_explore_summary_matches_public_summary_and_label_populations(client, frame, targets):
    frame["另一标签"] = np.where(frame["金额"] > 5000, "坏", "好")
    frame.loc[::5, "标签"] = np.nan
    frame.loc[::7, "另一标签"] = None
    frame.loc[::11, "评分"] = np.nan
    identifier = upload(client, frame)["id"]
    workspace = client.app.state.workspace
    stored = workspace.read_dataset(identifier)
    original = stored.copy(deep=True)
    response = client.post(f"/api/datasets/{identifier}/explore", json={"targets": targets, "positive_labels": {name: "坏" if name == "另一标签" else 0 for name in targets}})
    assert response.status_code == 200, response.text
    result = response.json()
    normalized = stored.copy()
    for name in targets:
        normalized[name] = stored[name].eq("坏" if name == "另一标签" else 0).astype(float).where(stored[name].notna())
    expected = normalized.summary(target=targets or None, n_jobs=1)
    if len(targets) > 1:
        assert [c["label"] for c in result["summary_columns"]] == ["统计详情", *targets, "分布详情"]
        field_key, count_key = "统计详情 / 特征名", "统计详情 / 样本数"
        expected.columns = [f"{group} / {name}" for group, name in expected.columns]
        # 不取两个标签有效行的交集；每个标签指标与其单独分析完全一致。
        for name in targets:
            valid = normalized[name].notna()
            single = normalized.loc[valid, ["评分"]].summary(y=normalized.loc[valid, name], n_jobs=1)
            row = next(r for r in result["summary"] if r[field_key] == "评分")
            for metric in ["IV", "KS", "AUC"]:
                assert row[f"{name} / {metric}"] == pytest.approx(single[metric].iat[0])
    else:
        field_key, count_key = "特征名", "样本数"
        assert [c["key"] for c in result["summary_columns"]] == list(expected.columns)
        assert ("AUC" in expected.columns) == bool(targets)
    from hscredit.web.storage import records

    assert result["summary"] == records(expected)
    assert all(row[count_key] == len(frame) for row in result["summary"])
    assert not set(targets).intersection(row[field_key] for row in result["summary"])
    pd.testing.assert_frame_equal(workspace.read_dataset(identifier), original)
    if not targets:
        assert client.get(f"/api/datasets/{identifier}/explore").json()["summary"] == result["summary"]


@pytest.mark.parametrize(
    "config,message",
    [
        ({"targets": ["不存在"]}, "字段"),
        ({"targets": ["标签", "标签"]}, "不重复"),
        ({"targets": ["评分"]}, "两个非空类别"),
        ({"targets": ["空字段"]}, "两个非空类别"),
        ({"targets": ["标签"], "positive_labels": {"标签": 9}}, "坏样本取值"),
        ({"targets": ["标签"], "positive_labels": {"标签": [1]}}, "坏样本取值"),
        ({"positive_labels": {"标签": 1}}, "已选择的标签"),
    ],
)
def test_explore_rejects_invalid_labels(client, frame, config, message):
    identifier = upload(client, frame)["id"]
    response = client.post(f"/api/datasets/{identifier}/explore", json=config)
    assert response.status_code == 400
    assert message in response.json()["detail"]


def test_explore_requires_a_non_label_feature(client):
    identifier = upload(client, pd.DataFrame({"标签": [0, 1, 0, 1]}))["id"]
    response = client.post(f"/api/datasets/{identifier}/explore", json={"targets": ["标签"]})
    assert response.status_code == 400
    assert "非标签字段" in response.json()["detail"]


@pytest.mark.parametrize("method", ["quantile", "uniform", "tree"])
def test_strategy_real_bins_and_rules(client, frame, method):
    identifier = upload(client, frame)["id"]
    job = run_job(client, identifier, "strategy", features=["评分"], method=method, min_lift=1.0)
    result = job["result"]
    bins = next(rows for name, rows in result["tables"].items() if "分箱" in name and rows)
    assert bins
    assert result["tables"]["规则明细"]
    for rule in result["tables"]["规则明细"]:
        assert rule["命中样本数"] >= 10
        assert rule["命中LIFT值"] >= 1
    response = client.get(f"/api/jobs/{job['id']}/files/report.xlsx")
    assert response.content.startswith(b"PK")
    workbook = pd.read_excel(io.BytesIO(response.content), sheet_name=None)
    assert len(workbook) >= 1
    assert "rules.xlsx" in job["artifacts"]


@pytest.mark.parametrize("folds", [3, None])
def test_model_search_holdout_and_export_prediction_semantics(client, frame, tmp_path, folds):
    identifier = upload(client, frame)["id"]
    job = run_job(client, identifier, "model", features=["评分", "渠道", "空字段"], models=["logistic", "random_forest"], cv=folds, search=True, n_iter=2, search_spaces={"logistic": {"C": [0.1, 1]}, "random_forest": {"n_estimators": [10, 20]}})
    result = job["result"]
    scores = result["validation_scores"]
    assert result["cv_scores"] == (scores if folds is not None else {})
    assert len(scores) == 2
    assert result["best_model"] == max(scores, key=scores.get)
    assert all(value > 0.85 for value in scores.values())
    title = "交叉验证" if folds is not None else "训练内单次验证"
    trials = result["tables"][title + "与搜索"]
    assert len(trials) == 4 and all(title + "AUC" in trial for trial in trials)
    assert result["tables"]["模型对比"]
    assert set(result["visuals"]) == {"logistic", "random_forest"}
    for visual in result["visuals"].values():
        assert {image["title"] for image in visual["images"]} == {"ROC", "KS", "LIFT", "混淆矩阵"}
        assert visual["importance"]
        for image in visual["images"]:
            assert client.get(f"/api/jobs/{job['id']}/files/{image['file']}").content.startswith(b"\x89PNG")
    directory = tmp_path / "jobs" / job["id"]
    predictions = pd.read_csv(directory / f"predictions_{result['best_model']}.csv")
    estimator = joblib.load(directory / "model.joblib")
    actual = estimator.predict_proba(frame.loc[predictions["原始行号"], ["评分", "渠道", "空字段"]])[:, 1]
    np.testing.assert_allclose(actual, predictions["坏样本概率"], atol=1e-8)
    from hscredit.web.models import model_catalog

    name = model_catalog()[result["best_model"]]["name"]
    metric = next(r for r in result["tables"][f"{name} / 评估指标"] if r["统计项"] == "AUC")
    assert metric["测试集"] == pytest.approx(roc_auc_score(predictions["真实标签"], actual))
    from sklearn.metrics import auc

    curve = result["curves"][result["best_model"]]
    assert auc(curve["fpr"], curve["tpr"]) == pytest.approx(metric["测试集"])
    unseen = frame.iloc[:2].copy()
    unseen["渠道"] = ["新渠道", None]
    assert np.isfinite(estimator.predict_proba(unseen)).all()
    assert client.get(f"/api/jobs/{job['id']}/files/model.joblib").status_code == 200
    assert client.get(f"/api/jobs/{job['id']}/files/metadata.json").status_code == 404


def test_third_party_preview_is_only_visible_in_running_job_detail(client, frame, monkeypatch):
    from hscredit.web.storage import write_json

    workspace = client.app.state.workspace
    identifier = upload(client, frame)["id"]
    monkeypatch.setattr(client.app.state.jobs, "enqueue", lambda _: None)
    job = client.post("/api/jobs", json=dict(kind="third_party", dataset_id=identifier, target="标签", features=["评分"], pictures=[])).json()
    path = "/api/jobs/" + job["id"]
    workspace.update("jobs", job["id"], status="运行中")
    assert "summary_preview" not in client.get(path).json()
    preview = {"rows": [{"特征名": "评分", "样本数": len(frame)}], "complete": True}
    write_json(workspace.path("jobs", job["id"]) / "summary-preview.json", preview)
    detail = client.get(path).json()
    assert detail["summary_preview"] == preview and "result" not in detail
    assert "summary_preview" not in client.get("/api/jobs").json()[0]
    assert client.get(path + "/files/summary-preview.json").status_code == 404
    workspace.update("jobs", job["id"], status="已停止")
    assert "summary_preview" not in client.get(path).json()


def test_third_party_accepts_more_than_200_features_in_single_and_batch_jobs(client, monkeypatch):
    fields = [f"特征{i}" for i in range(238)]
    frame = pd.DataFrame(np.arange(238 * 4).reshape(4, 238), columns=fields).assign(标签=[0, 1, 0, 1])
    dataset = upload(client, frame)
    config = dict(kind="third_party", dataset_id=dataset["id"], target="标签", features=fields, pictures=[])
    monkeypatch.setattr(client.app.state.jobs, "enqueue", lambda _: None)
    single = client.post("/api/jobs", json=config)
    assert single.status_code == 202 and single.json()["config"]["features"] == fields
    batch = client.post("/api/jobs/batch", json={"config": config, "datasets": [{"id": dataset["id"], "revision": 1}]})
    assert batch.status_code == 202 and batch.json()["jobs"][0]["config"]["features"] == fields
    assert client.post("/api/jobs", json={**config, "kind": "model"}).status_code == 422
    assert client.post("/api/jobs", json={**config, "features": fields + [fields[-1]]}).status_code == 400


@pytest.mark.parametrize("label_mode", ["target", "overdue"])
def test_real_third_party_report(client, frame, label_mode):
    identifier = upload(client, frame)["id"]
    job = run_job(client, identifier, "third_party", features=["评分"], label_mode=label_mode, overdue=["逾期天数"], dpds=[7], date="日期", amount="金额", pictures=["bin"], corr=False)
    assert job["result"]["complete"] is True
    assert job["result"]["tables"]["章节状态"]
    assert "分箱降级明细" not in job["result"]["tables"]
    assert job["message"] == "任务完成"
    response = client.get(f"/api/jobs/{job['id']}/files/report.xlsx")
    assert response.content.startswith(b"PK")
    workbook = pd.read_excel(io.BytesIO(response.content), sheet_name=None)
    assert sum(len(t) for t in workbook.values()) > 10


def test_third_party_long_table_with_report_and_binning_options(client, frame):
    catalog = client.get("/api/catalog").json()["parameters"]
    assert set(catalog["forms"]["third_party"]) == {"date", "amount", "freq", *catalog["forms"]["binning"], "pictures", "corr", "dropna", "margins", "long_format"}
    assert "long_format" not in catalog["groups"]["feature_report"]["params"]
    assert catalog["groups"]["feature_report"]["params"]["binning_fallback"]["default"] is True
    frame.loc[0, "评分"] = np.nan
    options = {
        "feature_report": {"sheet": "三方分箱", "suffix": "_复核", "score_direction": {"评分": "higher_risk"}, "binning_fallback": False},
        "feature_bins": {"round_digits": False, "return_cols": ["坏样本率", "坏样本数"]},
    }
    job = run_job(
        client,
        upload(client, frame)["id"],
        "third_party",
        features=["评分"],
        label_mode="overdue",
        overdue=["逾期天数"],
        dpds=[7, 3, 0],
        long_format=True,
        dropna=True,
        margins=False,
        amount="金额",
        date="日期",
        freq="Q",
        library_params=options,
        pictures=["ks"],
    )
    assert job["config"]["long_format"] is True and job["config"]["library_params"] == options
    assert any(image["title"].endswith("评分_复核") for image in job["result"]["images"])
    for name, total in [("特征分箱：评分", len(frame) - 1), ("金额分箱：评分", frame["金额"].iloc[1:].sum())]:
        table = pd.DataFrame(job["result"]["tables"][name])
        assert set(table["逾期标签"]) == {"逾期天数_7+", "逾期天数_3+", "逾期天数_0+"}
        assert "合计" not in set(table["分箱标签"])
        assert (table.groupby("逾期标签")["样本总数"].sum() == total).all()
    response = client.get(f"/api/jobs/{job['id']}/files/report.xlsx")
    sheet = pd.read_excel(io.BytesIO(response.content), sheet_name="三方分箱", header=None)
    assert "逾期标签" in sheet.values and "坏样本率" in sheet.values


def test_third_party_falls_back_per_feature_with_original_config(client, frame):
    frame["稀疏评分"] = frame["评分"].where(frame.index < 4)
    identifier = upload(client, frame)["id"]
    features = ["评分", "稀疏评分", "空字段", "渠道"]
    options = {"binning": {"max_bin_size": 0.01, "monotonic": "auto_asc_desc"}}
    job = run_job(client, identifier, "third_party", features=features, label_mode="overdue", overdue=["逾期天数"], dpds=[7, 30], method="target_bad_rate", min_n_bins=2, max_n_bins=5, min_bin_size=0.01, library_params=options, pictures=["bin"], amount="金额", margins=True)
    assert job["config"]["library_params"] == options
    assert job["config"]["min_bin_size"] == 0.01
    assert job["result"]["complete"] and "分箱降级明细" in job["message"]
    tables = job["result"]["tables"]
    assert all(row["状态"] == "成功" for row in tables["章节状态"])
    assert [key for key in tables if key.startswith("特征分箱：")] == [f"特征分箱：{field}" for field in features]
    details = {row["特征名"]: row for row in tables["分箱降级明细"]}
    assert details["评分"]["降级处理"] == "取消每箱样本上限"
    assert "每箱最少 1 条" in details["稀疏评分"]["降级处理"]
    assert details["渠道"]["普通箱数"] == 2
    assert "空字段" not in details
    for field in features:
        orders = tables[f"特征分箱：{field}"]
        amounts = tables[f"金额分箱：{field}"]
        key = str(("分箱详情", "分箱标签"))
        assert [row[key] for row in orders] == [row[key] for row in amounts]
        assert orders[-1][str(("分箱详情", "样本总数"))] == len(frame)
        assert amounts[-1][str(("分箱详情", "样本总数"))] == frame["金额"].sum()
    response = client.get(f"/api/jobs/{job['id']}/files/report.xlsx")
    cells = pd.read_excel(io.BytesIO(response.content), header=None).fillna("").astype(str).to_numpy().ravel()
    assert any(cell.endswith("、分箱降级明细") for cell in cells)
    assert any("稀疏评分" in cell and "每箱最少 1 条" in cell for cell in cells)


def test_security_validation_and_failed_job(client, frame):
    identifier = upload(client, frame)["id"]
    base = {"kind": "model", "dataset_id": identifier, "target": "标签", "features": ["评分"]}
    assert client.post("/api/jobs", json={**base, "features": ["标签"]}).status_code == 400
    assert client.post("/api/jobs", json={**base, "features": ["不存在"]}).status_code == 400
    assert client.post("/api/jobs", json={**base, "cv": 0}).status_code == 422
    assert client.post("/api/jobs", json={**base, "model_params": {"logistic": {"C": -1}}}).status_code == 400
    assert client.post("/api/jobs", json={**base, "search_spaces": {"logistic": {"C": []}}}).status_code == 400
    assert client.get("/api/datasets/not-an-id").status_code == 400
    assert client.get("/api/datasets", headers={"host": "evil.example"}).status_code == 403
    assert client.post("/api/jobs", json=base, headers={"origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/datasets", files={"file": ("code.pkl", b"evil")}).status_code == 400


@pytest.mark.parametrize(
    "operator,valid,bad",
    [
        (">", 3, 2),
        (">=", 4, 3),
        ("<", 5, 3),
        ("<=", 5, 4),
    ],
)
def test_target_preview_boundaries_and_independent_populations(client, operator, valid, bad):
    data = pd.DataFrame({"评分": range(5), "M1": [0, 2, 7, 8, np.nan], "M3": [None, 30, 0, 8, 7]})
    identifier = upload(client, data)["id"]
    params = dict(label_mode="overdue", overdue=["M1", "M3"], dpds=[7, 7.0, 2.5], overdue_operator=operator, del_grey=True, handle_missing_target="positive")
    response = client.post(f"/api/datasets/{identifier}/target-preview", json=params)
    assert response.status_code == 200, response.text
    first, _, third, _ = response.json()
    assert first["坏样本"] == bad
    assert first["有效样本"] == valid
    assert first["坏样本率"] == pytest.approx(bad / valid)
    assert third["有效样本"] + third["剔除样本"] == len(data)
    assert client.post(f"/api/datasets/{identifier}/target-preview", json={**params, "handle_missing_target": "raise"}).status_code == 400


@pytest.mark.parametrize("periods", [[], ["MOB1"], ["MOB1", "MOB3", "MOB6"]])
def test_selected_field_statistics_use_all_configured_labels(client, frame, periods, monkeypatch):
    for i, col in enumerate(periods, 1):
        frame[col] = (frame.index * i) % 25
        frame.loc[i::11, col] = np.nan
    ws = client.app.state.workspace
    ds = ws.add_dataset(frame, "字段统计")
    reads = []
    original = ws.read_dataset

    def read(identifier, revision=None, *, columns=None):
        reads.append((revision, columns))
        return original(identifier, revision, columns=columns)

    monkeypatch.setattr(ws, "read_dataset", read)
    labels = {"label_mode": "overdue", "overdue": periods, "dpds": [7]} if periods else {}
    fields = ["金额", "评分"]
    result = client.post(f"/api/datasets/{ds['id']}/field-summary", json={"revision": 1, "features": fields, "labels": labels})
    assert result.status_code == 200, result.text
    data = result.json()
    assert reads == [(1, [*fields, *periods])]
    expected = frame.summary(features=fields, n_jobs=1, **({"overdue": periods, "dpds": [7]} if periods else {}))
    if len(periods) > 1:
        assert [col["label"] for col in data["summary_columns"]] == list(expected.columns.get_level_values(0).unique())
        expected.columns = [" / ".join(col) for col in expected.columns]
    field = "统计详情 / 特征名" if len(periods) > 1 else "特征名"
    actual = pd.DataFrame(data["summary"]).set_index(field)
    expected = expected.set_index(field)
    keys = [k for k in expected if k.split(" / ")[-1] in {"样本数", "缺失数", "IV", "KS", "AUC"}]
    np.testing.assert_allclose(actual.loc[fields, keys].astype(float), expected.loc[fields, keys].astype(float), equal_nan=True, atol=1e-9)


def test_overdue_summary_matches_native_multi_label_summary(client, frame):
    frame["M3"] = np.arange(len(frame)) % 40
    frame.loc[1::5, "M3"] = np.nan
    frame = frame[["评分", "逾期天数", "M3"]]
    identifier = upload(client, frame)["id"]
    config = dict(overdue=["逾期天数", "M3"], dpds=[7, 15.5], overdue_operator=">=", del_grey=True, handle_missing_target="positive")
    job = run_job(client, identifier, "explore", label_mode="overdue", **config)
    summary = job["result"]["exploration"]
    expected = frame.summary(features=["评分"], **config, n_jobs=1)
    assert list(expected.columns.get_level_values(0).unique()) == [col["label"] for col in summary["summary_columns"]]
    for label in ["逾期天数>=7", "逾期天数>=15.5", "M3>=7", "M3>=15.5"]:
        assert summary["summary"][0][f"{label} / AUC"] == pytest.approx(expected[label]["AUC"].iloc[0])


def test_explore_filtered_results_follow_task_labels_and_revision(client, frame):
    from hscredit.web.storage import write_json

    frame["MOB1"] = np.resize([0, 10, 35, None], len(frame)).astype(float)
    frame["MOB6"] = np.resize([None, 0, 45], len(frame)).astype(float)
    identifier = upload(client, frame)["id"]
    job = run_job(client, identifier, "explore", workflow=True, features=["评分", "金额", "日期"], group="渠道", target=None, label_mode="overdue", overdue=["MOB1", "MOB6"], dpds=[30], del_grey=True)
    url = f"/api/jobs/{job['id']}"
    counts = job["result"]["interaction"]["target_counts"]
    assert [row["标签"] for row in counts] == ["MOB1_30+", "MOB6_30+"]
    ws = client.app.state.workspace
    ws.replace_dataset(identifier, frame.assign(MOB1=0, MOB6=0), expected_revision=1, processing={"description": "修改目标字段"})
    # 旧版任务没有持久化标签概况，读取时也必须使用原版本。
    del job["result"]["interaction"]["target_counts"]
    write_json(ws.path("jobs", job["id"]) / "result.json", job["result"])
    assert client.get(url + "/target-view").json() == counts
    for row, name in zip(counts, ["MOB1", "MOB6"]):
        good, bad = frame[name].eq(0), frame[name].gt(30)
        assert row["坏样本率"] == pytest.approx(bad.sum() / (good | bad).sum())
        for population, mask in [("valid", good | bad), ("good", good), ("bad", bad)]:
            params = {"target": row["标签"], "population": population}
            response = client.get(url + "/target-view", params=params)
            assert response.status_code == 200, response.text
            view = response.json()
            assert view["total"] == view["valid"] == mask.sum()
            assert sum(item["样本数"] for item in view["distributions"][0]["distribution"]) == mask.sum()
            assert view["distributions"][0]["five_number"][2] == pytest.approx(frame.loc[mask, "评分"].median())
            assert sum(item["样本数"] for item in view["pairs"][0]["density"] if item["标签"] == "线上") == (mask & frame["渠道"].eq("线上")).sum()
            pivot = client.post(url + "/pivot", json=dict(params, rows=["日期", "评分"], columns=["金额"], group="线上")).json()
            assert pivot["total"] == (mask & frame["渠道"].eq("线上")).sum()
    assert client.get(url + "/target-view", params={"target": "未配置标签"}).status_code == 400


def test_dictionary_preview_uses_native_grey_and_missing_and_preserves_order(client, frame):
    data = frame.iloc[:5].copy()
    data["MOB"] = [0, 7, 30, np.nan, 1]
    identifier = upload(client, data)["id"]
    url = f"/api/datasets/{identifier}/target-preview"
    target = {"近月": {"field": "MOB", "operator": ">=", "value": 7}, "手工": [1, 0, 2, None, 1]}
    response = client.post(url, json={"target": target, "del_grey": True, "handle_missing_target": "negative"})
    assert response.status_code == 200, response.text
    assert [(r["标签"], r["有效样本"], r["坏样本"]) for r in response.json()] == [("近月", 5, 2), ("手工", 4, 2)]
    assert client.post(url, json={"target": {"向量": [0, 1, 0, 1, 1]}}).json()[0]["坏样本"] == 3
    for invalid in [{"target": {}}, {"target": {"短": [1]}}, {"target": {"非向量": "MOB"}}, {"target": target, "overdue": ["MOB"], "dpds": [7]}]:
        assert client.post(url, json=invalid).status_code in {400, 422}


def test_dictionary_summary_cache_is_order_sensitive(client, frame):
    identifier = upload(client, frame)["id"]
    url = f"/api/datasets/{identifier}/explore"
    target = {"30": {"field": "标签"}, "7": {"field": "逾期天数", "operator": ">", "value": 7}}
    for order in [list(target), list(reversed(target))]:
        response = client.post(url, json={"target": {k: target[k] for k in order}})
        assert response.status_code == 200, response.text
        assert [item["label"] for item in response.json()["summary_columns"]] == ["统计详情", *order, "分布详情"]
    response = client.post(url, json={"target": target, "target_order": ["7", "30"]})
    assert [item["label"] for item in response.json()["summary_columns"]][1:3] == ["7", "30"]


def test_dictionary_model_uses_first_vector_on_original_rows(client, frame):
    identifier = upload(client, frame)["id"]
    primary = frame["标签"].astype(float).mask(frame.index % 8 == 0)
    target = {"自定义主标签": primary.astype(object).where(primary.notna(), None).tolist(), "反向标签": {"field": "标签", "operator": "==", "value": 0}}
    job = run_job(client, identifier, "model", workflow=True, target=target, features=["评分"], models=["logistic"], cv=2)
    assert job["config"]["target_order"] == list(target)
    files = f"/api/jobs/{job['id']}/files"
    predictions = pd.read_csv(io.BytesIO(client.get(files + "/predictions_logistic.csv").content))
    np.testing.assert_array_equal(predictions["真实标签"], primary.loc[predictions["原始行号"]])
    assert client.get(files + "/model_metadata.json").json()["target"] == "自定义主标签"
    assert all(any(label + " / 评估指标" in name for name in job["result"]["tables"]) for label in target)


def test_token_access(tmp_path):
    with TestClient(create_app(tmp_path, token="a-long-platform-token")) as client:
        assert client.get("/api/datasets").status_code == 401
        assert client.get("/api/datasets", headers={"Authorization": "Bearer a-long-platform-token"}).status_code == 200


def test_brand_svg_has_browser_supported_media_type(tmp_path, monkeypatch):
    import mimetypes
    from importlib.resources import files

    mimetypes.init()
    monkeypatch.setitem(mimetypes.types_map, ".svg", "image/svg")
    with TestClient(create_app(tmp_path)) as client:
        assets = files("hscredit").joinpath("resources").joinpath("platform").joinpath("assets")
        svg = next(asset for asset in assets.iterdir() if asset.name.startswith("wechat-") and asset.name.endswith(".svg"))
        response = client.get(f"/assets/{svg.name}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/svg+xml"
        assert b"<svg" in response.content


def test_catalog_covers_public_model_families(client):
    catalog = client.get("/api/catalog").json()
    assert catalog["max_upload_mb"] is None
    models = catalog["models"]
    names = {m["class_name"] for m in models.values()}
    assert {"XGBoost", "LightGBM", "CatBoost", "NGBoost", "RandomForest", "ExtraTrees", "GradientBoosting", "SVM", "DecisionTreeClassifier", "LogisticRegression", "ResNet", "FTTransformer", "TabM", "TabNet", "TabPFN", "ScoreCard", "RoundScoreCard", "ProbabilityScoreCard", "RulesClassifier", "ProbabilityCalibrator"} <= names
    for model in models.values():
        if not model["available"]:
            assert model["reason"]


def test_feature_psi_configuration_matches_core_metric():
    from hscredit.core.metrics import psi
    from hscredit.report.model_report import _feature_metric_worker

    train = pd.Series([np.nan] * 2000 + list(range(20)))
    test = pd.Series([np.nan] * 2000 + list(range(10, 30)))
    y = np.arange(len(train)) % 2
    original = _feature_metric_worker((y, train, test))
    configured = _feature_metric_worker((y, train, test, {"min_bin_size": 1}))
    assert np.isnan(original[2])
    assert np.isfinite(configured[2])
    assert configured[2] == pytest.approx(psi(train, test, min_bin_size=1))


def test_report_histogram_uses_isolated_thread_canvas():
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from hscredit.core.viz import hist_plot
    from hscredit.core.viz.utils import _threaded_agg_rendering

    backend, figures = plt.get_backend(), plt.get_fignums()
    with _threaded_agg_rendering():
        result = hist_plot(pd.Series(np.arange(20)), title="工作线程直方图")
    figure = result if hasattr(result, "savefig") else result.figure
    assert isinstance(figure.canvas, FigureCanvasAgg)
    assert figure.canvas.manager is None
    assert plt.get_backend() == backend
    assert plt.get_fignums() == figures


def test_background_launch_and_dataframe_registration(tmp_path, frame):
    import urllib.request

    server = launch(port=0, data_dir=tmp_path, background=True, open_browser=False)
    try:
        assert server.url.startswith("http://127.0.0.1:")
        with urllib.request.urlopen(server.url + "api/health") as response:
            assert response.status == 200
        assert server.add_dataset(frame, name="内存数据")["rows"] == len(frame)
        with urllib.request.urlopen(server.url) as response:
            assert b'<div id="app">' in response.read()
    finally:
        server.stop()
    assert not server.thread.is_alive()


def test_demo_uses_shared_columns_and_preserves_invalid_targets(client, monkeypatch):
    from hscredit.utils import datasets

    calls = []

    def loader(*, columns):
        calls.append(columns)
        data = pd.DataFrame({c: [1, 2, 3, 4, 5] for c in columns})
        data["MOB6"] = [0, 31, None, -1, np.inf]
        return data

    monkeypatch.setattr(datasets, "hscredit_dataset", loader)
    first = client.post("/api/datasets/demo").json()
    second = client.post("/api/datasets/demo").json()
    assert calls == [datasets.HSCREDIT_EXAMPLE_COLUMNS]
    assert first["id"] == second["id"]
    assert first["rows"] == 5
    assert len(first["source_columns"]) == 88
    assert len(first["default_features"]) == 80
    assert not {"MOB1", "MOB3", "MOB6", "用户编码", "loan_amt"} & set(first["default_features"])
    data = client.app.state.workspace.read_dataset(first["id"])
    assert data[first["default_target"]].tolist()[:2] == [0, 1]
    assert data[first["default_target"]].iloc[2:].isna().all()


def test_failed_tasks_are_visible_and_not_downloadable(client, frame, monkeypatch, tmp_path):
    import sys

    identifier = upload(client, frame)["id"]
    script = tmp_path / "failing_worker.py"
    script.write_text("from hscredit.web import _worker\nimport hscredit.web.analysis as analysis\nimport sys\ndef fail(*args):\n    raise RuntimeError('测试计算错误')\nanalysis._fit_candidates=fail\n_worker.run(*sys.argv[1:])\n", encoding="utf-8")
    monkeypatch.setattr(client.app.state.jobs, "_command", lambda job_id: [sys.executable, str(script), str(tmp_path), job_id])
    response = client.post("/api/jobs", json={"kind": "model", "dataset_id": identifier, "target": "标签", "features": ["评分"]})
    job_id = response.json()["id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        result = client.get(f"/api/jobs/{job_id}").json()
        if result["status"] == "失败":
            break
        time.sleep(0.05)
    assert result["status"] == "失败", result
    assert "测试计算错误" in result["message"]
    assert client.get(f"/api/jobs/{job_id}/files/report.xlsx").status_code == 404
