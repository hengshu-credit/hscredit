"""验证扩展工作流的规则语义、独立样本评估与服务鉴权。"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from tests.test_platform.service_client import service_token

from hscredit.web.server import JobRequest, create_app
from hscredit.web.storage import Workspace
from hscredit.web.workflows import strategy_workflow, ruleset_workflow
from hscredit.web.interactions import interactions


def test_legacy_preprocessing_preserves_schema_and_training_statistics(tmp_path):
    from hscredit.web.analysis import _LegacyFramePreprocessor

    train = pd.DataFrame({"分数": [1.0, 3.0, np.nan] * 22, "空数值": np.nan, "渠道": ["常用"] * 6 + [f"渠道{i}" for i in range(60)], "空类别": None})
    prepare = _LegacyFramePreprocessor(["分数", "空数值"], ["渠道", "空类别"]).fit(train)
    sample = pd.DataFrame({"分数": [np.nan, 3.0], "空数值": [7.0, np.nan], "渠道": [None, "新渠道"], "空类别": [None, "新值"]}, index=[8, 2])
    result = prepare.transform(sample)
    assert result.index.tolist() == [8, 2]
    assert result.columns.tolist() == prepare.transform(train).columns.tolist()
    np.testing.assert_allclose(result["numeric__分数"], [0.0, 1.0 / np.sqrt(2.0 / 3.0)])
    np.testing.assert_array_equal(result["numeric__空数值"], [7.0, 0.0])
    channel = result.filter(like="category__渠道_")
    assert channel.shape[1] == 50
    assert channel.loc[8, "category__渠道_常用"] == 1
    assert channel.loc[2].sum() == 0
    np.testing.assert_array_equal(result.filter(like="category__空类别_").sum(axis=1), [1, 0])
    path = tmp_path / "prepare.joblib"
    joblib.dump(prepare, path)
    pd.testing.assert_frame_equal(result, joblib.load(path).transform(sample))


@pytest.fixture
def prepared(tmp_path):
    rng = np.random.default_rng(42)
    x = rng.normal(size=120)
    data = pd.DataFrame({"评分": x, "金额": rng.uniform(0, 100, 120), "渠道": np.where(x > 0, "A", "B"), "布尔": x > 0, "日期": pd.date_range("2025-01-01", periods=120), "标签": (x + rng.normal(size=120) > 0).astype(int)})
    workspace = Workspace(tmp_path / "workspace")
    training = workspace.add_dataset(data, "训练")
    evaluation = workspace.add_dataset(data.iloc[::-1].reset_index(drop=True), "评估")
    config = JobRequest(kind="strategy", workflow=True, dataset_id=training["id"], dataset_revision=1, features=["评分"], target="标签", evaluation_datasets=[{"id": evaluation["id"], "revision": 1}], max_n_bins=3).dict()
    output = tmp_path / "reports"
    output.mkdir()
    return workspace, data, config, output


@pytest.mark.parametrize("mode", ["single", "pair", "binary", "multiway"])
def test_strategy_preview_uses_training_sample_and_creates_no_job(prepared, mode):
    workspace, data, config, _ = prepared
    config.update(strategy_mode=mode, features=["评分"] if mode == "single" else ["评分", "金额"], tree_depth=2)
    with TestClient(create_app(workspace.root)) as client:
        response = client.post("/api/strategy-preview", json=config)
        assert response.status_code == 200, response.text
        preview = response.json()
        assert preview["total"] == len(data) == sum(row["样本总数"] for row in preview["rows"])
        assert preview["bad"] == data["标签"].sum() == sum(row["坏样本数"] for row in preview["rows"])
        assert all("坏样本率" in row and "LIFT值" in row for row in preview["rows"])
        assert ("节点编号" if mode in {"binary", "multiway"} else "分箱标签") in preview["rows"][0]
        if mode == "pair":
            grid = preview["grid"]
            assert len(grid) == len({cell["特征1分箱"] for cell in grid}) * len({cell["特征2分箱"] for cell in grid})
            for row in preview["rows"]:
                cells = [cell for cell in grid if cell["二维分箱"] == row["分箱"]]
                for key in ("样本总数", "好样本数", "坏样本数"):
                    assert sum(cell[key] for cell in cells) == row[key]
        assert client.get("/api/jobs").json() == []


def test_strategy_preview_primary_label_and_field_validation(prepared):
    workspace, data, config, _ = prepared
    with TestClient(create_app(workspace.root)) as client:
        config.update(label_mode="overdue", target=None, overdue=["金额"], dpds=[10, 60], primary_index=1, overdue_operator=">=", max_n_bins=2)
        result = client.post("/api/strategy-preview", json=config).json()
        assert result["bad"] == (data["金额"] >= 60).sum()
        assert len(result["rows"]) == 2
        for invalid in ({"strategy_mode": "pair"}, {"features": ["金额"]}, {"features": ["未知"]}, {"kind": "model"}, {"features": []}):
            assert client.post("/api/strategy-preview", json={**config, **invalid}).status_code == 400


@pytest.mark.parametrize("mode", ["single", "pair", "binary", "multiway"])
def test_strategy_modes_use_executable_rules_and_evaluate_other_samples(prepared, mode):
    from hscredit.core.rules import Rule

    workspace, data, config, output = prepared
    config["strategy_mode"] = mode
    if mode != "single":
        config["features"] = ["评分", "金额"]
    result = strategy_workflow(workspace, config, output, lambda *args: None)
    assert result["candidates"]
    assert any("评估集" in key for key in result["tables"])
    hits = [Rule(c["expression"]).predict(data).to_numpy() for c in result["candidates"]]
    np.testing.assert_array_equal(np.sum(hits, axis=0), np.ones(len(data)))
    if mode == "pair":
        for name in result["datasets"]:
            titles = list(result["tables"])
            assert titles.index(f"{name} / 2D分箱表") < titles.index(f"{name} / 2D分箱明细表")
            assert sum(row["样本总数"] for row in result["tables"][f"{name} / 2D分箱明细表"]) == len(data)
    if mode in {"binary", "multiway"}:
        assert "tree_report.xlsx" in result["artifacts"]
        assert any(k.startswith("报告预览") for k in result["tables"])


def test_pair_rules_match_grid_including_edges_missing_and_special():
    from itertools import product

    from hscredit.core.binning import OptimalBinning2D
    from hscredit.web.serving import validated_rules
    from hscredit.web.workflows import _pair_candidates

    frame = pd.DataFrame(list(product([0.5, 1.5, 2.5], repeat=2)) * 20, columns=["特征 甲", "乙"])
    frame.loc[:3, "特征 甲"] = np.nan
    frame.loc[4:7, "乙"] = np.nan
    frame.loc[8:11, "特征 甲"] = -999
    frame.loc[12:15, "乙"] = -888
    pair = OptimalBinning2D(method="quantile", max_n_bins=5, max_n_bins_2d=5, min_bin_size=1, user_splits_x=[1, 2], user_splits_y=[1, 2], user_splits_fixed_x=True, user_splits_fixed_y=True, special_codes_x=[-999], special_codes_y=[-888], n_jobs=1, retain_training_data=True).fit(frame, np.arange(len(frame)) % 2)
    # 指定非矩形区域，覆盖交错边界以及两个字段同时缺失的未观测组合。
    pair.solution_ = np.array([[0, 0, 0, 3], [0, 0, 1, 3], [0, 2, 1, 3], [4, 4, 4, -3]])
    pair.n_bins_2d_ = 5
    pair._compute_binning_table()
    candidates = _pair_candidates(pair, frame)
    assert len(candidates) == 6
    assert all(row["name"] != "二维分箱 -3" for row in candidates)
    assert candidates[0]["expression"].count(" | ") == 2
    edges = [np.nan, 0, 1, 2, 3, np.nextafter(1.0, 0), np.nextafter(2.0, 3)]
    sample = pd.DataFrame(product(edges + [-999], edges + [-888]), columns=frame.columns)
    expected = pair.transform(sample).iloc[:, 0].to_numpy()
    for region, rule in zip([0, 1, 2, 3, 4, -2], validated_rules(candidates)):
        np.testing.assert_array_equal(rule.predict(sample), expected == region)


def test_pair_evaluation_keeps_training_boundaries_and_distinct_counts():
    from hscredit.core.binning import OptimalBinning2D

    frame = pd.DataFrame({"消费": np.arange(100), "渠道": ["甲", "乙"] * 50})
    pair = OptimalBinning2D(method="quantile", n_jobs=1, min_bin_size=1, max_n_bins=3).fit(frame, np.arange(100) % 2)
    evaluation = pd.DataFrame({"消费": [0, 2, 3, np.nan], "渠道": ["甲", "乙", "甲", "甲"]})
    view = pair.evaluate_grid(evaluation, pd.Series([1, 0, 1, 0]))
    np.testing.assert_array_equal(view.solution_, pair.solution_)
    assert pair.get_cross_table()["样本总数"].sum() == 100
    assert view.get_cross_table()["样本总数"].sum() == 4
    assert view.get_bin_table()["坏样本数"].sum() == 2
    assert view.get_cross_table().loc[lambda df: df["二维分箱"] == -3, "样本总数"].sum() == 1


@pytest.mark.parametrize("mode", ["binary", "multiway"])
@pytest.mark.parametrize("prune_last", [True, False])
def test_ordered_tree_edits_determine_reported_leaves(prepared, mode, prune_last):
    from hscredit.core.rules import Rule

    workspace, data, config, output = prepared
    split = {"node": 0, "feature": "评分", **({"threshold": 0.25} if mode == "binary" else {"thresholds": [0.25]})}
    prune = {"node": 0, "action": "prune"}
    config.update(strategy_mode=mode, tree_edits=[split, prune] if prune_last else [prune, split])
    result = strategy_workflow(workspace, config, output, lambda *args: None)
    masks = [Rule(rule["expression"]).predict(data).to_numpy() for rule in result["candidates"]]
    expected = [np.ones(len(data), dtype=bool)] if prune_last else [data["评分"] <= 0.25, data["评分"] > 0.25]
    np.testing.assert_array_equal(masks, expected)
    tree = joblib.load(output / "tree.joblib")
    assert len(tree.edit_history_) == 2
    assert tree.edit_history_[int(prune_last)]["操作"] == "剪枝"


def test_tree_edits_accept_more_than_thirty_rows_and_identify_invalid_node(prepared):
    from hscredit.report.mining import ManualTreeExtractor
    from hscredit.web.workflows import apply_tree_edits

    _, data, config, _ = prepared
    edits = [{"node": 0, "action": "prune"}] * 31 + [{"node": 1, "action": "prune"}]
    assert JobRequest(**{**config, "tree_edits": edits}).tree_edits == edits
    tree = ManualTreeExtractor(target="标签", features=["评分"]).fit(data)
    with pytest.raises(ValueError, match="第 32 行.*节点 1 不存在"):
        apply_tree_edits(tree, data, "binary", edits)


def test_rule_order_and_combination_report_are_real(prepared):
    workspace, data, config, output = prepared
    config.update(kind="ruleset", selected_rules=[{"name": "正分", "expression": "评分 > 0"}, {"name": "高金额", "expression": "金额 > 50"}], rule_logic="and")
    result = ruleset_workflow(workspace, config, output, lambda *args: None)
    model = joblib.load(output / "model.joblib")
    np.testing.assert_array_equal(model.predict(data), ((data["评分"] > 0) & (data["金额"] > 50)).astype(int))
    assert any("顺序累积" in key for key in result["tables"])
    assert "swap_out_report_2.xlsx" in result["artifacts"]


def test_interactions_all_pairs_density_and_label_missing(prepared):
    _, data, _, _ = prepared
    data.loc[0, "标签"] = np.nan
    result = interactions(data, ["评分", "渠道", "日期"], "标签", bins=5)
    assert len(result["pairs"]) == 3
    assert len(result["distributions"]) == 3
    assert "（标签缺失）" in {p["label"] for p in result["points"]}
    for pair in result["pairs"]:
        assert sum(row["样本数"] for row in pair["density"]) == len(data)


def test_multilabel_trends_categorical_fixed_bins(prepared):
    workspace, data, config, output = prepared
    data["第二标签"] = 1 - data["标签"]
    data.loc[0, "第二标签"] = np.nan
    asset = workspace.add_dataset(data, "多标签")
    config.update(dataset_id=asset["id"], evaluation_datasets=[], features=["渠道"], evaluation_targets=["第二标签"], date="日期", group="布尔")
    result = strategy_workflow(workspace, config, output, lambda *args: None)
    assert any("多标签分箱图" in image["title"] for image in result["images"])
    assert any("时间趋势" in image["title"] and "第二标签" in image["title"] for image in result["images"])
    assert any("分组趋势" in image["title"] for image in result["images"])
    assert any("分组多标签分箱图" in image["title"] for image in result["images"])
    assert any("多标签时间趋势分箱图" in image["title"] for image in result["images"])


@pytest.mark.parametrize("folds", [None, 2])
def test_experiment_external_evaluation_scorecard_and_export_prediction(prepared, folds, monkeypatch):
    from hscredit.web.experiments import experiment

    workspace, data, config, output = prepared
    assert config["cv"] is None
    if folds is None:
        from hscredit.core.models import ModelTuner

        monkeypatch.setattr(ModelTuner, "fit", lambda *args, **kwargs: pytest.fail("单模型关闭 CV 和搜索时应该直接训练"))
    config.update(kind="model", models=["logistic"], model_params={"logistic": {"max_iter": 100}}, test_dataset=config["evaluation_datasets"][0], evaluation_datasets=[], amount="金额", scorecard=True, cv=folds)
    result = experiment(workspace, config, output, lambda *args: None)
    assert bool(result["cv_scores"]) == (folds is not None)
    assert ("交叉验证与搜索" in result["tables"]) == (folds is not None)
    model = joblib.load(output / "model.joblib")
    exported = pd.read_csv(output / "predictions_logistic.csv")
    evaluated = workspace.read_dataset(config["test_dataset"]["id"])
    np.testing.assert_allclose(model.predict_proba(evaluated[config["features"]])[:, 1], exported["坏样本概率"])
    assert np.isfinite(model.predict_score(data[config["features"]])).all()
    from openpyxl import load_workbook
    from openpyxl.utils.cell import range_boundaries

    book = load_workbook(output / "report_logistic.xlsx")
    performance = book["2-模型性能"]
    _, header, right, _ = range_boundaries(performance.auto_filter.ref)
    assert performance.cell(header - 1, 2).value == "订单口径"
    assert performance.cell(header + 1, right).value == pytest.approx(np.average(data["标签"], weights=data["金额"]), abs=5e-5)
    values = {c.value for row in book["5-模型参数"] for c in row}
    assert {"Std.Err", "P>|z|", "VIF", "刻度项", "评分区间", "numeric__评分"} <= values
    book.close()
    assert "model_logistic.joblib" in result["artifacts"]
    metrics = next(rows for name, rows in result["tables"].items() if name.startswith("logistic / 测试集") and name.endswith("评估指标"))
    from sklearn.metrics import roc_auc_score

    row = next(row for row in metrics if row["统计项"] == "AUC")
    assert next(v for k, v in row.items() if k.startswith("测试集")) == pytest.approx(roc_auc_score(evaluated["标签"], exported["坏样本概率"]))
    shared = result["tables"]["跨样本指标 / logistic / 标签"]
    assert [k for k in shared[0] if k != "统计项"] == ["训练集", "测试集 · 评估"]
    test_auc = next(row["测试集 · 评估"] for row in shared if row["统计项"] == "AUC")
    assert test_auc == pytest.approx(roc_auc_score(evaluated["标签"], exported["坏样本概率"]))


def test_overdue_training_primary_is_used_in_external_predictions_and_reports(prepared):
    from hscredit.web.experiments import experiment

    workspace, _, config, output = prepared
    external = config["evaluation_datasets"][0]
    config.update(kind="model", label_mode="overdue", target=None, overdue=["金额"], dpds=[25, 70], overdue_operator=">=", primary_index=1, features=["评分"], models=["logistic"], test_dataset=external, evaluation_datasets=[], cv=2)
    result = experiment(workspace, config, output, lambda *args: None)
    predictions = pd.read_csv(output / "predictions_logistic.csv")
    amounts = workspace.read_dataset(external["id"])["金额"]
    np.testing.assert_array_equal(predictions["真实标签"], amounts.ge(70).astype(int))
    for threshold in [25, 70]:
        assert any("测试集" in name and f"金额>={threshold} / 评估指标" in name for name in result["tables"])


def test_service_token_is_independent_persistent_rotatable_and_rules_are_safe(tmp_path):
    token = "platform-management-token"
    with TestClient(create_app(tmp_path, token=token)) as client:
        headers = {"Authorization": "Bearer " + token}
        response = client.post("/api/services", headers=headers, json={"name": "策略", "rules": [{"name": "低分", "expression": "评分 < 500"}]})
        assert response.status_code == 201, response.text
        service = response.json()
        endpoint = service["endpoint"]
        payload = {"records": [{"评分": 499}, {"评分": 500}]}
        assert client.post(endpoint, json=payload).status_code == 401
        assert client.post(endpoint, json=payload, headers=headers).status_code == 401
        credentials = {"username": "初始用户", "password": "服务独立口令"}
        assert client.put(f"/api/services/{service['id']}/credentials", headers=headers, json=credentials).is_success
        assert client.patch(f"/api/services/{service['id']}", headers=headers, json={"enabled": True}).is_success
        access_token = service_token(client, service, **credentials)
        auth = {"Authorization": "Bearer " + access_token}
        predicted = client.post(endpoint, json=payload, headers=auth)
        assert predicted.status_code == 200, predicted.text
        assert [p["prediction"] for p in predicted.json()["data"]["predictions"]] == [1, 0]
        assert client.post(endpoint, json={"records": [{}]}, headers=auth).status_code == 400
        stored = json.loads((tmp_path / "services" / service["id"] / "metadata.json").read_text(encoding="utf-8"))
        assert access_token not in json.dumps(stored) and "token" not in service
        assert "token_hash" not in client.get("/api/services", headers=headers).text
        assert client.get(f"/services/{service['id']}/openapi.json", headers=auth).status_code == 200
        changed = client.put(f"/api/services/{service['id']}/credentials", headers=headers, json={"username": "新账号", "password": "新密码"})
        assert changed.status_code == 200 and changed.json()["username"] == "新账号"
        assert client.post(endpoint, json=payload, headers=auth).status_code == 401
        auth = {"Authorization": "Bearer " + service_token(client, service, "新账号", "新密码")}
        assert client.post(endpoint, json=payload, headers=auth).status_code == 200
        client.patch(f"/api/services/{service['id']}", headers=headers, json={"enabled": False})
        assert client.post(endpoint, json=payload, headers=auth).status_code == 503
        malicious = client.post("/api/services", headers=headers, json={"name": "非法", "rules": [{"name": "非法", "expression": "评分.__class__"}]})
        assert malicious.status_code == 400


def test_service_cors_is_limited_to_inference(client_with_service):
    client, service = client_with_service
    headers = {"Origin": "https://risk.example", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization,content-type"}
    endpoint = service["endpoint"]
    response = client.options(endpoint, headers=headers)
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"
    assert "authorization" in response.headers["access-control-allow-headers"].lower()
    for auth, status in [({}, 401), ({"Authorization": "Bearer " + service_token(client, service)}, 200)]:
        response = client.post(endpoint, headers={"Origin": headers["Origin"], **auth}, json={"records": [{"分": 499}]})
        assert response.status_code == status
        assert response.headers["access-control-allow-origin"] == "*"
    assert "access-control-allow-origin" not in client.options("/api/services", headers=headers).headers


@pytest.fixture
def client_with_service(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        response = client.post("/api/services", json={"name": "低分", "rules": [{"name": "低于500", "expression": "分 < 500"}]})
        assert response.status_code == 201
        yield client, response.json()


def test_composite_panels_use_full_marginal_and_pairwise_populations():
    n = 3100
    data = pd.DataFrame({"金额": np.arange(n, dtype=float), "渠道": ["线上", "线下"] * (n // 2), "日期": pd.date_range("2024-01-01", periods=n, freq="h"), "标签": [0, 0, 1, 1] * (n // 4)})
    data.loc[0, "金额"] = np.inf
    data.loc[1, "日期"] = pd.NaT
    result = interactions(data, ["渠道", "金额", "日期"], "标签")
    marginal = result["distributions"][1]
    assert marginal["five_number"] == data["金额"].iloc[1:].quantile([0, 0.25, 0.5, 0.75, 1]).tolist()
    assert sum(r["有效数"] for r in marginal["by_group"]) == n - 1
    by_channel, _, by_month = result["pairs"]
    assert by_channel["valid"] == n - 1 and len(by_channel["points"]) == 3000
    assert sum(r["样本数"] for r in by_channel["means"]) == n - 1
    row = next(r for r in by_channel["means"] if r["维度"] == "线上" and r["标签"] == "0")
    assert row["均值"] == pytest.approx(data["金额"].iloc[4::4].mean())
    assert sum(r["样本数"] for r in by_month["means"]) == n - 2
    assert (by_month["dimension"], by_month["measure"]) == (2, 1)


def test_pair_population_independent_of_third_axis_and_column_names():
    data = pd.DataFrame({"标签": [1, 2, 3, 4], "样本数": [1, 1, 2, 2], "空列": [np.nan] * 4, "分组": [0, 0, 1, 1]})
    result = interactions(data, ["标签", "样本数", "空列"], "分组")
    assert result["valid"] == 0
    pair = result["pairs"][0]
    assert pair["valid"] == len(pair["points"]) == sum(r["样本数"] for r in pair["density"]) == 4
    assert sorted(p["values"] for p in pair["points"]) == [[1, 1], [2, 1], [3, 2], [4, 2]]


def test_exploration_free_text_retains_missing_and_counts_characters():
    data = pd.DataFrame({"备注": ["记录" + str(i) for i in range(40)] + [None]})
    result = interactions(data, ["备注"])
    assert result["axes"][0]["kind"] == "text"
    assert result["valid"] == 40
    assert sorted(point["values"][0] for point in result["points"]) == sorted(data["备注"].dropna().str.len())


def test_uploaded_inference_file_preserves_probabilities(tmp_path):
    from hscredit.core.models import LogisticRegression

    x = pd.DataFrame({"评分": np.arange(40)})
    model = LogisticRegression(calculate_stats=False).fit(x, np.arange(40) > 20)
    path = tmp_path / "inference.pkl"
    model.save_inference(path)
    with TestClient(create_app(tmp_path / "services-test")) as client:
        res = client.post("/api/services/upload", files={"file": (path.name, path.read_bytes())}, data={"name": "上传模型", "trusted": "true"})
        assert res.status_code == 201, res.text
        service = res.json()
        samples = x.iloc[[0, 19, 39]]
        result = client.post(service["endpoint"], headers={"Authorization": "Bearer " + service_token(client, service)}, json={"records": samples.to_dict("records")})
        assert result.status_code == 200, result.text
        np.testing.assert_allclose([row["probabilities"] for row in result.json()["data"]["predictions"]], model.predict_proba(samples))


@pytest.mark.parametrize("key", ["scorecard", "roundscorecard"])
def test_native_scorecard_parameter_sheet_matches_fitted_card(prepared, key):
    from openpyxl import load_workbook
    from hscredit.web.analysis import model_pipeline
    from hscredit.report import ModelReport

    _, data, _, output = prepared
    X, y = data[["评分"]], data["标签"]
    pipeline = model_pipeline(key, {}, ["评分"], [], 42).fit(X, y)
    card = pipeline.steps[-1][1].model_
    path = output / "评分卡.xlsx"
    ModelReport(pipeline, X_train=X, y_train=y, n_jobs=1).to_excel(path, with_plots=False, mode="strict", max_n_bins=3)
    book = load_workbook(path)
    sheet = book["5-模型参数"]

    def column_below(header, count):
        cell = next(c for row in sheet for c in row if c.value == header)
        return [sheet.cell(cell.row + offset, cell.column).value for offset in range(1, count + 1)]

    summary = card.lr_model_.summary()
    np.testing.assert_allclose(column_below("Coef.", len(summary)), summary["Coef."])
    points = card.scorecard_points()
    np.testing.assert_allclose(column_below("对应分数", len(points)), points["对应分数"])
    rates = card.score_to_bad_rate_table(card.predict(X, input_type="raw"), y, max_n_bins=3)
    np.testing.assert_allclose(column_below("坏样本率", len(rates)), rates["坏样本数"] / rates["样本数"])
    assert "pdo" in column_below("刻度项", len(card.scorecard_scale()))
    book.close()


def test_scorecard_workbook_defaults_include_ranked_native_importance_and_images(prepared):
    from openpyxl import load_workbook
    from hscredit.web.experiments import experiment
    from hscredit.web.parameters import model_excel_options, parameter_catalog

    workspace, _, config, output = prepared
    params = parameter_catalog()["groups"]["model_excel"]["params"]
    assert params["with_plots"]["default"] is True and params["show_importance"]["default"] is True
    disabled = model_excel_options({**config, "library_params": {"model_excel": {"with_plots": False, "show_importance": False}}})
    assert disabled["with_plots"] is False and disabled["show_importance"] is False
    config.update(kind="model", models=["logistic"], features=["金额", "评分"], scorecard=True, test_dataset=config["evaluation_datasets"][0], evaluation_datasets=[])
    experiment(workspace, config, output, lambda *_: None)
    model = joblib.load(output / "model.joblib")
    # 用最终估计器在标准化数值列上的系数独立核算，强信号排在原始字段顺序的第二列。
    expected = pd.Series(abs(model.model_.named_steps["model"].coef_[0]), index=config["features"]).sort_values(ascending=False)
    assert expected.index[0] == "评分"
    book = load_workbook(output / "report_logistic.xlsx", data_only=True)
    try:
        assert book["2-模型性能"]._images
        assert book["3-入模变量分析"]._images
        sheet = book["5-模型参数"]
        chart = (output / "report_logistic_assets" / "feature_contribution.png").read_bytes()
        assert any(image._data() == chart for image in sheet._images)
        for title, name in (("5-模型参数", "入参字段"), ("3-入模变量分析", "特征名")):
            rows = book[title].values
            header = next(row for row in rows if "累积特征重要性%" in row and name in row)
            table = pd.DataFrame([next(rows) for _ in range(len(expected))], columns=header)
            assert table[name].tolist() == expected.index.tolist()
            np.testing.assert_allclose(table["特征重要性"], expected)
            np.testing.assert_allclose(table["特征重要性%"], expected / expected.sum())
            np.testing.assert_allclose(table["累积特征重要性%"], expected.cumsum() / expected.sum())
    finally:
        book.close()
