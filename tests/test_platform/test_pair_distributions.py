"""按原始行验证双变量预览和报告的单轴切点、取值分布与标签口径。"""

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.exploration_binning import build_exploration_binning
from hscredit.web.job_reports import result_tables
from hscredit.web.server import JobRequest
from hscredit.web.workflows import strategy_workflow


def test_preview_uses_axis_cuts_including_missing_and_special_codes(tmp_path):
    frame = pd.DataFrame({"甲": [1, 1, 2, 3, 4, 5, None, 3, -99, 1, 7] * 10, "乙": [4, 4, None, 1, 2, 1, 2, -99, 3, 1, 8] * 10, "标签": [0, 1, 0, 0, 0, 1, 1, 1, 1, 0, None] * 10})
    options = {"user_splits_x": [2, 3], "user_splits_y": [2, 3], "user_splits_fixed_x": True, "user_splits_fixed_y": True, "special_codes_x": [-99], "special_codes_y": [-99]}
    with TestClient(create_app(tmp_path)) as client:
        item = client.app.state.workspace.add_dataset(frame, "训练")
        config = {"dataset_id": item["id"], "kind": "strategy", "strategy_mode": "pair", "workflow": True, "features": ["甲", "乙"], "target": "标签", "min_bin_size": 1, "library_params": {"pair_binning": options}}
        response = client.post("/api/strategy-preview", json=config)
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["total"] == 100 and data["excluded"] == 10
        assert client.get("/api/jobs").json() == []
    assert [panel["feature"] for panel in data["marginals"]] == ["甲", "乙"]
    # 任一轴为特殊值的 20 行同属二维特殊箱，每个轴自身只有 10 行特殊值。
    assert sum(r["样本总数"] for r in data["grid"] if r["分箱"] == -2) == 20
    # 两轴各自出现过缺失，双缺失格没有训练样本，也必须归入一个真实的二维箱。
    regions = {r["分箱"]: r["样本总数"] for r in data["rows"] if r["分箱"] >= 0}
    grid = [r for r in data["grid"] if r["分箱"] >= 0]
    assert len(grid) == 16
    assert all(r["二维分箱"] in regions for r in grid)
    both_missing = next(r for r in grid if r["特征1分箱"] == r["特征2分箱"] == -1)
    assert both_missing["样本总数"] == 0 and both_missing["坏样本率"] is None
    for region, count in regions.items():
        assert sum(r["样本总数"] for r in grid if r["二维分箱"] == region) == count
    sample = frame.dropna(subset=["标签"])
    for panel in data["marginals"]:
        x = sample[panel["feature"]]
        assert (panel["valid"], panel["missing"], panel["unique"]) == (90, 10, x.nunique())
        masks = {0: (x < 2) & x.ne(-99), 1: (x >= 2) & (x < 3), 2: x >= 3, -1: x.isna(), -2: x.eq(-99)}
        rows = {r["分箱"]: r for r in panel["rows"]}
        assert set(rows) == set(masks)
        for key, mask in masks.items():
            assert rows[key]["样本总数"] == mask.sum()
            assert rows[key]["坏样本数"] == sample.loc[mask, "标签"].sum()
        assert sum(r["样本数"] for r in panel["distribution"]) == x.notna().sum()
        assert sum(r["坏样本"] for r in panel["distribution"]) == sample.loc[x.notna(), "标签"].sum()


def test_pair_exploration_and_evaluation_use_their_own_distributions(tmp_path):
    frame = pd.DataFrame({"分数": np.arange(80), "渠道": ["甲", "乙", "丙", "甲"] * 20, "主标签": [0, 1, 1, 0] * 20, "副标签": [1, 1, None, 0] * 20})
    fields = ["分数", "渠道"]
    panels = build_exploration_binning(frame, fields, {"kind": "explore", "targets": ["主标签", "副标签"]}, library_params={"pair_binning": {"max_n_bins": 3}})["two_d"]
    assert len(panels) == 2
    for item in panels:
        sample = frame.dropna(subset=[item["name"]])
        x, y = item["marginals"]
        assert sum(row["样本总数"] for row in x["rows"]) == len(sample)
        assert {r["区间"]: r["样本数"] for r in y["distribution"]} == sample["渠道"].value_counts().to_dict()
    with TestClient(create_app(tmp_path / "workspace")) as client:
        workspace = client.app.state.workspace
        train = workspace.add_dataset(frame, "拟合")
        other = frame.iloc[:11].copy()
        evaluation = workspace.add_dataset(other, "验证")
        config = JobRequest(kind="strategy", strategy_mode="pair", workflow=True, dataset_id=train["id"], dataset_revision=1, evaluation_datasets=[{"id": evaluation["id"], "revision": 1}], features=fields, target="主标签", method="quantile", max_n_bins=3).dict()
        result = strategy_workflow(workspace, config, tmp_path, lambda *args: None)
    tables = dict(result_tables(result))
    for name, sample in zip(result["datasets"], [frame, other]):
        for panel in result["pair_distributions"][name]:
            assert sum(row["样本总数"] for row in panel["rows"]) == len(sample)
            assert sum(row["坏样本数"] for row in panel["rows"]) == sample["主标签"].sum()
            assert sum(row["样本数"] for row in panel["distribution"]) == len(sample)
            prefix = f"{name} / {panel['feature']}"
            assert tables[prefix + " / 二维轴分箱"] == panel["rows"]
            assert tables[prefix + " / 原始分布"] == panel["distribution"]
