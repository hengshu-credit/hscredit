"""验证数据探索的分箱趋势、多标签分箱和二维分箱输出。"""

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.exploration_binning import build_exploration_binning


def _frame(rows=120):
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "评分": rng.normal(size=rows),
            "金额": rng.normal(size=rows),
            "渠道": np.where(np.arange(rows) % 2, "线上", "线下"),
            "授信时间": pd.date_range("2025-01-01", periods=rows),
            "标签": (rng.normal(size=rows) > 0).astype(int),
            "标签二": (rng.normal(size=rows) > 0.4).astype(int),
        }
    )


def _config():
    return {"kind": "explore", "targets": ["标签", "标签二"], "positive_labels": {"标签": 1, "标签二": 1}}


def test_exploration_binning_supports_time_group_and_multiple_labels():
    frame = _frame()
    result = build_exploration_binning(
        frame,
        ["评分"],
        _config(),
        group="渠道",
        freq="M",
        library_params={"summary": {"date": "授信时间", "group": "渠道", "freq": "M", "max_n_bins": 4}},
    )

    assert result["trend"]["date"] == "授信时间"
    assert result["trend"]["group"] == "渠道"
    assert len(result["trend"]["items"]) == 1
    assert {item["name"] for item in result["trend"]["items"][0]["labels"]} == {"标签", "标签二"}
    assert result["trend"]["items"][0]["labels"][0]["panels"]
    assert len(result["multi_label"]["items"]) == 1
    rows = result["multi_label"]["items"][0]["labels"][0]["rows"]
    assert rows and "坏样本率" in rows[0]


def test_exploration_binning_returns_2d_heatmap_metrics():
    frame = _frame()
    result = build_exploration_binning(
        frame,
        ["评分", "金额"],
        _config(),
        library_params={"summary": {"max_n_bins": 3}, "pair_binning": {"max_n_bins": 3}},
    )

    assert len(result["two_d"]) == 2
    item = result["two_d"][0]
    assert item["features"] == ["评分", "金额"]
    assert item["x_labels"] and item["y_labels"]
    assert item["metrics"]["bad_rate"]
    assert item["metrics"]["sample_count"]
    assert item["rows"]


def test_explore_preview_api_publishes_binning_sections(tmp_path):
    frame = _frame(80)
    with TestClient(create_app(tmp_path)) as client:
        metadata = client.app.state.workspace.add_dataset(frame, "探索分箱接口")
        response = client.post(
            f"/api/datasets/{metadata['id']}/explore-preview",
            json={
                "revision": 1,
                "features": ["评分", "金额"],
                "group": "渠道",
                "freq": "M",
                "labels": {"targets": ["标签", "标签二"], "positive_labels": {"标签": 1, "标签二": 1}},
                "library_params": {"summary": {"date": "授信时间", "group": "渠道", "freq": "M", "max_n_bins": 3}},
            },
        )
        assert response.status_code == 200, response.text
        result = response.json()["binning"]
        assert len(result["trend"]["items"]) == 2
        assert result["trend"]["items"][0]["labels"][0]["panels"]
        assert len(result["multi_label"]["items"]) == 2
        assert len(result["two_d"]) == 2

