"""从原始行验证探索画布的分支、缓存投影和页面结果。"""

import pandas as pd
import pytest

from hscredit.web import task_explore
from hscredit.web.storage import Workspace
from hscredit.web.task_flow import run_direct


@pytest.fixture
def sample(tmp_path):
    workspace = Workspace(tmp_path)
    data = pd.DataFrame({"评分": range(100), "副分": range(200, 300), "渠道": ["甲", "乙"] * 50, "标签": [0, 0, 1, 1] * 25, "标签二": [0, 1, 0, 0] * 25})
    dataset = workspace.add_dataset(data, "探索分析")
    workspace.replace_dataset(dataset["id"], data.head(5), expected_revision=1, processing={"description": "切换当前版本"})
    return workspace, {"kind": "explore", "dataset_id": dataset["id"], "dataset_revision": 1, "bins": 4, "freq": "M"}


def _run(workspace, config):
    return run_direct(task_explore.build, task_explore.OPERATORS, workspace, config, workspace.root, lambda *_: None)


def test_explore_nodes_grouped_then_cached_with_different_axes(sample, monkeypatch):
    workspace, source = sample
    config = {
        **source,
        "workflow": True,
        "features": ["评分"],
        "targets": ["标签", "标签二"],
        "group": "渠道",
        "axis_options": {"评分": {"bins": 5}},
        "library_params": {"summary": {"bin_params": {"user_splits": {"评分": [25, 75]}, "min_bin_size": 1}}},
    }
    result = _run(workspace, config)
    eda, chart = result["exploration"], result["interaction"]
    assert "interaction" not in eda and result["tables"] == {"字段概况": eda["summary"]}
    assert [row["样本数"] for row in eda["distribution"]] == [20] * 5
    assert [row["坏样本"] for row in chart["target_counts"]] == [50, 25]
    assert {item["name"]: item["summary"][0]["分布详情 / 平均值"] for item in eda["grouped_summary"]} == {"甲": 49, "乙": 50}
    for label in eda["binning"]["multi_label"]["items"][0]["labels"]:
        assert [row["样本总数"] for row in label["rows"] if row["样本总数"]] == [25, 50, 25]

    read = workspace.read_snapshot_columns
    calls = []

    def read_fields(metadata, fields):
        calls.append(fields)
        return read(metadata, fields)

    monkeypatch.setattr(workspace, "read_snapshot_columns", read_fields)
    repeated = _run(workspace, {**config, "features": ["副分"], "group": None})
    assert calls == [["副分", "标签", "标签二"]]
    assert repeated["tables"] == result["tables"]
    assert "grouped_summary" not in repeated["exploration"]
    assert repeated["interaction"]["axes"][0]["name"] == "副分"


def test_single_and_interaction_graphs_keep_their_own_page_contracts(sample):
    workspace, source = sample
    single = _run(workspace, {**source, "feature": "评分", "other": "副分", "features": ["渠道"]})
    assert "interaction" not in single
    assert single["exploration"]["scatter_total"] == 100
    assert single["exploration"]["correlation"]["values"][0][1] == pytest.approx(1.0)
    interaction = _run(workspace, {**source, "kind": "interaction", "features": ["评分", "副分"], "target": "渠道"})
    assert set(interaction) == {"artifacts", "interaction"}
    chart = interaction["interaction"]
    assert chart["target"] == "渠道" and chart["valid"] == 100
    assert sum(cell["样本数"] for cell in chart["pairs"][0]["density"]) == 100
