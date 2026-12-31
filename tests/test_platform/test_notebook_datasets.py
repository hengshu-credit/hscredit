"""Notebook 直接读取管理平台数据集，不依赖正在运行的 HTTP 服务。"""

import pandas as pd
import pytest

from hscredit.web import list_datasets, read_dataset
from hscredit.web.graph_datasets import GraphDataset, karate_dataset
from hscredit.web.storage import Workspace


@pytest.fixture
def platform(tmp_path, monkeypatch):
    monkeypatch.setenv("HSCREDIT_PLATFORM_DIR", str(tmp_path / "当前平台"))
    workspace = Workspace(tmp_path / "当前平台")
    frame = pd.DataFrame({"编号": [2**54 + 1, 7, 3], "分数": [643.0, None, 650.0], "标签": [1, 0, 0]})
    metadata = workspace.add_dataset(frame, "放款数据", defaults={"dictionary": [{"field": "分数", "name": "申请评分"}]})
    return workspace, frame, metadata


def test_current_platform_and_explicit_directory(platform, tmp_path):
    _, frame, metadata = platform
    other = Workspace(tmp_path / "另一个平台")
    empty = list_datasets(data_dir=other.root)
    assert empty.empty
    assert empty.columns.tolist() == ["数据集名称", "数据集ID", "版本", "类型", "行数", "字段数", "父数据集ID"]
    other.add_dataset(frame.head(1), "放款数据")
    directory = list_datasets()
    assert directory.iloc[0].tolist() == ["放款数据", metadata["id"], 1, "表格", 3, 3, None]
    pd.testing.assert_frame_equal(read_dataset("放款数据", data_dir=other.root), frame.head(1))
    result = read_dataset("放款数据")
    pd.testing.assert_frame_equal(result, frame)
    result.loc[0, "标签"] = 0
    pd.testing.assert_frame_equal(read_dataset(metadata["id"], revision=directory.at[0, "版本"]), frame)


def test_id_projects_columns_without_scanning_other_assets(platform, monkeypatch):
    _, frame, metadata = platform
    monkeypatch.setattr(Workspace, "list", lambda *args, **kwargs: pytest.fail("按 ID 取数无需遍历目录"))
    original = pd.read_parquet
    fields = ["分数", "编号"]

    def projected(path, **kwargs):
        assert kwargs["columns"] == fields
        return original(path, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", projected)
    result = read_dataset(metadata["id"], columns=fields)
    pd.testing.assert_frame_equal(result, frame[fields])
    assert result.attrs["_hs_dictionary"]["分数"][0] == "申请评分"
    assert read_dataset(metadata["id"], columns=[]).shape == (3, 0)


def test_subset_and_historical_revision_keep_the_original_rows(platform):
    workspace, frame, source = platform
    sample = frame.iloc[[2, 0]]
    (subset,) = workspace.add_split_datasets(
        [("验证集", sample)],
        source=source,
        config={"expected_revision": 1, "parts": [{"name": "验证集"}]},
        excluded_rows=1,
    )
    workspace.replace_dataset(source["id"], frame[["编号"]], expected_revision=1, processing={"description": "仅保留编号"})
    directory = list_datasets().set_index("数据集ID")
    assert directory.at[subset["id"], "父数据集ID"] == source["id"]
    assert directory.at[source["id"], "版本"] == 2
    pd.testing.assert_frame_equal(read_dataset("放款数据"), frame[["编号"]])
    pd.testing.assert_frame_equal(read_dataset(source["id"], revision=1), frame)
    fields = ["标签", "编号"]
    pd.testing.assert_frame_equal(read_dataset("验证集", columns=fields), sample[fields].reset_index(drop=True))
    with pytest.raises(ValueError, match="版本不存在"):
        read_dataset("放款数据", revision=3)
    with pytest.raises(ValueError, match="版本"):
        read_dataset("放款数据", revision=True)


def test_duplicate_names_require_id_and_wrong_directory_is_not_created(platform, tmp_path):
    workspace, frame, metadata = platform
    workspace.add_dataset(frame.tail(1), "放款数据")
    with pytest.raises(ValueError, match="数据集ID"):
        read_dataset("放款数据")
    pd.testing.assert_frame_equal(read_dataset(metadata["id"]), frame)
    with pytest.raises(FileNotFoundError, match="数据集"):
        read_dataset("../其他数据集")
    with pytest.raises(FileNotFoundError, match="平台"):
        list_datasets(data_dir=tmp_path / "不存在")
    assert not (tmp_path / "不存在").exists()


@pytest.mark.parametrize("fields,reason", [("分数", "序列"), (["标签", "标签"], "重复"), (["无此列"], "无此列")])
def test_invalid_column_selection(platform, fields, reason):
    with pytest.raises((TypeError, ValueError), match=reason):
        read_dataset("放款数据", columns=fields)


def test_graph_snapshot(platform):
    workspace, _, _ = platform
    asset = workspace.add_graph_dataset(karate_dataset(), "俱乐部关系")
    graph = read_dataset("俱乐部关系")
    assert isinstance(graph, GraphDataset)
    assert graph.summary() == asset["graph"]
    with pytest.raises(ValueError, match="图数据集"):
        read_dataset(asset["id"], columns=["标签"])
