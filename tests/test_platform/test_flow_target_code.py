"""用同一份 Python 标签字典核对原生 API、画布执行和代码回放。"""

import runpy

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.utils.targets import bind_targets
from hscredit.web import create_app, flow_operators as ops
from hscredit.web.flow import run_flow
from hscredit.web.flow_fields import META, candidate_fields
from hscredit.web.flow_target_code import parse_target_program
from hscredit.web.storage import Workspace

SOURCE = """from hscredit.utils.overdue import make_overdue_target

def seven_days(sample):
    return make_overdue_target(sample["MOB6"], 7)

target = {
    "原值": data["原标"].sort_index(ascending=False),
    "三十天": lambda df: df["MOB6"].gt(30).where(df["MOB6"].notna()),
    "七天": seven_days,
    "组合": lambda x: np.where(x["MOB6"] > 20, x["原标"], 0),
}"""


@pytest.mark.parametrize("missing", ["drop", "positive", "negative"])
def test_same_source_as_native_api_per_input_and_index(missing):
    data = pd.DataFrame({"MOB6": [2, 10, 25, 45, None], "原标": [1, None, -1, 0, 1], "特征": [5, 4, 3, 2, 1]}, index=[5, 1, 4, 0, 2])
    config = ops.label_definition(label_mode="python", target_code=SOURCE, primary_index=2, del_grey=True, handle_missing_target=missing, drop_missing=False)
    assert config["target_order"] == ["原值", "三十天", "七天", "组合"]
    assert set(parse_target_program(SOURCE).sources) == {"MOB6", "原标"}
    for frame in [data, data.iloc[[4, 3, 2]]]:
        direct = {"data": frame, "np": np}
        exec(SOURCE, direct)
        labeled, spec = bind_targets(frame, target=direct["target"], del_grey=True, handle_missing_target=missing)
        result = ops.label_definition(frame, **config)
        assert result.attrs[META]["labels"] == ["七天", "原值", "三十天", "组合"]
        for name, values in spec.y_map(labeled).items():
            pd.testing.assert_series_equal(result[name], values, check_names=False)
        assert candidate_fields(result) == ["特征"]
        assert result.index.equals(frame.index)


def test_literal_vectors_and_dynamic_input_scope():
    frame = pd.DataFrame({"甲": [0, 1], "乙": [1, 1]})
    result = ops.label_definition(frame, label_mode="python", target_code='{"列表": [0,1], "数组": np.array([1,0])}')
    assert result["数组"].tolist() == [1, 0] and candidate_fields(result) == ["甲", "乙"]
    with pytest.raises(ValueError, match="等长"):
        ops.label_definition(frame.iloc[:1], label_mode="python", target_code='{"列表": [0,1]}')
    code = 'column="甲"\ntarget={"结果": lambda df: df[column]}'
    assert not candidate_fields(ops.label_definition(frame, label_mode="python", target_code=code))
    out = ops.label_definition(frame, label_mode="python", target_code=code, source_fields=["甲"])
    assert candidate_fields(out) == ["乙"] and out["结果"].tolist() == [0, 1]
    with pytest.raises(ValueError, match="甲"):
        ops.label_definition(frame, label_mode="python", target_code=code, source_fields=["乙"])


def graph(dataset, code):
    def n(id, op, **params):
        return dict(id=id, op=op, params=params, x=0, y=0)

    return dict(version=2, nodes=[n("s", "pandas_frame", dataset_id=dataset), n("labels", "label_definition", label_mode="python", target_code=code)], edges=[dict(source="s", target="labels")])


def test_graph_run_and_export_keep_original_source(tmp_path, monkeypatch):
    ws = Workspace(tmp_path / "ws")
    frame = pd.DataFrame({"MOB6": [0, 12, 31], "原标": [1, 1, 0], "特征": [5, 6, 7]})
    ds = ws.add_dataset(frame, "标签")
    result = run_flow(ws, dict(dataset_id=ds["id"], dataset_revision=1, flow_graph=graph(ds["id"], SOURCE)), tmp_path, lambda *_: None)
    file = next(f for f in result["artifacts"] if f.endswith(".parquet"))
    actual = pd.read_parquet(tmp_path / file)
    assert actual["七天"].tolist() == [0, 1, 1] and actual["三十天"].tolist() == [0, 0, 1]
    assert SOURCE in (tmp_path / "flow.py").read_text(encoding="utf8")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(tmp_path / "flow.py"))["output"]
    pd.testing.assert_frame_equal(actual, pd.read_parquet(replay / file))


def test_inspection_is_static_and_uses_existing_local_job_boundary(tmp_path):
    code = 'raise RuntimeError("只应在运行时求值")\ntarget={"结果": lambda df: df["甲"]}'
    with TestClient(create_app(tmp_path), client=("192.0.2.1", 1234)) as client:
        ds = client.app.state.workspace.add_dataset(pd.DataFrame({"甲": [0, 1]}), "验证")
        flow = graph(ds["id"], code)
        config = dict(dataset_id=ds["id"], dataset_revision=1, flow_graph=flow)
        assert client.post("/api/flow/label-dictionary", json={"code": code}).json() == {"names": ["结果"], "sources": ["甲"], "opaque": False}
        assert not client.post("/api/flow/preview", json=config).json()["error"]
        fields = client.post("/api/flow/fields", json=dict(flow_graph=flow, source="labels", source_port="data"))
        assert fields.status_code == 400 and "运行流程" in fields.json()["detail"]
        job = dict(kind="flow", **config)
        assert client.post("/api/jobs", json=job).status_code == 403
        assert client.post("/api/jobs/batch", json={"config": job, "datasets": [{"id": ds["id"], "revision": 1}]}).status_code == 403


@pytest.mark.parametrize("code", ["{}", '{"x": "列名"}', '{"同名":[1],"同名":[0]}', "{**other}", '{"分箱详情":[0]}'])
def test_invalid_literal_reports_error(code):
    with pytest.raises(ValueError):
        parse_target_program(code)
