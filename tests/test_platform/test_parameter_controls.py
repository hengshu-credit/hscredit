"""回归 Web 参数目录、预检与实际分箱/日期分组的一致性。"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.core.binning import MonotonicBinning, OptimalBinning2D
from hscredit.web import create_app
from hscredit.web.parameters import parameter_catalog, validate_library_params
from hscredit.web.workflows import single_sections


def test_frequency_presets_and_custom_input_are_checked_before_submission(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        catalog = client.get("/api/catalog").json()["parameters"]
        assert {"D", "W", "M", "Q", "Y", "MS", "B", "h", "min"}.issubset({option["value"] for option in catalog["fields"]["freq"]["choices"]})
        for kind in ("strategy", "model", "third_party", "ruleset", "explore"):
            for freq in ("MS", "W-MON", "2W", "15D", "90min"):
                response = client.post("/api/parameters/validate", json={"kind": kind, "freq": freq})
                assert response.status_code == 200, response.text
        for config in ({"kind": "strategy", "freq": "0D"}, {"kind": "third_party", "freq": "错误频率"}, {"kind": "explore", "library_params": {"summary": {"freq": "-1D"}}}):
            response = client.post("/api/parameters/validate", json=config)
            assert response.status_code == 400 and "频率" in response.json()["detail"]
        ds = client.app.state.workspace.add_dataset(pd.DataFrame({"放款时间": pd.date_range("2025-01-01", periods=8), "分数": range(8), "FPD": [0, 1] * 4}), "测试")
        response = client.post("/api/strategy-preview", json={"dataset_id": ds["id"], "kind": "strategy", "workflow": True, "strategy_mode": "single", "target": "FPD", "features": ["分数"], "date": "放款时间", "freq": "2W"})
        assert response.status_code == 200, response.text


def test_monotonic_catalog_keeps_boolean_and_string_types_and_optional_axes():
    groups = parameter_catalog()["groups"]
    expected = {mode for mode in MonotonicBinning.VALID_MONOTONIC_MODES if isinstance(mode, str)}
    for scope, key in [("binning", "monotonic"), ("pair_binning", "monotonic"), ("pair_binning", "monotonic_x"), ("pair_binning", "monotonic_y")]:
        choices = groups[scope]["params"][key]["choices"]
        assert choices[0] is False and choices[1] is True
        assert {mode for mode in choices if isinstance(mode, str)} == expected
        for value in choices:
            validate_library_params({"kind": "strategy", "workflow": True, "strategy_mode": "pair", "library_params": {scope: {key: value}}})
        for value in (0, 1, "false", "unknown"):
            with pytest.raises(ValueError, match=key):
                validate_library_params({"kind": "strategy", "workflow": True, "strategy_mode": "pair", "library_params": {scope: {key: value}}})
    options = {"method_x": None, "method_y": None, "monotonic": True, "monotonic_x": False, "monotonic_y": "descending"}
    validate_library_params({"kind": "explore", "library_params": {"pair_binning": options}})
    pair = OptimalBinning2D(method="tree", **options)
    assert pair._resolve_axis_params(True)["method"] == pair._resolve_axis_params(False)["method"] == "tree"
    assert pair._resolve_axis_params(True)["monotonic"] is False
    assert pair._resolve_axis_params(False)["monotonic"] == "descending"


@pytest.mark.parametrize("freq,expected", [("MS", [3, 1]), ("15D", [2, 1, 1])])
def test_multi_target_trend_uses_shared_non_overlapping_periods(monkeypatch, freq, expected):
    frame = pd.DataFrame({"分数": [1, 2, 3, 4], "日期": pd.to_datetime(["2025-01-01", "2025-01-10", "2025-01-16", "2025-02-05"])})
    labels = {"标签一": pd.Series([0, 0, 1, 1]), "标签二": pd.Series([0, 1, 1, 0])}
    monkeypatch.setattr("hscredit.report.feature_bin_stats", lambda data, **kwargs: len(data))

    class Bundle:
        counts = []

        def table(self, *args):
            pass

        def configured_plot(self, name, *args, **kwargs):
            if "多标签时间趋势分箱图" in name:
                self.counts.append(kwargs["bin_table"])

    class Binner:
        def export_rules(self):
            return {}

    bundle = Bundle()
    single_sections(bundle, {"样本": frame}, {"样本": labels}, {"freq": freq, "date": "日期"}, Binner(), "分数")
    assert bundle.counts == expected
