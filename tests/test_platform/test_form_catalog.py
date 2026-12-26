"""业务表单的取值边界须与实际接收任务的模型一致。"""

import pytest
from pydantic import ValidationError

from hscredit.web.form_catalog import form_catalog
from hscredit.web.server import JobRequest


@pytest.mark.parametrize("name,accepted,rejected", [("threshold", [0.001, 0.999], [0, 1]), ("pdo", [0.5], [0]), ("min_bin_size", [1e-7, 1_000_000], [0, 1_000_001])])
def test_job_form_preserves_open_numeric_bounds(name, accepted, rejected):
    field = form_catalog(JobRequest)["fields"][name]
    for value in accepted:
        assert getattr(JobRequest(kind="model", dataset_id="sample", **{name: value}), name) == value
        assert field["min"] <= value <= field.get("max", float("inf"))
    for value in rejected:
        with pytest.raises(ValidationError):
            JobRequest(kind="model", dataset_id="sample", **{name: value})
    assert field["exclusiveMin"] == field["min"] == 0
    if name == "threshold":
        assert field["exclusiveMax"] == field["max"] == 1
    elif name == "min_bin_size":
        assert field["max"] == 1_000_000
        assert "exclusiveMax" not in field


def test_job_form_preserves_optional_cv_and_defaults():
    catalog = form_catalog(JobRequest)
    cv = catalog["fields"]["cv"]
    assert cv["default"] is None
    assert cv["integer"] and (cv["min"], cv["max"]) == (2, 10)
    defaults = JobRequest(kind="model", dataset_id="sample")
    for key, field in catalog["fields"].items():
        assert field["default"] == getattr(defaults, key)
