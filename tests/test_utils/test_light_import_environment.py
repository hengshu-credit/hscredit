"""轻量入口、公共符号注册及依赖版本自检。"""

import json
import os
import subprocess
import sys


def test_light_import_preserves_metrics_and_pandas_extensions_without_plotting():
    source = """
import sys, json, pandas as pd
import hscredit as h
assert hasattr(pd.DataFrame, 'summary') and hasattr(pd.DataFrame, 'hscredit')
assert h.auc([0, 1], [.1, .9]) == 1
assert not any(name in sys.modules for name in ['matplotlib.pyplot', 'shap', 'ortools', 'torch'])
print(json.dumps(sorted(h.__all__)))
"""
    environment = dict(os.environ, HSCREDIT_LIGHT_IMPORT="1")
    output = subprocess.check_output([sys.executable, "-X", "utf8", "-c", source], env=environment, text=True, encoding="utf-8")
    import hscredit

    assert json.loads(output) == sorted(hscredit.__all__)


def test_light_excel_initializes_brand_font_on_first_default_write(tmp_path):
    """轻量导入不预装字体，首次按默认样式导出时解析一次，普通和快速写入均需持久化。"""
    code = """
import sys
from unittest.mock import patch
import pandas as pd
from openpyxl import load_workbook
from hscredit.utils import fonts

with patch.object(fonts, "install_bundled_font") as install:
    from hscredit.excel import ExcelWriter, dataframe2excel
    assert ExcelWriter(font="宋体").font == "宋体"
    install.assert_not_called()
    with ExcelWriter().set_filename(sys.argv[1]) as writer:
        for speed in ("normal", "fast"):
            dataframe2excel(pd.DataFrame({"特征": ["年龄"], "KS": [0.25]}), writer,
                            sheet_name=speed, title="特征筛选", speed=speed, index=False)
    assert ExcelWriter().font == "阿里妈妈方圆体 VF Medium"
    install.assert_called_once_with()
    assert "matplotlib.pyplot" not in sys.modules

book = load_workbook(sys.argv[1], read_only=True)
try:
    for speed in ("normal", "fast"):
        cells = [c for row in book[speed] for c in row if c.value is not None]
        assert [c.value for c in cells] == ["特征筛选", "特征", "KS", "年龄", 0.25]
        assert all(c.font.name == "阿里妈妈方圆体 VF Medium" and c.font.sz == 10 for c in cells)
finally:
    book.close()
"""
    subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code, str(tmp_path / "轻量导出.xlsx")],
        check=True,
        env=dict(os.environ, HSCREDIT_LIGHT_IMPORT="1"),
    )


def test_environment_reports_loaded_version_mismatch(monkeypatch):
    import numpy
    from hscredit.utils.environment import check_environment, runtime_version

    monkeypatch.setattr(numpy, "__version__", "999.0")
    assert runtime_version("numpy") == "999.0"
    report = check_environment(["numpy>=1.23"])
    assert not report["正常"]
    assert report["依赖"][0]["状态"] == "导入版本与安装元数据不一致"


def test_development_environment_check_fails_on_runtime_metadata_mismatch(monkeypatch, capsys):
    import numpy
    from scripts import validate_environment

    monkeypatch.setattr(numpy, "__version__", "999.0")
    monkeypatch.setattr(validate_environment, "REQUIRED_MODULES", ["numpy", "hscredit"])
    assert validate_environment.main() == 1
    message = capsys.readouterr().out
    assert "numpy" in message and "导入版本与安装元数据不一致" in message and "999.0" in message


def test_light_models_and_quantiles_load_plotting_only_on_demand():
    code = """
import hscredit as h, pandas as pd, numpy as np, sys
X = pd.DataFrame({'x': np.arange(40)})
y = np.arange(40) % 2
model = h.LogisticRegression(calculate_stats=False).fit(X, y)
assert model.predict_proba(X).shape == (40, 2)
h.QuantileBinning(n_jobs=1).fit(X, y)
h.OptimalBinning(method='quantile', n_jobs=1).fit(X, y)
assert not any(name in sys.modules for name in ['matplotlib.pyplot', 'ortools', 'shap', 'torch'])
"""
    subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code],
        check=True,
        env=dict(os.environ, HSCREDIT_LIGHT_IMPORT="1"),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_light_registry_resolves_the_same_public_objects():
    import importlib
    from hscredit._public_api import EXPORTS

    for package_name in EXPORTS:
        package = importlib.import_module(package_name)
        for name, module_name in EXPORTS[package_name].items():
            if name in package.__all__:
                assert getattr(importlib.import_module(module_name), name) is getattr(package, name), (
                    package_name,
                    name,
                )
