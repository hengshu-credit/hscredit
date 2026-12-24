"""验证轻量工作进程中的中文绘图和报告内嵌图片。"""

import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from hscredit.web.server import JobRequest
from hscredit.web.storage import Workspace, write_json


def test_light_worker_renders_chinese_bins_and_trends(tmp_path):
    workspace = Workspace(tmp_path)
    frame = pd.DataFrame({"评分": list(range(12)) * 10, "标签": [0, 1, 0, 0, 1] * 24, "渠道": ["线上", "线下"] * 60})
    dataset = workspace.add_dataset(frame, "中文样本")
    request = JobRequest(kind="strategy", workflow=True, dataset_id=dataset["id"], dataset_revision=1, features=["评分"], target="标签", group="渠道", max_n_bins=3)
    directory = workspace.path("jobs", "a" * 32)
    directory.mkdir()
    write_json(directory / "metadata.json", {"config": request.model_dump() if hasattr(request, "model_dump") else request.dict()})
    # 必须在全新轻量进程内运行，避免 pytest 导入 hscredit 后的全局字体设置掩盖缺字。
    env = dict(os.environ, HSCREDIT_LIGHT_IMPORT="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(tmp_path / "mpl"), PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2]) + os.pathsep + env.get("PYTHONPATH", "")
    process = subprocess.run([sys.executable, "-m", "hscredit.web._worker", str(tmp_path), directory.name], cwd=directory, env=env, capture_output=True, encoding="utf-8", timeout=120)
    assert process.returncode == 0, process.stderr
    outcome = json.loads((directory / "outcome.json").read_text(encoding="utf-8"))
    assert outcome["ok"], outcome.get("message")
    assert "在训练集拟合分箱与策略" in process.stdout
    preview = json.loads((directory / "stage-preview.json").read_text(encoding="utf-8"))
    rows = outcome["result"]["tables"][preview["title"]]
    assert preview["total"] == len(rows)
    assert preview["rows"] == [dict(list(row.items())[:16]) for row in rows[:10]]
    assert "stage-preview.json" not in outcome["result"]["artifacts"]
    assert "Glyph " not in process.stderr, process.stderr
    images = outcome["result"]["images"]
    assert any(item["title"].endswith(" / 分箱图") for item in images)
    assert any("分组趋势分箱图" in item["title"] for item in images)
    with ZipFile(directory / "report.xlsx") as book:
        embedded = {book.read(name) for name in book.namelist() if name.startswith("xl/media/")}
        assert all((directory / item["file"]).read_bytes() in embedded for item in images)


def test_worker_falls_back_to_system_chinese_font(monkeypatch):
    from matplotlib import font_manager

    from hscredit.web._worker import _plot_font_settings

    def unavailable(path):
        raise OSError("字体不可用")

    monkeypatch.setattr(font_manager.fontManager, "addfont", unavailable)
    monkeypatch.setattr("hscredit.core.viz.style._detect_cjk_fonts", lambda: ["SimHei"])
    settings = _plot_font_settings()
    assert settings["font.family"] == settings["font.sans-serif"] == ["SimHei", "DejaVu Sans"]
    assert not settings["axes.unicode_minus"]
