"""检查独立 JupyterLab 主题通过 GitHub 子目录安装时的资源清单。"""

import json
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib


def test_theme_wheel_installs_every_runtime_file_under_labextensions():
    theme = Path(__file__).resolve().parents[2] / "hscredit/resources/jupyter/labextensions/hscredit-theme"
    config = tomllib.loads((theme / "pyproject.toml").read_text(encoding="utf-8"))
    package = json.loads((theme / "package.json").read_text(encoding="utf-8"))
    assert config["project"]["name"] == package["name"] == "hscredit-theme"
    assert config["project"]["version"] == package["version"]
    static = {file.relative_to(theme).as_posix() for file in (theme / "static").iterdir() if file.is_file()}
    assert {package["jupyterlab"]["_build"]["load"], package["icon"], "static/standalone.js", "static/standalone.css", "static/theme.css"} <= static
    files = static | {"package.json", "install.json"}
    assert config["tool"]["hatch"]["build"]["targets"]["wheel"]["shared-data"] == {file: f"share/jupyter/labextensions/hscredit-theme/{file}" for file in files}
