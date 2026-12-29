#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""兼容旧版安装工具的 setuptools 入口。

项目元数据、依赖和可选依赖统一维护在 pyproject.toml 中。
"""

from pathlib import Path
import runpy

from setuptools import setup
from setuptools.command.build_py import build_py

root = Path(__file__).resolve().parent
readme_tools = runpy.run_path(str(root / "scripts" / "build_pypi_readme.py"))
skill_files = runpy.run_path(str(root / "hscredit" / "web" / "assistant_skill_sources.py"))["SKILL_FILES"]


class BuildPy(build_py):
    """将仓库中已有的技能说明随包分发，排除安装器、执行脚本及个人技能。"""

    def get_source_files(self):
        # sdist 保留原始相对路径，以便二次构建 wheel。
        return [*super().get_source_files(), *(str(path) for path in skill_files)]

    def build_package_data(self):
        super().build_package_data()
        for path in skill_files:
            destination = Path(self.build_lib) / "hscredit" / "resources" / path
            self.mkpath(str(destination.parent))
            self.copy_file(str(path), str(destination))


setup(
    cmdclass={"build_py": BuildPy},
    long_description=readme_tools["render_readme"](
        (root / "README.md").read_text(encoding="utf-8"),
        readme_tools["project_version"](),
    ),
    long_description_content_type="text/markdown",
)
