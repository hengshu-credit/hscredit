"""与独立技能启动器共用隔离环境和受控安装逻辑。"""

import sys
from pathlib import Path
from typing import Any, Mapping, Optional

from . import standalone
from .dependencies import plan_environment
from .errors import SkillExecutionError


def environment_python(environment_dir: Path) -> Path:
    """返回虚拟环境自己的入口，保留 POSIX 上的解释器链接。"""
    return standalone._venv_python(environment_dir)


def install_requirement(environment_dir: Path, requirement: str) -> Path:
    """在指定的新建或既有 venv 中安装一个受信任的依赖。"""
    try:
        return standalone._install(Path(environment_dir).resolve(), requirement)
    except standalone.LauncherError as exc:
        raise SkillExecutionError(exc.code, str(exc), field=exc.field) from exc


def ensure_environment(
    runtime_config: Mapping[str, Any],
    request: Mapping[str, Any],
    *,
    source_override: Optional[str] = None,
    cache_root: Optional[Path] = None,
) -> Path:
    """按启动器的版本锁创建或复用隔离环境，源码路径只能由宿主显式提供。"""
    plan = plan_environment(str(runtime_config["skill"]), str(request["operation"]), request)
    if plan.mode == "current":
        return Path(sys.executable).absolute()
    config = runtime_config.get("hscredit", {})
    extras = plan.extras
    try:
        if source_override is not None:
            source = str(Path(source_override).resolve())
        elif "sha256" in config:
            source = standalone._source(runtime_config)
        else:
            # 兼容调用方仍持有的历史发布标签和缓存记录。
            source = f"git+{config['repository']}@{config['ref']}"
            if config["ref"] == "v0.1.6":
                extras = ("skills", *extras)
        return standalone.ensure_isolated(source, extras, reuse=plan.reuse, install_missing=plan.install_missing, cache_root=cache_root, install=install_requirement)
    except standalone.LauncherError as exc:
        raise SkillExecutionError(exc.code, str(exc), field=exc.field) from exc


def run_in_environment(python: Path, skill: str, request_path: Path, *, debug: bool = False) -> int:
    """使用隔离解释器调用 Skills JSON CLI。"""
    return standalone.run_in_environment(python, skill, request_path, debug=debug)
