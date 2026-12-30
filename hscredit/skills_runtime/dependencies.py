"""Agent Skills 受控依赖和隔离环境规划。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

from . import standalone
from .errors import SkillExecutionError

_SKILLS = {"hsbin", "hsreport", "hscredit", "hsmodel", "hsrule", "hsselect", "hsviz", "hsexcel"}


@dataclass(frozen=True)
class EnvironmentPlan:
    """依赖安装和解释器选择计划。"""

    mode: str
    extras: Tuple[str, ...]
    install_missing: bool
    reuse: bool


def resolve_required_extras(skill: str, operation: str, request: Mapping[str, Any]) -> Tuple[str, ...]:
    """只按技能和白名单模型选择依赖组，不透传用户提供的扩展名。"""
    if skill not in _SKILLS:
        raise SkillExecutionError(code="OPERATION_NOT_ALLOWED", message=f"未登记 Skill“{skill}”")
    return standalone._extras({**request, "operation": operation}) if skill == "hsmodel" else ()


def environment_key(source: str, extras: Sequence[str], python_version: str) -> str:
    """生成与依赖次序无关的短环境键。"""
    return standalone.environment_key(source, extras, python_version)


def resolve_cache_root() -> Path:
    """返回跨平台的技能缓存目录。"""
    return standalone._cache_root()


def plan_environment(
    skill: str,
    operation: str,
    request: Mapping[str, Any],
    *,
    missing_extras: Sequence[str] = (),
) -> EnvironmentPlan:
    """根据显式授权和对象边界规划执行环境。"""
    environment = request.get("environment", {})
    if not isinstance(environment, Mapping):
        raise SkillExecutionError(code="SCHEMA_INVALID", message="environment 必须是 JSON 对象", field="environment")
    mode = environment.get("mode", "isolated")
    if mode not in {"isolated", "current"}:
        raise SkillExecutionError(code="SCHEMA_INVALID", message=f"不支持的环境模式“{mode}”", field="environment.mode")
    install_missing = environment.get("install_missing", mode == "isolated")
    reuse = environment.get("reuse", True)
    if not isinstance(reuse, bool) or not isinstance(install_missing, bool):
        raise SkillExecutionError(code="SCHEMA_INVALID", message="install_missing 和 reuse 只能是布尔值", field="environment")
    extras = resolve_required_extras(skill, operation, request)

    if mode == "isolated" and standalone._contains_object_ref(request.get("inputs", {})):
        raise SkillExecutionError(
            code="OBJECT_REF_REQUIRES_CURRENT_ENV",
            message="object_ref 不能传入隔离解释器；请使用 environment.mode=current 或先保存为可信制品",
            field="environment.mode",
        )
    if mode == "current" and missing_extras and install_missing is not True:
        missing = "、".join(sorted(set(str(extra) for extra in missing_extras)))
        raise SkillExecutionError(
            code="DEPENDENCY_MISSING",
            message=f"当前环境缺少依赖组：{missing}；如需自动安装请显式设置 install_missing=true",
            field="environment.install_missing",
        )
    return EnvironmentPlan(
        mode=mode,
        extras=extras,
        install_missing=bool(install_missing),
        reuse=bool(reuse),
    )
