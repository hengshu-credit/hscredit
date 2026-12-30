"""Agent Skills 公共运行时。"""

import sys
from typing import Any, Mapping, Optional

from .. import __version__
from .artifacts import ArtifactTransaction, _json_value
from .contracts import ExecutionContext, validate_request
from .errors import SkillExecutionError
from .excel_policy import excel_scope
from .io import InputResolver
from .objects import ObjectRegistry
from .registry import DEFAULT_REGISTRY, OperationRegistry, ensure_default_operations


def execute_skill(
    skill: str,
    request: Mapping[str, Any],
    objects: Optional[Mapping[str, Any]] = None,
    *,
    registry: Optional[OperationRegistry] = None,
) -> dict:
    """校验并执行一个已登记的 Skill 操作。

    :param skill: 已登记的技能名称，例如 hsbin 或 hsreport。
    :param request: 符合该技能操作协议的请求映射，含 operation、输入和输出配置。
    :param objects: 请求中引用的内存对象名称到对象的映射；None 表示无内存对象。 默认 ``None``。
    :param registry: 操作注册表；None 使用默认注册表。
    :return: JSON 兼容结果字典，包含 status、operation、summary、artifacts、warnings、environment 和 manifest。
    """
    active_registry = registry or ensure_default_operations()
    normalized = validate_request(skill, request, active_registry)
    spec = active_registry.get(skill, normalized.operation)
    try:
        object_registry = ObjectRegistry(objects)
        resolver = InputResolver(object_registry)
        with excel_scope(normalized) as (normalized, theme_color), ArtifactTransaction(normalized.output) as transaction:
            context = ExecutionContext(
                request=normalized,
                objects=objects or {},
                resolver=resolver,
                artifacts=transaction,
            )
            payload = spec.handler(context)
            if theme_color and any(item["type"] == "excel" for item in transaction.artifacts):
                payload.setdefault("summary", {})["theme_color"] = "#" + theme_color
            result = {
                "status": "success",
                "operation": normalized.operation,
                "summary": payload.get("summary", {}),
                "artifacts": list(transaction.artifacts),
                "warnings": list(payload.get("warnings", [])),
                "environment": {
                    "mode": normalized.environment.mode,
                    "python": f"{sys.version_info.major}.{sys.version_info.minor}",
                    "hscredit": __version__,
                    "extras": list(spec.extras),
                },
            }
        result["manifest"] = str(transaction.manifest_path) if transaction.artifacts else None
    except SkillExecutionError:
        raise
    except Exception as exc:
        raise SkillExecutionError(
            code="HSCREDIT_EXECUTION_FAILED",
            message=f"hscredit 操作“{normalized.operation}”执行失败：{exc}",
            cause=exc,
        ) from exc
    if not isinstance(result, dict):
        raise SkillExecutionError(
            code="HSCREDIT_EXECUTION_FAILED",
            message=f"操作“{normalized.operation}”返回了不支持的结果类型 {type(result).__name__}",
        )
    return _json_value(result)


__all__ = ["execute_skill", "SkillExecutionError"]
