"""业务页、画布与服务共用的推理输入、分类阈值及规则集制品。"""

import copy

import joblib
import pandas as pd

from .processing import process_frame, referenced_fields


def rules_document(items, logic, name, *, frame=None):
    """保留组合逻辑和规则顺序，可直接作为发布请求。"""
    from .execution import rule_fields

    result = {"name": name, "logic": logic, "rules": [{"name": item["name"], "expression": item["expression"]} for item in items]}
    if frame is not None:
        recipe = input_recipe(frame, rule_fields(items))
        if recipe:
            result["processing"] = {k: recipe[k] for k in ("types", "fields", "steps")}
    return result


def input_recipe(frame, features):
    """逆向追踪实际入模列，保留覆盖同名列的加工顺序，不要求在线提供训练标签。"""
    context = frame.attrs.get("_hs_processing", {})
    needed = dict.fromkeys(features)
    steps = []
    for rule in reversed(context.get("rules", [])):
        name = rule["target"]
        if name not in needed:
            continue
        del needed[name]
        steps.append(rule)
        needed.update(dict.fromkeys(referenced_fields(rule["expression"])))
    if not steps:
        return None
    types = context.get("types", {})
    return {"fields": list(needed), "types": {k: types[k] for k in needed if k in types}, "steps": steps[::-1], "output": list(features)}


def rule_recipe(document, features):
    """只接受声明式字段加工，按表达式重新核对规则依赖和输入范围。"""
    from .processing import compile_rules

    if not document or not isinstance(document.get("fields"), list) or not isinstance(document.get("types"), dict) or not isinstance(document.get("steps"), list):
        raise ValueError("规则加工配置需要输入字段、类型和加工步骤")
    fields, types, steps = document["fields"], document["types"], document["steps"]
    if not all(isinstance(k, str) for k in fields) or len(fields) > 2000 or not 1 <= len(steps) <= 1000 or set(types) - set(fields):
        raise ValueError("请检查规则输入字段和加工步骤数量")
    schema = {}
    for name in fields:
        dtype = types.get(name, "object")
        if not isinstance(dtype, str) or len(dtype) > 128:
            raise ValueError("规则加工字段类型不正确")
        if dtype.startswith("datetime"):
            schema[name] = "date"
        elif dtype in ("string", "object", "category", "str"):
            schema[name] = "string"
        elif dtype in ("bool", "boolean"):
            schema[name] = "boolean"
        elif dtype.lower() in {f"{kind}{bits}" for kind in ("float", "int", "uint") for bits in (8, 16, 32, 64)}:
            schema[name] = "numeric"
        else:
            raise ValueError(f"暂不支持加工字段类型 {dtype}")
    for step in steps:
        if not isinstance(step, dict) or not isinstance(step.get("target"), str):
            raise ValueError("加工步骤格式不正确")
        mode = "replace" if step.get("target") in schema else "add"
        schema, _, _, _ = compile_rules(schema, [{**step, "mode": mode}])
    if set(features) - schema.keys():
        raise ValueError("加工结果缺少规则引用的字段")
    return dict(fields=fields, types=types, steps=steps, output=features)


def prepare_inputs(recipe, records):
    """按训练原始类型和预先校验的表达式逐步还原模型输入。"""
    frame = pd.DataFrame.from_records(records, columns=recipe["fields"]) if recipe["fields"] else pd.DataFrame(index=pd.RangeIndex(len(records)))
    for name, dtype in recipe["types"].items():
        try:
            if dtype.startswith("datetime"):
                frame[name] = pd.to_datetime(frame[name], errors="raise").astype(dtype)
            elif dtype not in ("object", "category"):
                frame[name] = frame[name].astype(dtype)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"字段 {name} 无法按加工前类型 {dtype} 读取") from exc
    # 裁剪无关加工步骤后，原来的覆盖操作可能变为首次赋值。
    for rule in recipe["steps"]:
        mode = "replace" if rule["target"] in frame else "add"
        frame, _, _ = process_frame(frame, [{**rule, "mode": mode}])
    return frame[recipe["output"]]


def export_model(model, path, frame, *, features=None, threshold=None):
    """仅给导出的副本附加部署信息，离线评估继续使用已加工的模型输入。"""
    recipe = input_recipe(frame, frame.columns if features is None else features)
    if recipe or threshold is not None:
        model = copy.copy(model)
        model.hscredit_inference_ = {"threshold": threshold, "processing": recipe}
    joblib.dump(model, path)
