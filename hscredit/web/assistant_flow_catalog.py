"""从当前平台的流程算子注册表生成助手可检索的目录和接线说明。"""

import json
import re
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from importlib.util import find_spec

from jsonschema import Draft202012Validator

from . import flow
from .assistant_flow_policy import operator_access, parameter_access, parameter_limit
from .models import model_catalog
from .parameters import parameter_specs

CANVAS_GUIDE = (
    "复杂分析优先使用流程画布。先用 hscredit_flow_catalog 查可用 op，再用 hscredit_flow_operator 核对参数、端口与限制。"
    "画布 version=2，nodes 每项为 id、op、params，edges 用 source、target 指向节点 id，source_port、target_port 默认 out、in。"
    "只用当前绑定的 pandas_frame 或 graph_dataset，源节点 params={}。图必须无环。"
    "表格常用 pandas_frame.out → label_definition.in，其 data 是带标签表，out 仅输出标签规则。"
    "用 field_set 显式保留决策时可用的特征，接拆分节点。两个分区时 @samples 含训练和测试，用于筛选、分箱、编码和训练。"
    "分类接模型 in，回归接 train，独立分表才再接 test。模型 out 接 evaluate_report 或 regression_report。"
    "模型超参数写在节点 params.params，拟合参数写在 params.fit_params。多接端口用 input_order 从 1 编号。"
)

_PAGE = {
    "query": {"type": "string", "maxLength": 100},
    "page": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 1},
    "page_size": {"type": "integer", "minimum": 1, "maximum": 32, "default": 20},
}
_TOOLS = [
    {
        "name": "hscredit_flow_catalog",
        "description": "查询当前流程画布的算子总数、分组和可用性。query 可按名称、op 或用途搜索。按上游输出类型传 input_type 可找下游算子。",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                **_PAGE,
                "group": {"type": "string", "maxLength": 60, "description": "分组或子组名，如分类模型、评分卡、图分类模型"},
                "input_type": {"type": "string", "maxLength": 40, "description": "接收的类型，如 frame、samples、pipeline、artifact"},
                "output_type": {"type": "string", "maxLength": 40, "description": "生成的类型，如 frame、rules、regression_artifact、report"},
                "available_only": {"type": "boolean", "default": False, "description": "只返回助手允许使用且本机依赖可用的算子"},
            },
        },
    },
    {
        "name": "hscredit_flow_operator",
        "description": "按 op 查询输入输出、接线规则、节点示例及参数路径、默认值和选项。query 可按参数名或说明检索，page 仅对参数分页。",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {**_PAGE, "op": {"type": "string", "minLength": 1, "maxLength": 100}},
            "required": ["op"],
        },
    },
]
_VALIDATORS = {tool["name"]: Draft202012Validator(tool["inputSchema"]) for tool in _TOOLS}
_HIDDEN = {
    "dataset_id",
    "revision",
    "acquisition",
    "code",
    "target_code",
    "source_fields",
    "inferred_sources",
    "opaque_sources",
    "metric_code",
    "metric_direction",
    "hub_package",
    "hub_class",
}
_BOUNDS = {
    "minimum": "最小值",
    "maximum": "最大值",
    "exclusiveMinimum": "大于",
    "exclusiveMaximum": "小于",
    "minItems": "最少项数",
    "maxItems": "最多项数",
    "minLength": "最短长度",
    "maxLength": "最长长度",
}


def _text(value, size=120):
    value = " ".join((value or "").split())
    if re.search(r"(?:https?://|[A-Za-z]:\\|/(?:home|usr|tmp|var)/|Traceback |\bdef \w+\(|\bimport |\b(?:token|password|api[_-]?key)\b)", value, re.I):
        return ""
    return value if len(value) <= size else value[: size - 1] + "…"


def _outputs(op, entry):
    """复用画布输出类型，补齐须按图的入边和分区数展开的端口。"""

    def port(name, *types):
        return {"id": name, "类型": list(types)}

    if entry.get("output_ports"):
        return [{**port(p["id"], p["type"]), "说明": p["label"]} for p in entry["output_ports"]]
    if op in flow.SPLITTERS or op == "split_dataset":
        ports = [port(p["id"], "frame") for p in entry["defaults"]["parts"]]
        if op in flow.SPLITTERS:
            ports.append(port("@samples", "samples", "regression_samples", "split_pair"))
        return ports
    if op == "label_definition":
        return [port("out", "label_config"), port("data", "frame")]
    if op == "field_set":
        return [port("out", *entry["input_ports"][0]["types"])]
    if op == "define_labels":
        return [port("out", "frame", "samples", "regression_samples")]
    if op == "split_samples":
        return [port("out", "samples"), port("train", "frame"), port("test", "frame")]
    if op in flow.selection.SELECTORS:
        return [port("out", *entry["input_ports"][0]["types"]), port("fitted", "fitted")]
    return [port("out", entry["output"])]


def _inputs(op, entry):
    ports = []
    for p in entry["input_ports"]:
        name = p["id"]
        rule = "必接"
        if name in {"labels", "tuning", "reference"} or op == "label_definition" or op == "define_labels" and name == "test":
            rule = "可选"
        elif op in flow.PREDICTION_REPORTS and name == "sample":
            rule = "可选"
        elif op in flow.MODEL_PORTS and name == "test":
            rule = "训练输入为 frame 时必接，成对样本不接"
        ports.append({"id": name, "类型": list(p["types"]), "说明": p["label"], "要求": rule, "可多接": p.get("multiple", False)})
    return ports


def _wiring(op, entry):
    notes = []
    family = entry.get("family", op)
    if entry.get("data_source"):
        notes.append("仅使用当前绑定快照，源节点 params 留空。")
    if op in flow.FRAME_METHODS:
        prefix = "data" if op == "label_definition" else "out"
        notes.append(f"可接多份数据，in、in_2、in_3 分别生成 {prefix}、{prefix}_2、{prefix}_3。仅接线的分支有数据输出。")
    if op == "label_definition":
        notes.append("out 是 label_config，接下游 labels。data 是应用标签后的表。分类正类默认 1，逾期用 overdue 和 dpds，回归用 task_type=regression。")
    if op == "field_set":
        notes.append("out 继承数据类型。成对样本另接 labels 时，按任务输出 samples 或 regression_samples。")
    if op in flow.selection.SELECTORS:
        notes.append("out 继承输入类型。用成对样本进行筛选时仅在训练分区拟合。fitted 可接 apply_selection.fitted。")
    if op in flow.SPLITTERS:
        notes.append("各分区以 parts 中唯一 id 作为输出口，默认 train、test。仅两个分区时可用 @samples，首份训练、第二份评估。已标注时按任务输出 samples 或 regression_samples，未标注时输出 split_pair。")
    if op in flow.COLLECTION_INPUTS:
        notes.append("可多接端口直接使用相同 target_port，input_order 从 1 递增。每条边使用不同的上游输出。")
    if family in {"train_model", "train_regression"}:
        notes.append("使用同一标签定义和独立测试分区。split_pair 需另接标签规则到 labels。tuning 接 configure_search 的 out。")
    if op in flow.SEMI_INPUTS:
        notes.append("unlabeled 必须独立于评估样本。")
    if family == "train_graph":
        notes.append("split_graph.out 接 in，graph_search.out 可接 tuning。训练输出可接 graph_report.in。")
    if op == "temporal_graph":
        notes.append("表格接 temporal_graph，依次连接 split_graph、GCN、graph_report。user_col 留空逐笔预测，填写时按用户预测。")
    if op == "configure_search":
        notes.append("out 接模型 tuning。模型构造参数、搜索空间和指标需与下游任务匹配。")
    if op == "combine_rules":
        notes.append("规则组须来自同一次样本划分。")
    if op in flow.REPORT_INPUTS:
        notes.append("每种集合输入都至少接一条边，样本需已绑定分类标签。")
    return notes


def _legacy_models(op, spec):
    allowed = spec.get("enum")
    return sorted({alg.fixed["model"] for key, alg in flow.ALGORITHMS.items() if alg.family == op and not alg.unavailable and not operator_access(key) and (not allowed or alg.fixed["model"] in allowed)})


@lru_cache(maxsize=1)
def _registry():
    # 当前进程的公开目录初始化后不变。只保留用于发现与构图的元数据，不缓存实现、文档代码或自定义脚本。
    entries = {}
    for op, source in flow.operator_catalog().items():
        entry = {k: v for k, v in source.items() if k not in {"implementation", "implementation_api", "guide", "signature", "wiring"}}
        entry["params"] = {k: v for k, v in source["params"].items() if k not in _HIDDEN}
        entry["defaults"] = {k: v for k, v in source["defaults"].items() if k in entry["params"]}
        if op in {"train_model", "train_regression"}:
            entry["models"] = _legacy_models(op, entry["params"]["model"])
            entry["unavailable"] = not entry["models"]
        if entry.get("family", op) == "train_graph":
            entry["unavailable"] = any(find_spec(name) is None for name in ("torch", "torch_geometric"))
        entry["purpose"] = _text(source["guide"]["purpose"])
        entry["usage"] = _text(source["guide"]["usage"], 280)
        entry["ports_in"] = _inputs(op, source)
        entry["ports_out"] = _outputs(op, source)
        entries[op] = entry
    return entries


def _summary(op, entry):
    reason = operator_access(op)
    allowed = not reason
    if reason:
        reason = _text(reason) or "当前算子不开放"
    elif entry.get("unavailable"):
        reason = "当前运行环境缺少所需依赖"
    return {
        "op": op,
        "名称": entry["label"],
        "分组": entry["group"],
        "子组": entry.get("subgroup", ""),
        "权限允许": allowed,
        "可用": not reason,
        "限制": reason,
        "输入类型": sorted({t for port in entry["ports_in"] for t in port["类型"]}),
        "输出类型": sorted({t for port in entry["ports_out"] for t in port["类型"]}),
        "用途": entry["purpose"],
    }


def _page(items, page, page_size):
    start = (page - 1) * page_size
    return {"匹配数": len(items), "页码": page, "每页数量": page_size, "总页数": (len(items) + page_size - 1) // page_size}, items[start : start + page_size]


def _catalog(query="", group="", input_type="", output_type="", available_only=False, **pagination):
    entries = _registry()
    totals = Counter()
    available = Counter()
    allowed = 0
    items = []
    for op, entry in entries.items():
        summary = _summary(op, entry)
        totals[entry["group"]] += 1
        allowed += int(summary["权限允许"])
        available[entry["group"]] += int(summary["可用"])
        if available_only and not summary["可用"]:
            continue
        if group and group not in {summary["分组"], summary["子组"]}:
            continue
        if input_type and input_type not in summary["输入类型"] or output_type and output_type not in summary["输出类型"]:
            continue
        names = [op, summary["名称"], summary["分组"], summary["子组"], summary["用途"], entry.get("family", ""), entry.get("class_name", "")]
        if query.strip().casefold() in " ".join(names).casefold():
            items.append(summary)
    groups = [{"分组": name, "总数": count, "可用数": available[name]} for name, count in totals.items()]
    page, rows = _page(items, **pagination)
    return {"算子总数": len(entries), "权限允许数": allowed, "可用算子数": sum(available.values()), "分组": groups, **page, "算子": rows}


def _field(spec, definitions):
    """展开 Pydantic 1 / 2 模型结构；只投影类型及边界，避免带出内部类文档和代码示例。"""
    if "$ref" in spec:
        spec = definitions.get(spec["$ref"].split("/")[-1], {})
    item = {"类型": spec.get("type", "任意 JSON 值")}
    if spec.get("title"):
        item["名称"] = spec["title"]
    if spec.get("enum"):
        item["可选值"] = [x for x in spec["enum"] if x not in ("python", "custom", "hub")]
    for key, title in _BOUNDS.items():
        if key in spec:
            item[title] = spec[key]
    if spec.get("anyOf"):
        choices = [_field(choice, definitions) for choice in spec["anyOf"]]
        item.update(类型="或".join(choice["类型"] for choice in choices), 分支=choices)
    if isinstance(spec.get("items"), dict):
        item["元素"] = _field(spec["items"], definitions)
    if spec.get("prefixItems") or isinstance(spec.get("items"), list):
        item["各项类型"] = [_field(field, definitions) for field in spec.get("prefixItems") or spec["items"]]
    if isinstance(spec.get("additionalProperties"), dict):
        item["键值类型"] = _field(spec["additionalProperties"], definitions)
    if spec.get("properties"):
        item["字段"] = {key: _field(value, definitions) for key, value in spec["properties"].items() if key not in _HIDDEN}
        item["必填字段"] = spec.get("required", [])
    return item


@lru_cache(maxsize=1)
def _graph_options():
    from hscredit.core.models.graph.base import BaseGraphModel

    # train_graph 在构造学习器之前覆盖了这些缺省值；图类型、目标和随机种子由数据及划分节点决定。
    controlled = {"architecture", "graph_type", "task", "objective", "num_classes", "target_type", "target_edge_type", "mode", "validation_fraction", "random_state"}
    options = parameter_specs(BaseGraphModel, exclude=controlled)
    for key, value in {"max_epochs": 12, "hidden_dim": 32, "early_stopping_rounds": None, "device": "cpu"}.items():
        options[key]["default"] = value
        options[key]["description"] = {"max_epochs": "训练的最大轮数", "hidden_dim": "节点表示宽度", "early_stopping_rounds": "早停等待轮数", "device": "训练设备"}[key]
    return options


def _nested_options(entry):
    """保留节点真实参数层级。模型的 params、fit_params 与预训练参数分别校验。"""
    yield "options", entry.get("selector_options") or entry.get("class_options", {})
    if "selectors" in entry["defaults"].get("options", {}):
        yield "options", {"selectors": {"default": entry["defaults"]["options"]["selectors"], "description": "子筛选器数组，每项含 method 与可选 options，限 1 至 16 个，不能嵌套组合筛选。"}}
    if entry.get("family") == "train_graph":
        yield "params", _graph_options()
    if entry.get("family") in {"train_model", "train_regression"}:
        info = entry.get("model_info") or model_catalog()[entry["fixed"]["model"]]
        base = {}
        for key, default in info["params"].items():
            base[key] = {**info.get("parameter_specs", {}).get(key, {}), "default": default}
            if key in info.get("choices", {}):
                base[key]["choices"] = info["choices"][key]
        yield "params", {**base, **info["extra_params"]}
        yield "fit_params", info.get("fit_params", {})
        yield "pretrain_params", entry.get("pretrain_options", {})


def _parameters(op, entry):
    model = flow.OPERATORS[op][4]
    schema = model.model_json_schema() if hasattr(model, "model_json_schema") else model.schema()
    definitions = schema.get("$defs", schema.get("definitions", {}))
    result = {}
    for name, spec in entry["params"].items():
        item = _field(spec, definitions)
        item["默认值"] = entry["defaults"].get(name)
        result[name] = item
    if op == "configure_search":
        choices = entry["search_choices"]
        result["sampler"]["可选值"] = [option["value"] for option in choices["samplers"]["Optuna"]]
        result["metric"]["可选值"] = {group: [option["value"] for option in values if option["value"] != "custom"] for group, values in choices["metrics"].items()}
        result["search_space"]["说明"] = "键为下游模型开放的构造参数名。可传候选列表，或用 type、low、high 定义 int / float 区间。网格组合最多 64 组。"
        result["cv"]["最大值"] = 10
        result["n_trials"]["最大值"] = 64
    if "models" in entry:
        result["model"]["可选值"] = entry["models"]
        result["model"]["说明"] = "此为旧版模型节点。新流程请优先使用具体算法 op，并按其参数目录配置。"
    for prefix, options in _nested_options(entry):
        for key, spec in options.items():
            if parameter_access(key):
                continue
            item = {"说明": _text(spec.get("description", ""))}
            if "default" in spec:
                value = spec["default"]
                item["默认值"] = value
                item["默认类型"] = {bool: "boolean", int: "integer", float: "number", str: "string", dict: "object", list: "array"}.get(type(value), "null")
            if "choices" in spec:
                item["可选值"] = spec["choices"]
            if parameter_limit(key) is not None:
                item["最大值"] = parameter_limit(key)
            result[f"{prefix}.{key}"] = item
    return result


def _example(op, entry):
    """仅使用结构化节点示例，示例字段不取自工作区，也不返回指南中的 Python 代码。"""
    examples = {
        "label_definition": {"target": "FPD", "positive_label": 1},
        "field_set": {"mode": "keep", "fields": ["评分", "年龄"]},
        "split_stratified": {"stratify": "FPD"},
        "split_time": {"time_col": "申请日期"},
        "split_group": {"group_col": "客户编号"},
        "split_oot": {"time_col": "申请日期", "oot_start": "2025-01-01"},
        "split_condition": {"parts": [{"id": "a", "name": "低分组", "condition": {"type": "leaf", "field": "评分", "operator": "lt", "value": 600}}, {"id": "b", "name": "其余"}]},
        "merge_frames": {"on": ["客户编号"]},
        "define_rule": {"name": "低分", "expression": "评分 < 600"},
        "derive_feature": {"field_name": "金额千元", "expression": "金额 / 1000"},
        "configure_search": {"search_space": {"C": [0.1, 1.0, 10.0]}, "n_trials": 3, "cv": 3},
        "graph_search": {"search_method": "grid", "candidates": {"hidden_dim": [16, 32]}},
        "temporal_graph": {"time_col": "放款时间", "target": "FPD", "features": ["评分"], "freq": "D"},
        "exploration_report": {"features": ["评分"]},
        "feature_batch_report": {"features": ["年龄", "评分"]},
        "IVSelector": {"options": {"threshold": 0.02}},
        "QuantileBinning": {"max_bins": 5},
        "WOEEncoder": {"options": {"regularization": 1.0}},
    }
    params = examples.get(op, {})
    if op in flow.SPLITTERS:
        params.setdefault("parts", entry["defaults"]["parts"])
    if entry.get("models") and entry["defaults"]["model"] not in entry["models"]:
        params = {"model": entry["models"][0]}
    if entry.get("family") in {"train_model", "train_regression"}:
        info = entry.get("model_info") or model_catalog()[entry["fixed"]["model"]]
        params = {"params": {key: value for key, value in info["params"].items() if not parameter_access(key)}}
    if entry.get("family") == "train_graph":
        params = {"params": entry["defaults"]["params"]}
    return {"id": "node", "op": op, "params": params}


def _operator(op, query="", **pagination):
    entry = _registry().get(op)
    if entry is None:
        raise ValueError("未找到该算子，请先调用 hscredit_flow_catalog 核对 op")
    result = {
        **_summary(op, entry),
        "输入端口": entry["ports_in"],
        "输出端口": entry["ports_out"],
        "动态端口": _wiring(op, entry),
    }
    if entry.get("legacy"):
        result["历史算子"] = True
    if entry.get("graph_input"):
        result["图类型"] = entry["graph_input"]
    if not result["可用"]:
        return result
    usage = entry["usage"]
    if op == "label_definition":
        usage = "选择二分类字段、字段条件字典、逾期阈值或连续回归目标。未接入数据时仅提供可复用的标签规则。"
    if entry.get("fixed"):
        result["固定配置（无需传入）"] = entry["fixed"]
    params = _parameters(op, entry)
    keyword = query.strip().casefold()
    matches = [(name, value) for name, value in params.items() if keyword in (name + " " + str(value)).casefold()]
    page, rows = _page(matches, **pagination)
    result.update(
        接线说明=usage,
        参数路径="相对节点 params，点号代表嵌套对象。默认类型仅描述默认值。示例字段须换成已核对的字段。",
        参数总数=len(params),
        参数=dict(rows),
        示例节点=_example(op, entry),
        **page,
    )
    return result


class FlowCatalog:
    """按当前平台环境查询流程画布的算子、端口和参数。

    **参数**

    无，查询无需读取业务数据。

    **属性**

    目录及使用说明来自当前进程的算子注册表。

    **参考样例**

    >>> tools = FlowCatalog()
    >>> tools.call("hscredit_flow_operator", {"op": "IVSelector"})["名称"]  # doctest: +SKIP
    """

    @staticmethod
    def definitions():
        return deepcopy(_TOOLS)

    def call(self, name, arguments):
        validator = _VALIDATORS.get(name) if isinstance(name, str) else None
        if validator is None or not validator.is_valid(arguments):
            raise ValueError("请核对画布目录工具名、参数和分页范围")
        args = {**arguments, "page": int(arguments.get("page", 1)), "page_size": int(arguments.get("page_size", 20))}
        result = _catalog(**args) if name == "hscredit_flow_catalog" else _operator(**args)
        raw = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(raw) > 19000:
            raise ValueError("查询结果过长，请减少每页数量或指定关键词")
        return json.loads(raw)
