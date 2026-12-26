"""把平台快照以受限的内存引用交给内置 Skills，只返回聚合结果。"""

from copy import deepcopy
from functools import lru_cache
from math import isfinite

from jsonschema import Draft202012Validator

from ..skills_runtime.artifacts import _json_value
from ..skills_runtime.contracts import ExecutionContext, validate_request
from ..skills_runtime.io import InputResolver
from ..skills_runtime.objects import ObjectRegistry
from ..skills_runtime.registry import OperationRegistry
from ..utils.overdue import make_overdue_target
from .assistant_tools import table_snapshot, validate_features
from .dictionary_labels import feature_map

_SKILLS = {
    "hsbin": ("feature_bin_stats", "单个数值字段分箱，可选 method 和 bins，返回各箱坏率、WOE、IV 和 KS。"),
    "hsselect": ("selector_fit", "按 IV、KS 或缺失率筛选特征，可选 selector 和 threshold，返回逐字段指标及入选名单。"),
    "hsrule": ("rule_report", "评估单个数值字段的阈值规则，必填 operator 和 threshold，返回命中及未命中统计。"),
}
_OPTIONS = {"hsbin": {"method", "bins"}, "hsselect": {"selector", "threshold"}, "hsrule": {"operator", "threshold"}}
_REQUIRED = ["skill", "operation", "features", "target"]
_FIELD = {"type": "string", "minLength": 1, "maxLength": 128}
_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": _REQUIRED,
    "properties": {
        "skill": {"type": "string", "enum": list(_SKILLS)},
        "operation": {"type": "string", "enum": [item[0] for item in _SKILLS.values()]},
        "features": {"type": "array", "items": _FIELD, "minItems": 1, "maxItems": 32, "uniqueItems": True},
        "target": {**_FIELD, "description": "0/1 标签，1 为坏样本。指定 dpd 时填逾期天数字段。"},
        "dpd": {"type": "integer", "minimum": 0, "maximum": 3650, "description": "逾期天数大于该值计为坏样本。"},
        "method": {"type": "string", "enum": ["quantile", "uniform", "tree"], "description": "仅分箱，默认 quantile。"},
        "bins": {"type": "integer", "minimum": 2, "maximum": 8, "description": "仅分箱，默认 5。"},
        "selector": {"type": "string", "enum": ["IVSelector", "KSSelector", "NullSelector"], "description": "仅筛选，默认 IVSelector。"},
        "operator": {"type": "string", "enum": [">", ">=", "<", "<=", "==", "!="]},
        "threshold": {"type": "number", "minimum": -1e15, "maximum": 1e15, "description": "规则比较值或 0 至 1 的筛选阈值。"},
    },
}
_VALIDATOR = Draft202012Validator(_SCHEMA)


@lru_cache(maxsize=1)
def _registry():
    # 延迟加载图表和报告依赖，独立注册，隔离宿主进程自行添加的操作。
    from ..skills_runtime.operations import register_binning_operations, register_rule_operations, register_selector_operations

    registry = OperationRegistry()
    register_binning_operations(registry)
    register_rule_operations(registry)
    register_selector_operations(registry)
    return registry


def _parameters(args):
    """从明确允许的标量创建 Skill 参数，禁止直接转发调用方参数字典。"""
    if not _VALIDATOR.is_valid(args) or not isfinite(args.get("threshold", 0)):
        raise ValueError("技能参数不符合要求，请用 hscredit_skills 查看用法")
    skill = args["skill"]
    if args["operation"] != _SKILLS[skill][0] or set(args).difference(_REQUIRED, {"dpd"}, _OPTIONS[skill]):
        raise ValueError("技能与操作或参数不匹配")
    if skill == "hsselect":
        selector = args.get("selector", "IVSelector")
        options = {"target": "label", "n_jobs": 1}
        if "threshold" in args:
            if not 0 <= args["threshold"] <= 1:
                raise ValueError("筛选阈值需在 0 至 1 之间")
            options["threshold"] = args["threshold"]
        return {"selector": selector, "selector_params": options}
    if len(args["features"]) != 1:
        raise ValueError("分箱和规则评估每次只接受一个数值字段")
    if skill == "hsrule":
        if not _OPTIONS[skill].issubset(args):
            raise ValueError("评估规则需要比较符 operator 和数值阈值 threshold")
        # 规则中只出现固定别名、枚举比较符和有限数字，不插入真实字段名。
        return {"rules": [f"f0 {args['operator']} {args['threshold']}"]}
    return {
        "feature": "f0",
        "method": args.get("method", "quantile"),
        "max_n_bins": int(args.get("bins", 5)),
        "round_digits": False,
        "n_jobs": 1,
    }


def _execute(frame, args, parameters):
    registry = _registry()
    request = validate_request(
        args["skill"],
        {
            "version": "1",
            "operation": args["operation"],
            "inputs": {"data": {"kind": "object_ref", "ref": "snapshot"}},
            "parameters": {"target": "label", **parameters},
            "environment": {"mode": "current", "install_missing": False},
        },
        registry,
    )
    objects = {"snapshot": frame}
    context = ExecutionContext(request, objects, resolver=InputResolver(ObjectRegistry(objects)), summary_only=True)
    return registry.get(request.skill, request.operation).handler(context)["summary"]


def _metrics(table, columns):
    # 当前只允许单特征单标签；绝不将截断预览当作全量分箱展示。
    if len(table["preview"]) != table["rows"]:
        raise ValueError("统计结果过多，请减少分箱数")
    return [{key: row[key] for key in columns} for row in table["preview"]]


class AssistantSkills:
    """在固定数据集版本内调用可用的风控技能。

    **参数**

    :param workspace: 平台工作区。
    :param dataset_id: 当前选定的表格数据集标识。
    :param revision: 调用时锁定的数据版本。

    **属性**

    :ivar revision: 技能读取的快照版本。

    **参考样例**

    >>> skills = AssistantSkills(workspace, dataset_id, revision)  # doctest: +SKIP
    >>> skills.call("hscredit_skills", {})  # doctest: +SKIP
    """

    def __init__(self, workspace, dataset_id, revision):
        self.workspace = workspace
        self.dataset_id = dataset_id
        self.revision = revision

    @staticmethod
    def catalog():
        """返回平台内嵌的技能清单。"""
        return [{"name": key, "operation": item[0], "description": item[1]} for key, item in _SKILLS.items()]

    @staticmethod
    def definitions():
        """返回 MCP tools/list 格式的发现与执行工具。"""
        return [
            {
                "name": "hscredit_skills",
                "description": "查看当前平台允许调用的技能、操作名和参数用法。",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "hscredit_run_skill",
                "description": "在当前快照执行 hsbin 分箱、hsselect 特征筛选或 hsrule 规则评估。先用 hscredit_skills 查询参数。",
                "inputSchema": deepcopy(_SCHEMA),
            },
        ]

    def _frame(self, args, parameters):
        metadata = table_snapshot(self.workspace, self.dataset_id, self.revision)
        features, target = args["features"], args["target"]
        kinds = {field["name"]: field["kind"] for field in metadata["columns"]}
        validate_features(metadata, features, target)
        if kinds.get(target) != "numeric":
            raise ValueError("请选择数值型目标字段")
        if parameters.get("selector") != "NullSelector" and any(kinds[f] != "numeric" for f in features):
            raise ValueError("该技能仅支持数值特征，类别字段可做缺失率筛选")
        if metadata["rows"] * (len(features) + 1) > 5_000_000:
            raise ValueError("投影超过 500 万个单元格，请分批选择字段或使用平台后台任务")
        try:
            frame = self.workspace.read_snapshot_columns(metadata, [*features, target])
        except (OSError, ValueError):
            raise ValueError("读取指定版本的字段失败，请确认数据集仍然可用") from None
        # 统一使用内部别名，避免表达式解析器将含特殊字符的列名识别为运算。
        names = feature_map(frame)
        frame.attrs.pop("_hs_dictionary", None)
        frame.columns = [f"f{i}" for i in range(len(features))] + ["label"]
        if "dpd" in args:
            frame["label"] = make_overdue_target(frame["label"], int(args["dpd"]))
        frame = frame.dropna(subset=["label"]).copy()
        if frame.empty or not frame["label"].isin([0, 1]).all():
            raise ValueError("目标须为非空的 0/1 标签，逾期天数请指定 dpd")
        if args["skill"] == "hsbin" and frame["label"].nunique() < 2:
            raise ValueError("分箱统计需要同时包含好坏样本")
        frame["label"] = frame["label"].astype(int)
        return frame, names

    def call(self, name, arguments):
        """运行已登记的摘要操作，禁止外部制品、路径和运行环境参数。"""
        if name == "hscredit_skills" and arguments == {}:
            return {
                "技能": [{"技能名": key, "操作": op, "用法": desc} for key, (op, desc) in _SKILLS.items()],
                "调用": "hscredit_run_skill 必填 skill、operation、features 和 target。默认剔除缺失标签，可用 dpd 构造逾期标签。缺失率筛选可使用类别字段，其他操作限数值字段。",
            }
        if name != "hscredit_run_skill":
            raise ValueError("技能工具不存在或参数不正确")
        parameters = _parameters(arguments)
        frame, names = self._frame(arguments, parameters)
        features = arguments["features"]
        if arguments["skill"] in {"hsbin", "hsrule"} and features[0] in names:
            parameters["desc"] = names[features[0]]
        try:
            summary = _execute(frame, arguments, parameters)
        except Exception:
            # 库异常可能包含路径或原始样本值，不能回传至模型。
            raise ValueError("技能计算失败，请检查有效样本、字段类型和标签分布") from None
        result = {
            "技能": arguments["skill"],
            "操作": arguments["operation"],
            "数据版本": self.revision,
            "特征": features,
            "目标": arguments["target"],
            "有效样本数": len(frame),
        }
        if names:
            result["字段含义"] = names
        if "dpd" in arguments:
            result["坏样本条件"] = f"{arguments['target']} > {arguments['dpd']}"
        if arguments["skill"] == "hsselect":
            aliases = dict(zip(frame.columns[:-1], features))
            result["入选特征"] = [aliases[key] for key in summary["selected"]]
            result["筛选明细"] = [{**row, "特征": aliases[row["特征"]]} for row in summary["decisions"]]
        elif arguments["skill"] == "hsrule":
            result["规则条件"] = f"{features[0]} {arguments['operator']} {arguments['threshold']}"
            result["规则效果"] = _metrics(summary["reports"][0], ["分箱", "样本总数", "坏样本数", "坏样本率", "样本占比", "LIFT值", "风险拒绝比", "召回率", "精确率"])
        else:
            result["分箱方法"] = parameters["method"]
            result["分箱统计"] = _metrics(summary, ["分箱标签", "样本总数", "坏样本数", "坏样本率", "分档WOE值", "分档IV值", "指标IV值", "分档KS值", "LIFT值"])
        return _json_value(result)
