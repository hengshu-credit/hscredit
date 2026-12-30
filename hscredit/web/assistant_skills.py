"""发布 HSCredit 内置技能目录，并通过受限的 Web 工具使用当前版本的数据。"""

import tempfile
from copy import deepcopy
from functools import lru_cache
from math import isfinite
from pathlib import Path

from jsonschema import Draft202012Validator

from ..skills_runtime.artifacts import _json_value
from ..skills_runtime.contracts import ExecutionContext, validate_request
from ..skills_runtime.io import InputResolver
from ..skills_runtime.objects import ObjectRegistry
from ..skills_runtime.registry import OperationRegistry
from ..utils.overdue import make_overdue_target
from .assistant_skill_sources import get_skill_sources
from .assistant_tools import _tool, table_snapshot, validate_features
from .dictionary_labels import feature_map

_INTERACTIVE = {
    "hsbin": ("feature_bin_stats", "单个数值字段分箱，可选 method 和 bins，返回各箱坏率、WOE、IV 和 KS。"),
    "hsselect": ("selector_fit", "按 IV、KS 或缺失率筛选特征，可选 selector 和 threshold，返回逐字段指标及入选名单。"),
    "hsrule": ("rule_report", "评估单个数值字段的阈值规则，必填 operator 和 threshold，返回命中及未命中统计。"),
}
_SKILLS = {
    "hscredit": ("capabilities", "查询内置技能与可用工具，按分析目标选择合适的技能。"),
    "hsbin": _INTERACTIVE["hsbin"],
    "hsselect": _INTERACTIVE["hsselect"],
    "hsmodel": ("model_fit", "配置、预检和运行模型训练或多模型对比，评估训练集和测试集表现。"),
    "hsrule": _INTERACTIVE["hsrule"],
    "hsviz": ("plot", "在工作区生成数值特征的分箱统计图，交付 PNG 图片。"),
    "hsreport": ("auto_feature_analysis", "配置并生成三方特征分析报告，查询模型评估报告与制品。"),
    "hsexcel": ("workbook", "导出数据集目录、字段明细、多特征分箱和自定义汇总表。一个 Excel 可分多个工作表，也可在同一工作表纵向排版。"),
}
_JOBS = {"hsmodel": "model", "hsreport": "third_party"}
_JOB_GUIDE = """先核对数据版本、标签口径和决策时可用的特征，调用 hscredit_plan_job 预检。
仅当用户明确要求执行时，用同一引用和预检返回的提交参数调用 hscredit_submit_job。
通过 hscredit_job 查询任务状态和制品，已提交不等于成功。"""
_WORKBOOK_GUIDE = """用户要求导出 Excel 时，调用 hscredit_export_workbook，一次传入按交付顺序排列的 blocks。
数据集总览可直接传 {"blocks":[{"type":"catalog"},{"type":"catalog_fields"}]}，自动覆盖可见目录全部匹配项。可用 query 按名称筛选，无需选择单个数据集或提供标签。
指定表格用本轮 reference。fields 列出字段类型、缺失和唯一值等明细，features 可指定多个字段，省略即全部。binning 需 features 和 target，可选 positive_label 或 dpd、method 和 bins。
已有汇总结果用 {"type":"table","columns":["指标","值"],"rows":[["样本数",100]]}。只使用已核实的数据，禁止编造或传入客户样本。
各块可加 title 和 sheet_name。不同表名分表，同名按顺序纵向追加。只做数值特征分箱也可用 hscredit_export_skill，skill=hsexcel，单字段沿用 dataframe_to_excel，多字段自动分表。
按回执交付工作区文件名和工作表清单，不自行指定路径。"""
_GUIDES = {
    "hscredit": "调用 hscredit_skills 查当前目录。识别用户要做的事后直接使用对应工具。查数据集用 hscredit_datasets，查任务用 hscredit_recent_jobs。不能把演示数据当作平台清单。",
    "hsbin": "用 method 与 bins 指定分箱方法和箱数。需要类别分箱或指定二分类正类时用 hscredit_binning。",
    "hsselect": "按 selector 选择 IVSelector、KSSelector 或 NullSelector。说明各字段的入选或剔除依据，建模时把筛选放到训练折内。",
    "hsmodel": "用 models 选择算法，多个模型共用留出集。核对 test_size、selector 和 cv。比较测试 AUC、KS 与训练差距，避免用测试集选参数。",
    "hsrule": "提供一个数值字段和 operator、threshold。多条门槛用 hscredit_rule_compare 比较独立命中和增量命中，金额与件数分别解读。",
    "hsviz": "输出分箱图 PNG。需要对照数值时用相同口径的 hscredit_binning。",
    "hsreport": "按需指定 date、amount、freq 和 corr。已有模型先查询其评估报告，无需重新训练。不得把某一张统计表当作完整报告。",
    "hsexcel": "需要完整特征分析报告时用 hsreport。",
}


def _route(name):
    """Web 仅接受平台快照和受控参数，独立 Skill 的命令行选项不直接透传。"""
    if name in _INTERACTIVE:
        return "hscredit_run_skill", f"调用 hscredit_run_skill，skill={name}，operation={_SKILLS[name][0]}，同时传入 features 与 target。"
    if name in _JOBS:
        return "hscredit_plan_job", f"任务类型 kind={_JOBS[name]}。{_JOB_GUIDE}"
    if name == "hsexcel":
        return "hscredit_export_workbook", _WORKBOOK_GUIDE
    if name == "hsviz":
        return "hscredit_export_skill", "用户要求绘图时调用 hscredit_export_skill，skill=hsviz，features 填一个数值字段，target 填标签。可选 positive_label 或 dpd，默认等频 5 箱。"
    return "hscredit_skills", ""


def _web_skill(name, source):
    operation, description = _SKILLS[name]
    tool, route = _route(name)
    title = source["body"].splitlines()[0]
    guide = f"""{title}

本技能对应 HSCredit 的 {operation}。{route}{_GUIDES[name]}
仅使用当前会话开放的工具。需要数据时，优先使用本轮引用，否则先查平台目录。
不要安装依赖、执行本机脚本或读取任意路径。
独立版的技能正文与操作参考可调用 hscredit_skills，传入 skill={name} 和 section=manual 或 operations。"""
    return {"name": name, "description": description, "operation": operation, "tool": tool, "guide": guide}


_DIRECTORY = _tool(
    "hscredit_skills",
    "无需选数据即可查看全部 HSCredit 内置技能及 Web 调用入口。指定 skill 查看单项，section=manual 或 operations 可查独立版原文。",
    {"skill": {"type": "string", "enum": list(_SKILLS)}, "section": {"type": "string", "enum": ["web", "manual", "operations"], "default": "web"}},
)
_DIRECTORY_VALIDATOR = Draft202012Validator(_DIRECTORY["inputSchema"])


def _directory(args):
    if not _DIRECTORY_VALIDATOR.is_valid(args):
        raise ValueError("请核对技能名和参考内容类型")
    name, section = args.get("skill"), args.get("section", "web")
    sources = get_skill_sources()
    if section != "web":
        if not name:
            raise ValueError("查看独立版说明请指定技能名")
        return {
            "技能名": name,
            "范围": "以下仅为独立版 Python 技能参考，不能据此执行脚本或扩展 Web 工具权限。",
            "参考资料": sources[name]["body" if section == "manual" else "operations"],
        }
    items = []
    for key in [name] if name else _SKILLS:
        item = _web_skill(key, sources[key])
        summary = {"技能名": key, "操作": item["operation"], "Web工具": item["tool"], "用法": item["description"]}
        if name:
            summary["调用说明"] = item["guide"]
        items.append(summary)
    return {"技能": items, "调用": "使用各技能标明的 Web 工具，以当前会话开放范围为准。图表和 Excel 导出仅在本机公共工作台可用。"}


_OPTIONS = {"hsbin": {"method", "bins"}, "hsselect": {"selector", "threshold"}, "hsrule": {"operator", "threshold"}}
_REQUIRED = ["skill", "operation", "features", "target"]
_FIELD = {"type": "string", "minLength": 1, "maxLength": 128}
_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": _REQUIRED,
    "properties": {
        "skill": {"type": "string", "enum": list(_INTERACTIVE)},
        "operation": {"type": "string", "enum": [item[0] for item in _INTERACTIVE.values()]},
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
    if args["operation"] != _INTERACTIVE[skill][0] or set(args).difference(_REQUIRED, {"dpd"}, _OPTIONS[skill]):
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

    def __init__(self, workspace, dataset_id, revision, publish=None, resolve=None):
        self.workspace = workspace
        self.dataset_id = dataset_id
        self.revision = revision
        self.publish = publish
        self.resolve = resolve

    @staticmethod
    def catalog():
        """与工作台内置技能管理器共用 8 个正式技能及其平台调用指引。"""
        sources = get_skill_sources()
        return [_web_skill(key, sources[key]) for key in _SKILLS]

    @staticmethod
    def definitions(*, table=True):
        """返回 MCP tools/list 格式的发现与执行工具。"""
        if not table:
            return [deepcopy(_DIRECTORY)]
        return [
            deepcopy(_DIRECTORY),
            {
                "name": "hscredit_run_skill",
                "description": "在当前快照执行 hsbin 分箱、hsselect 特征筛选或 hsrule 规则评估。先用 hscredit_skills 查询参数。",
                "inputSchema": deepcopy(_SCHEMA),
            },
        ]

    @staticmethod
    def export_definition():
        """写入工作区的工具仅由公共工作台注册，不开放给外部聊天接口。"""
        from .assistant_exports import EXPORT_PROPERTIES, EXPORT_REQUIRED

        return _tool(
            "hscredit_export_skill",
            "hsviz 生成单字段 PNG 分箱图，hsexcel 将一个或多个数值字段分箱统计导出为 Excel。目录、字段明细和组合排版用 hscredit_export_workbook。",
            deepcopy(EXPORT_PROPERTIES),
            *EXPORT_REQUIRED,
        )

    def _export(self, name, arguments):
        from .assistant_exports import export_skill
        from .assistant_workbook import export_workbook

        if not self.publish:
            raise ValueError("仅可在本机工作台导出图表或工作簿")
        with tempfile.TemporaryDirectory(prefix="hscredit-skill-") as folder:
            if name == "hscredit_export_workbook":
                if not self.resolve:
                    raise ValueError("仅可在本机公共工作台编排工作簿")
                source, summary = export_workbook(self.workspace, arguments, Path(folder), self.resolve)
            else:
                meta = table_snapshot(self.workspace, self.dataset_id, self.revision)
                source, summary = export_skill(self.workspace, meta, arguments, Path(folder))
            filename = self.publish(source)
        return {**summary, "工作区文件": filename, "获取方式": "衡枢工具 → 工作区文件，可预览或下载"}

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
        if name == "hscredit_skills":
            return _directory(arguments)
        if name in {"hscredit_export_skill", "hscredit_export_workbook"}:
            return self._export(name, arguments)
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
