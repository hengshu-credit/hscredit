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
from .assistant_flow import FLOW_SKILL
from .assistant_guide import GUIDE_SKILL
from .assistant_rules import _CONDITION
from .assistant_skill_sources import get_skill_sources
from .assistant_tools import _BINS, _FIELD, _LABEL, _bin_table, _label_config, _tool, read_skill_frame, table_snapshot, validate_features
from .dictionary_labels import feature_map
from .targets import label_map

_INTERACTIVE = {
    "hsbin": ("feature_bin_stats", "对一个或多个数值、类别字段分箱，返回逐箱坏率、WOE、IV 和 KS。支持逾期阈值和指定正类。"),
    "hsselect": ("selector_fit", "按 IV、KS 或缺失率筛选多个字段，返回逐字段指标及入选名单。缺失率筛选可不指定标签。"),
    "hsrule": ("rule_report", "评估单个或组合数值门槛的命中和未命中表现，也可对比多条规则的独立、增量和金额效果。"),
}
_SKILLS = {
    "hscredit": ("capabilities", "查询内置技能与可用工具，按分析目标选择合适的技能。"),
    "hsbin": _INTERACTIVE["hsbin"],
    "hsselect": _INTERACTIVE["hsselect"],
    "hsmodel": ("model_fit", "配置、预检和运行模型训练或多模型对比，评估训练集和测试集表现。"),
    "hsrule": _INTERACTIVE["hsrule"],
    "hsviz": ("plot", "绘制分箱图、直方图、相关性热力图或评分评估曲线，可批量交付 PNG 图片。"),
    "hsreport": ("auto_feature_analysis", "配置并生成三方特征分析报告，查询模型评估报告与制品。"),
    "hsexcel": ("workbook", "创建、保存或导出各类 Excel 表格的默认技能。支持用户提供的内容、平台目录、字段明细和分箱，能分工作表或同表纵向排版。"),
    "hswriter": ("公众号写作", "研究、撰写或审校风控公众号文章，按衡枢风控实验室风格组织案例和 Article Studio Markdown。无需选数据集。"),
}
_JOBS = {"hsmodel": "model", "hsreport": "third_party"}
_WORKSPACE_SKILLS = {item["name"]: item for item in (FLOW_SKILL, GUIDE_SKILL)}
_JOB_GUIDE = """先核对数据版本、标签口径和决策时可用的特征，调用 hscredit_plan_job 预检。
仅当用户明确要求执行时，用同一引用和预检返回的提交参数调用 hscredit_submit_job。宽表回执提示保留原始参数时，原样提交全部字段。
通过 hscredit_job 查询任务状态和制品，已提交不等于成功。"""
_WORKBOOK_GUIDE = """本轮用户明确要求创建、保存或导出 Excel 时，默认调用 hscredit_export_workbook，由 hscredit 的 ExcelWriter 和 dataframe2excel 写入。仅查询、讲解或预览时不写文件。
普通表格无需平台数据集、引用或标签。按顺序提交 blocks，例如 {"blocks":[{"type":"table","sheet_name":"采购","title":"采购清单","columns":["物品","数量"],"rows":[["笔记本",3]]}]}。
table 可直接写入用户指定的任意表格内容或已核实的结果。每行与表头列数一致，缺失值用 null，需要百分比格式时用 percent_cols 指定列名。不得编造数据或导出原始客户样本。
工作簿主题色 theme_color 放在顶层。未指定时省略，指定时从工具列出的 HSCredit 色卡中选择。
数据集总览可直接传 {"blocks":[{"type":"catalog"},{"type":"catalog_fields"}]}，自动覆盖可见目录全部匹配项。可用 query 按名称筛选，无需选择单个数据集或提供标签。
指定表格用本轮 reference。fields 列出字段类型、缺失和唯一值等明细，features 可指定多个字段，省略即全部。binning 需 features 和 target，可选 positive_label 或 dpd、method 和 bins。
各块可加 title 和 sheet_name。不同表名分表，同名按顺序纵向追加。只做数值特征分箱也可用 hscredit_export_skill，skill=hsexcel，单字段沿用 dataframe_to_excel，多字段自动分表。
按回执交付工作区文件名和工作表清单，不自行指定路径。"""
_GUIDES = {
    "hscredit": "调用 hscredit_skills 查当前目录。风控公众号写作、改稿和排版时加载 hswriter。创建、保存或导出 Excel 默认用 hsexcel。查数据集用 hscredit_datasets，查任务用 hscredit_recent_jobs。不能把演示数据当作平台清单。",
    "hsbin": "传 features 和 target，method 可选 quantile、uniform、tree、chi，bins 为 2 到 20。类别箱按编号展示。多字段按回执的“还有更多”递增 page。导出整表用 hsexcel。",
    "hsselect": "传 features 和 selector。IVSelector、KSSelector 需 target，允许数值和类别字段。NullSelector 不传 target 时按全样本计算缺失率，传入则只用有效标签样本。建模时将筛选放到训练折内。",
    "hsmodel": "用 models 选择或比较算法，多个模型共用留出集。sample_key 可按组隔离训练和测试，不能入模。selector=iv_batch 仅用于无交叉验证的单模型。核对 test_size 和 cv。比较测试 AUC、KS 与训练差距。",
    "hsrule": '单条传 features 数组、operator、threshold。组合传 rules 数组，每项如 {"feature":"评分","operator":"<","threshold":560}，logic=all 表示同时满足，any 表示任一满足。均需 target。多条独立及增量比较用 hscredit_rule_compare，金额口径另传 amount。',
    "hsviz": "按回执交付工作区文件。需要分箱表时用 hsexcel。已有模型报告中的图表先查 hscredit_job。",
    "hsreport": "按需指定 date、amount、freq、corr、pictures、dropna、margins 和 long_format。多个逾期阈值用 target 和 dpds，例如 [7,3,0]，按严格大于计算；字段概况使用首阈值。不得同时传 dpd 或 positive_label。已有模型先查询其评估报告，无需重新训练。",
    "hsexcel": "需要完整特征分析报告时用 hsreport。",
}


def _route(name):
    """Web 仅接受平台快照和受控参数，独立 Skill 的命令行选项不直接透传。"""
    if name in _INTERACTIVE:
        return "hscredit_run_skill", f"调用 hscredit_run_skill，skill={name}，operation={_SKILLS[name][0]}。二分类正类用 positive_label，逾期天数用 dpd，二者互斥。"
    if name in _JOBS:
        return "hscredit_plan_job", f"任务类型 kind={_JOBS[name]}。{_JOB_GUIDE}"
    if name == "hsexcel":
        return "hscredit_export_workbook", _WORKBOOK_GUIDE
    if name == "hsviz":
        return "hscredit_export_skill", "用户要求绘图时调用 hscredit_export_skill，skill=hsviz，features 可传多个字段。plot 默认 bin_plot，按特征分别绘制。hist_plot 可省略标签，corr_plot 传多个数值字段且不传标签。roc_plot、ks_plot、pr_plot、lift_plot、gain_plot、calibration_plot 使用已有风险分或坏样本概率，校准图只用概率。分箱和评估须传 target，可选 positive_label 或 dpd。"
    return "hscredit_skills", ""


def _web_skill(name, source):
    operation, description = _SKILLS[name]
    tool, route = _route(name)
    if name == "hswriter":
        # 原生聊天模式没有 MCP 也能使用完整写作规范，不能指向仅独立安装才有的文件。
        body = "\n".join(line for line in source["body"].splitlines() if "(scripts/check_references.py)" not in line)
        body = body.replace("(references/operations.md)", "(#写作参考与成稿核对)")
        guide = f"""{body}

{source["operations"]}

工作台可用 {tool} 查询本技能说明。{operation}由当前对话模型完成，不调用计算或导出工具来写稿。"""
        return {"name": name, "description": description, "operation": operation, "tool": tool, "guide": guide}
    title = source["body"].splitlines()[0]
    guide = f"""{title}

本技能对应 HSCredit 的 {operation}。{route}{_GUIDES[name]}
仅使用当前会话开放的工具。需要平台数据时，优先使用本轮引用，否则先查平台目录。
不要安装依赖、执行本机脚本或读取任意路径。
独立版的技能正文与操作参考可调用 hscredit_skills，传入 skill={name} 和 section=manual 或 operations。"""
    return {"name": name, "description": description, "operation": operation, "tool": tool, "guide": guide}


_DIRECTORY = _tool(
    "hscredit_skills",
    "无需选数据即可查看全部 HSCredit 内置技能及 Web 调用入口。指定 skill 查看单项，section=manual 或 operations 可查独立版原文。",
    {"skill": {"type": "string", "enum": [*_SKILLS, *_WORKSPACE_SKILLS]}, "section": {"type": "string", "enum": ["web", "manual", "operations"], "default": "web"}},
)
_DIRECTORY_VALIDATOR = Draft202012Validator(_DIRECTORY["inputSchema"])


def _directory(args):
    if not _DIRECTORY_VALIDATOR.is_valid(args):
        raise ValueError("请核对技能名和参考内容类型")
    name, section = args.get("skill"), args.get("section", "web")
    if name in _WORKSPACE_SKILLS:
        item = _WORKSPACE_SKILLS[name]
        if section != "web":
            return {"技能名": name, "范围": "工作台专用技能", "参考资料": item["guide"]}
        return {"技能": [{"技能名": name, "操作": item["operation"], "Web工具": item["operation"], "用法": item["description"], "调用说明": item["guide"]}]}
    sources = get_skill_sources()
    if section != "web":
        if not name:
            raise ValueError("查看独立版说明请指定技能名")
        return {
            "技能名": name,
            "范围": "公众号写作与排版参考，由对话模型直接使用。" if name == "hswriter" else "以下仅为独立版 Python 技能参考，不能据此执行脚本或扩展 Web 工具权限。",
            "参考资料": sources[name]["body" if section == "manual" else "operations"],
        }
    items = []
    for key in [name] if name else _SKILLS:
        item = _web_skill(key, sources[key])
        summary = {"技能名": key, "操作": item["operation"], "Web工具": item["tool"], "用法": item["description"]}
        if name:
            summary["调用说明"] = item["guide"]
        items.append(summary)
    result = {"技能": items, "调用": "使用各技能标明的 Web 工具，以当前会话开放范围为准。图表和 Excel 导出仅在本机公共工作台可用。"}
    if not name:
        result["工作台专用技能"] = [{"技能名": key, "Web工具": spec["operation"], "用法": spec["description"]} for key, spec in _WORKSPACE_SKILLS.items()]
    return result


_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["skill", "operation"],
    "properties": {
        "skill": {"type": "string", "enum": list(_INTERACTIVE)},
        "operation": {"type": "string", "enum": [item[0] for item in _INTERACTIVE.values()]},
        "features": {"type": "array", "items": _FIELD, "minItems": 1, "maxItems": 32, "uniqueItems": True},
        **_LABEL,
        **_BINS,
        "page": {"type": "integer", "minimum": 1, "maximum": 32, "description": "仅多字段分箱，按字段分页，每次传同一组 features"},
        "selector": {"type": "string", "enum": ["IVSelector", "KSSelector", "NullSelector"], "description": "默认 IVSelector，只有 NullSelector 可不传 target"},
        "operator": _CONDITION["properties"]["operator"],
        "threshold": {**_CONDITION["properties"]["threshold"], "description": "规则比较值或 0 至 1 的筛选阈值"},
        "rules": {"type": "array", "items": _CONDITION, "minItems": 1, "maxItems": 5, "description": "组合规则，各项传 feature、operator 和 threshold，须指定 logic，不再传 features"},
        "logic": {"type": "string", "enum": ["all", "any"], "description": "组合规则的全部命中或任一命中"},
    },
    "oneOf": [
        {"properties": {"skill": {"const": "hsbin"}, "operation": {"const": "feature_bin_stats"}}, "required": ["features", "target"]},
        {
            "properties": {"skill": {"const": "hsselect"}, "operation": {"const": "selector_fit"}, "threshold": {"minimum": 0, "maximum": 1}},
            "required": ["features"],
            "anyOf": [{"required": ["target"]}, {"required": ["selector"], "properties": {"selector": {"const": "NullSelector"}}}],
        },
        {"properties": {"skill": {"const": "hsrule"}, "operation": {"const": "rule_report"}, "features": {"maxItems": 1}}, "required": ["features", "target", "operator", "threshold"]},
        {"properties": {"skill": {"const": "hsrule"}, "operation": {"const": "rule_report"}}, "required": ["rules", "logic", "target"]},
    ],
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
    """只传递按技能校验过的选项。所有表达式使用固定别名和有限数值。"""
    if not _VALIDATOR.is_valid(args) or any(isinstance(v, float) and not isfinite(v) for v in args.values()):
        raise ValueError("技能参数不符合要求，请用 hscredit_skills 查看用法")
    if "target" in args:
        _label_config(args)
    elif "positive_label" in args or "dpd" in args:
        raise ValueError("请为坏样本条件指定标签字段")
    skill = args["skill"]
    allowed = {"hsbin": {"features", "bins", "method", "page"}, "hsselect": {"features", "selector", "threshold"}, "hsrule": {"rules", "logic"} if "rules" in args else {"features", "operator", "threshold"}}
    if set(args).difference({"skill", "operation"}, _LABEL, allowed[skill]):
        raise ValueError("技能与操作或参数不匹配")
    if skill == "hsselect":
        options = {"target": "label", "n_jobs": 1}
        if "threshold" in args:
            options["threshold"] = args["threshold"]
        return {"selector": args.get("selector", "IVSelector"), "selector_params": options}
    if skill == "hsrule":
        rules = args["rules"] if "rules" in args else [{"feature": args["features"][0], "operator": args["operator"], "threshold": args["threshold"]}]
        if any(not isfinite(r["threshold"]) for r in rules):
            raise ValueError("规则门槛必须是有限数值")
        aliases = {field: f"f{i}" for i, field in enumerate(dict.fromkeys(r["feature"] for r in rules))}
        expressions = []
        for rule in rules:
            col = aliases[rule["feature"]]
            expressions.append(f"({col}.notna() & ({col} {rule['operator']} {rule['threshold']}))")
        joiner = " | " if args.get("logic") == "any" else " & "
        return {"rules": [joiner.join(expressions)], "round_digits": False}
    return {"method": args.get("method", "quantile"), "max_n_bins": int(args.get("bins", 5)), "round_digits": False, "n_jobs": 1}


def _execute(frame, args, parameters):
    registry = _registry()
    request = validate_request(
        args["skill"],
        {
            "version": "1",
            "operation": args["operation"],
            "inputs": {"data": {"kind": "object_ref", "ref": "snapshot"}},
            "parameters": {**({"target": "label"} if "target" in args else {}), **parameters},
            "environment": {"mode": "current", "install_missing": False},
        },
        registry,
    )
    objects = {"snapshot": frame}
    context = ExecutionContext(request, objects, resolver=InputResolver(ObjectRegistry(objects)), summary_only=True)
    return registry.get(request.skill, request.operation).handler(context)["summary"]


def _metrics(table, columns):
    # 每张表都应完整，不能将截断预览当作全量分箱。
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
    def catalog(*, writing_only=False):
        """没有表格时仍可加载不依赖数据的写作技能。"""
        sources = get_skill_sources()
        names = ("hswriter",) if writing_only else _SKILLS
        return [_web_skill(key, sources[key]) for key in names]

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
        from .assistant_exports import EXPORT_SCHEMA

        return {
            "name": "hscredit_export_skill",
            "description": "hsviz 生成分箱、分布、相关性或评分评估图，一次最多 8 张 PNG。此入口兼容 hsexcel 数值分箱表。创建或保存 Excel 默认用 hscredit_export_workbook。",
            "inputSchema": deepcopy(EXPORT_SCHEMA),
        }

    def _export(self, name, arguments):
        from .assistant_exports import export_charts, export_skill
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
                if isinstance(arguments, dict) and arguments.get("skill") == "hsviz":
                    charts = export_charts(self.workspace, meta, arguments, Path(folder))
                    if len(charts) > 1:
                        files = [{"字段": summary["字段"], "工作区文件": self.publish(source)} for source, summary in charts]
                        return {"技能": "hsviz", "操作": "plot", "图表": arguments.get("plot", "bin_plot"), "数据版本": self.revision, "图片清单": files, "获取方式": "点击工作区旁的文件夹图标，预览或下载文件"}
                    ((source, summary),) = charts
                else:
                    source, summary = export_skill(self.workspace, meta, arguments, Path(folder))
            filename = self.publish(source)
        return {**summary, "工作区文件": filename, "获取方式": "点击工作区旁的文件夹图标，预览或下载文件"}

    def _frame(self, args, features):
        metadata = table_snapshot(self.workspace, self.dataset_id, self.revision)
        target = args.get("target")
        kinds = {field["name"]: field["kind"] for field in metadata["columns"]}
        validate_features(metadata, features, target)
        if args["skill"] == "hsrule" and any(kinds[f] != "numeric" for f in features):
            raise ValueError("规则门槛只接受数值字段")
        if args.get("selector") != "NullSelector" and any(kinds[f] == "date" for f in features):
            raise ValueError("请选择数值或类别特征")
        columns = [*features, target] if target else features
        if metadata["rows"] * len(columns) > 5_000_000:
            raise ValueError("投影超过 500 万个单元格，请分批选择字段或使用平台后台任务")
        frame = read_skill_frame(self.workspace, metadata, columns, args)
        names = feature_map(frame)
        frame.attrs.clear()
        if target:
            try:
                label = next(iter(label_map(frame, _label_config(args), evaluation=True).values()))
            except (TypeError, ValueError):
                raise ValueError("请检查二分类正类或逾期天数设置") from None
            frame = frame.loc[label.notna(), features].copy()
            if frame.empty or (args["skill"] == "hsbin" and label.nunique() < 2):
                raise ValueError("缺少有效标签，分箱需要同时包含好坏样本")
        # 统一使用内部别名，防止字段名变成可执行表达式。
        frame.columns = [f"f{i}" for i in range(len(features))]
        if target:
            frame["label"] = label.loc[frame.index].astype(int)
        return frame, names, kinds

    def call(self, name, arguments):
        """运行已登记的摘要操作，禁止外部制品、路径和运行环境参数。"""
        if name == "hscredit_skills":
            return _directory(arguments)
        if name in {"hscredit_export_skill", "hscredit_export_workbook"}:
            return self._export(name, arguments)
        if name != "hscredit_run_skill":
            raise ValueError("技能工具不存在或参数不正确")
        parameters = _parameters(arguments)
        skill = arguments["skill"]
        features = arguments["features"] if "features" in arguments else list(dict.fromkeys(rule["feature"] for rule in arguments["rules"]))
        paging = {}
        if skill == "hsbin":
            # 按整个字段分页，避免多个统计表超过工作台回执限制。
            size = min(10, 60 // (parameters["max_n_bins"] + 1))
            page = int(arguments.get("page", 1))
            start = (page - 1) * size
            if start >= len(features):
                raise ValueError("分箱页码超出所选字段范围")
            if len(features) > 1:
                paging = {"总字段数": len(features), "页码": page, "还有更多": start + size < len(features)}
            features = features[start : start + size]
        frame, names, kinds = self._frame(arguments, features)
        result = {
            "技能": skill,
            "操作": arguments["operation"],
            "数据版本": self.revision,
            "特征": features,
            "有效样本数": len(frame),
            **paging,
        }
        if "target" in arguments:
            result["目标"] = arguments["target"]
        if names:
            result["字段含义"] = names
        if "dpd" in arguments:
            result["坏样本条件"] = f"{arguments['target']} > {arguments['dpd']}"
        elif "positive_label" in arguments:
            positive = arguments["positive_label"]
            result["坏样本条件"] = f"{arguments['target']} = {positive if not isinstance(positive, str) else '指定正类'}"
        try:
            if skill == "hsbin":
                tables = []
                for i, feature in enumerate(features):
                    col = f"f{i}"
                    params = {**parameters, "feature": col}
                    if feature in names:
                        params["desc"] = names[feature]
                    metrics = ["分箱标签", "样本总数", "坏样本数", "坏样本率", "分档WOE值", "分档IV值", "指标IV值", "分档KS值", "LIFT值"]
                    if kinds[feature] == "category":
                        # 复用工作簿的脱敏箱号和缺失箱，不能按排序后的行号推断箱号。
                        _, table = _bin_table(frame, {"target": "label"}, col, parameters["method"], parameters["max_n_bins"])
                        rows = table[metrics].to_dict("records")
                    else:
                        rows = _metrics(_execute(frame[[col, "label"]], arguments, params), metrics)
                    tables.append({"字段": feature, "分箱统计": rows})
                result["分箱方法"] = parameters["method"]
                if paging:
                    result["逐字段统计"] = tables
                else:
                    result["分箱统计"] = tables[0]["分箱统计"]
            elif skill == "hsselect":
                summary = _execute(frame, arguments, parameters)
                aliases = {f"f{i}": feature for i, feature in enumerate(features)}
                result["入选特征"] = [aliases[key] for key in summary["selected"]]
                result["筛选明细"] = [{**row, "特征": aliases[row["特征"]]} for row in summary["decisions"]]
            else:
                summary = _execute(frame, arguments, parameters)
                if "rules" in arguments:
                    joiner = " 或 " if arguments["logic"] == "any" else " 且 "
                    result["规则条件"] = joiner.join(f"({r['feature']} {r['operator']} {r['threshold']})" for r in arguments["rules"])
                else:
                    result["规则条件"] = f"{features[0]} {arguments['operator']} {arguments['threshold']}"
                result["规则效果"] = _metrics(summary["reports"][0], ["分箱", "样本总数", "坏样本数", "坏样本率", "样本占比", "LIFT值", "风险拒绝比", "召回率", "精确率"])
        except Exception:
            # 库异常可能包含路径或原始样本值，不能回传至模型。
            raise ValueError("技能计算失败，请检查有效样本、字段类型和标签分布") from None
        return _json_value(result)
