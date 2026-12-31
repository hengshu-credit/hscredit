"""助手、工作台和本地工具共用的只读使用指南。"""

import inspect
import re
import sys
import unicodedata
from copy import deepcopy
from functools import lru_cache

from jsonschema import Draft202012Validator

from .. import __version__
from .._public_api import EXPORTS
from .assistant_flow_catalog import CANVAS_GUIDE
from .assistant_topics import TOPICS

PAGES = {
    "datasets": "数据管理",
    "explore": "数据探索",
    "jupyter": "JupyterLab",
    "strategy": "策略挖掘",
    "model": "模型构建",
    "compare": "模型构建 → 模型效果对比",
    "flow": "流程画布",
    "services": "PaaS 服务",
    "third_party": "三方测试",
    "tasks": "任务管理",
    "ai": "AI 工作台",
}

GUIDE_SKILL = {
    "name": "hsguide",
    "operation": "hscredit_guide",
    "description": "仅用于概念、操作教学和 Python 签名。查实际数据集、任务或分析问题请用业务工具。",
    "guide": """本地使用指南已命中时直接回答。缺细节用 mcp__hscredit__hscredit_guide，
如 {"query":"分箱"} 或 {"api":"Rule.report"}。只传主题或接口名。
按问题选取定义、原因、操作或示例，先说结论。Web 给出真实菜单、按钮与核对方法，
Python 先确认接口和参数。示例使用虚构数据，仅供演示，不代表实际结果或执行授权。""",
}
_TOOL = {
    "name": "hscredit_guide",
    "description": "仅查概念、操作教程和 Python 签名。无法查平台数据集、任务、参数现状或实际结果。",
    "inputSchema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "query": {"type": "string", "maxLength": 100, "description": "主题或问题，如分箱、KS、模型效果对比"},
            "page": {"type": "string", "enum": list(PAGES), "description": "优先查找的业务页面"},
            "api": {
                "type": "string",
                "pattern": r"^(?:hscredit\.)?[a-zA-Z]\w*(?:\.[a-zA-Z]\w*)?$",
                "maxLength": 100,
                "description": "公开函数、类或方法，如 feature_bin_stats、OptimalBinning.fit",
            },
        },
    },
}
_VALIDATOR = Draft202012Validator(_TOOL["inputSchema"])

# 示例只包含固定的合成数据。工具返回文本，平台不执行用户或模型提供的代码。
_SAMPLE = """import pandas as pd
import hscredit as hs

# 虚构样本，1 表示坏样本
df = pd.DataFrame({
    "评分": [480, 510, 550, 600, 650, 720],
    "FPD": [1, 0, 1, 0, 0, 1],
})
"""
_BINS = _SAMPLE + """table = hs.feature_bin_stats(
    df, "评分", target="FPD", method="quantile",
    max_n_bins=2, n_jobs=1,
)
print(table[["分箱标签", "样本总数", "坏样本率", "分档WOE值", "分档IV值"]])"""
_PYTHON = {
    "binning": _BINS,
    "woe": _BINS,
    "rules": _SAMPLE
    + """table = hs.Rule("评分 < 600").report(df, target="FPD")
print(table[["分箱", "样本总数", "坏样本数", "坏样本率"]])""",
    "metrics": _SAMPLE
    + """# 示例假设评分越低，风险越高
risk = -df["评分"]
print("KS", hs.ks(df["FPD"], risk))
print("AUC", hs.auc(df["FPD"], risk))""",
    "psi": _SAMPLE
    + """baseline = df["评分"]
current = baseline + 50
print("同一批样本", hs.psi(baseline, baseline, max_n_bins=2))
print("评分整体上移", hs.psi(baseline, current, max_n_bins=2))""",
    "dpd": """import pandas as pd
import hscredit as hs

# 虚构样本，逾期天数严格大于 7 才计为坏样本
df = pd.DataFrame({"评分": [480, 530, 650, 720], "MOB1": [8, 7, 3, 0]})
table = hs.Rule("评分 < 600").report(df, overdue=["MOB1"], dpds=[7])
print(table)""",
}


def _normalize(text):
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    text = re.sub(r"(?<=[a-z0-9]) (?=[一-龥])|(?<=[一-龥]) (?=[a-z0-9])", "", text)
    return re.sub(r"(?<![a-z0-9_])dpd(?=\d)", "dpd ", text)


@lru_cache(maxsize=1)
def _index():
    """只索引内置文字，不缓存用户问题、字段或任何工作区内容。"""
    entries = []
    for topic in TOPICS:
        page = PAGES[topic["page"]]
        words = (topic["title"], *topic["keywords"], *topic["api"])
        terms = tuple(dict.fromkeys(_normalize(word) for word in words))
        item = {key: value for key, value in topic.items() if key != "keywords"}
        if topic["id"] in _PYTHON:
            item["python"] = _PYTHON[topic["id"]]
        entries.append((item, terms, _normalize(page)))
    return entries


def _score(query, words, terms, page):
    if query in terms:
        return 100
    if query == page:
        return 80
    # 保持英文缩写边界，避免把 active、tasks 误识别为 IV、KS。
    hits = [term for term in terms if (term in words if term.isascii() and term.isidentifier() else term in query)]
    if hits:
        return max(2 if term in ("hscredit", "web", "python") else 10 + min(20, len(term)) for term in hits)
    if len(query) >= 2 and (query in page or any(query in term for term in terms)):
        return 5
    return 0


def guide_items(query="", page=""):
    """按主题相关性排序，同等相关时优先来源页。未匹配时保留空结果。"""
    if page and page not in PAGES:
        raise ValueError("请指定有效的业务页面")
    query = _normalize(query)
    words = set(re.findall(r"[a-z0-9_]+", query))
    matches = []
    for item, terms, label in _index():
        score = _score(query, words, terms, label) if query else 1
        if score:
            matches.append((score, item["page"] == page, item))
    matches.sort(key=lambda row: row[:2], reverse=True)
    return [item for _, _, item in matches]


def _reference(item):
    return {
        "名称": item["title"],
        "页面": PAGES[item["page"]],
        "是什么": item["what"],
        "为什么": item["why"],
        "怎么做": item["steps"],
        "演示": item["demo"],
        "Python接口": item["api"],
    }


@lru_cache(maxsize=1)
def prompt_index():
    """会话启动时交给本机 Harness 的静态索引。整份目录不会进入模型上下文。"""
    entries = []
    for item, terms, _ in _index():
        entry = {"terms": terms, "reference": _reference(item)}
        if item["id"] == "flow":
            entry["canvas"] = CANVAS_GUIDE
        if "python" in item:
            entry["python"] = item["python"]
        entries.append(entry)
    return entries


_NAMES = {name.casefold(): name for name in EXPORTS["hscredit"] if not name.startswith("_")}


def _api_reference(api):
    """只查本版公开符号及单层方法，不导入任意模块、不触发描述符或可选模型加载。"""
    root, _, method = api.removeprefix("hscredit.").partition(".")
    name = _NAMES.get(root.casefold())
    if not name:
        return None
    module = sys.modules.get(EXPORTS["hscredit"][name])
    target = vars(module).get(name) if module else None
    if method:
        if not inspect.isclass(target) or method.startswith("_"):
            return None
        target = inspect.getattr_static(target, method, None)
        if isinstance(target, (staticmethod, classmethod)):
            target = target.__func__
        name += "." + method
    if not (inspect.isfunction(target) or inspect.isclass(target)):
        return None
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return None
    # 避免展开冗长类型标注、对象表示和环境相关的默认值。
    params = []
    omitted = []
    for param in signature.parameters.values():
        default = param.default
        values = default if isinstance(default, tuple) else (default,)
        if default is not param.empty and not (len(values) <= 12 and all(v is None or type(v) in (str, bool, int, float) for v in values) and len(repr(default)) <= 120):
            omitted.append(param.name)
            default = Ellipsis
        params.append(param.replace(annotation=param.empty, default=default))
    plain = signature.replace(parameters=params, return_annotation=signature.empty)
    summary = (inspect.getdoc(target) or "").split("\n", 1)[0]
    summary = summary[:150]
    if omitted:
        summary += " 签名中的 Ellipsis 表示省略了以下参数的默认值：" + "、".join(omitted)
    return {"名称": "hscredit." + name, "说明": summary, "签名": name + str(plain)}


class AssistantGuide:
    """供原生 Web 和备用对话查询的本地指南。"""

    @staticmethod
    def definitions():
        """返回独立的只读工具定义。"""
        return [deepcopy(_TOOL)]

    @staticmethod
    def call(name, arguments):
        """只返回最相关的主题和指定接口，不读取工作区。"""
        if name != _TOOL["name"] or not _VALIDATOR.is_valid(arguments):
            raise ValueError("请用主题、业务页面或公开的 Python 接口名查询指南")
        api = arguments.get("api", "")
        query = arguments.get("query", "").strip()
        if not api and query.removeprefix("hscredit.").partition(".")[0].casefold() in _NAMES:
            api = query
        if api and (not query or api == query):
            query = api.removeprefix("hscredit.").partition(".")[0]
        items = guide_items(query, arguments.get("page", ""))
        result = {"版本": __version__, "主题": []}
        include_example = True
        for item in items[: 2 if query else 1]:
            entry = _reference(item)
            if "python" in item and include_example:
                entry["Python示例"] = item["python"]
                include_example = False
            result["主题"].append(entry)
        if api:
            detail = _api_reference(api)
            if detail:
                result["接口"] = detail
            else:
                result["提示"] = "未在本机已加载的公开接口中核实此签名，请核对名称及可选依赖，勿猜测参数。"
        elif not items:
            result["提示"] = "没有匹配的指南。请换用业务关键词或用 api 查询公开接口。"
        return result
