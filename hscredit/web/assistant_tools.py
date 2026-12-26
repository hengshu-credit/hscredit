"""将风控平台已绑定的数据快照、统计和后台任务作为受限的助手工具。"""

import json
import math
import re
from copy import deepcopy

from jsonschema import Draft202012Validator

from hscredit.core.binning import OptimalBinning
from hscredit.exceptions import HSCreditError

from .dictionary_labels import feature_map
from .form_catalog import JOB_FEATURE_LIMIT, METHOD_NAMES
from .models import model_catalog
from .storage import records
from .targets import label_map, preview_counts, training_label, validate_columns

_FIELD = {"type": "string", "minLength": 1, "maxLength": 128}
_LABEL = {
    "target": {**_FIELD, "description": "二分类标签字段，或与 dpd 配合使用的逾期天数字段"},
    "positive_label": {"type": ["string", "number", "boolean"], "maxLength": 64, "minimum": -1e15, "maximum": 1e15, "description": "二分类坏样本取值，默认 1"},
    "dpd": {"type": "integer", "minimum": 0, "maximum": 36500, "description": "指定后按 target > dpd 定义坏样本，不可同时传 positive_label"},
}
_BINS = {
    "bins": {"type": "integer", "minimum": 2, "maximum": 20, "default": 5},
    "method": {"type": "string", "enum": ["quantile", "uniform", "tree", "chi"], "default": "quantile"},
}
_MODELS = [
    "logistic",
    "scorecard",
    "roundscorecard",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "decisiontreeclassifier",
    "xgboost",
    "lightgbm",
    "catboost",
    "ngboost",
]
_MODEL_OPTIONS = {
    "models": {"type": "array", "items": {"type": "string", "enum": _MODELS}, "uniqueItems": True, "minItems": 1, "maxItems": 6, "description": "默认 logistic。多选进行模型对比，原生 WOE 评分卡选 scorecard"},
    "scorecard": {"type": "boolean", "description": "是否在模型基础上做概率评分转换，默认关闭"},
    "test_size": {"type": "number", "minimum": 0.1, "maximum": 0.5, "default": 0.25},
    "selector": {"type": "string", "enum": ["none", "iv", "null"], "description": "训练折内筛选方法，默认 none"},
    "selector_threshold": {"type": "number", "minimum": 0, "maximum": 1},
    "cv": {"type": "integer", "minimum": 2, "maximum": 10, "description": "交叉验证折数，默认关闭"},
}
_KINDS = {"model": "模型训练", "strategy": "策略挖掘", "explore": "数据探索", "third_party": "特征分析报告"}
_STATS = ["分箱", "分箱标签", "样本总数", "好样本数", "坏样本数", "样本占比", "坏样本率", "分档WOE值", "分档IV值", "LIFT值", "分档KS值"]


def _tool(name, description, properties, *required):
    schema = {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}
    return {"name": name, "description": description, "inputSchema": schema}


_TOOLS = [
    _tool(
        "hscredit_fields",
        "分页查询当前数据版本的字段名、类型、缺失数及唯一值数。可按名称或字典中文名搜索，不返回样本值。",
        {
            "query": {"type": "string", "maxLength": 128},
            "page": {"type": "integer", "minimum": 1, "maximum": 100000, "default": 1},
            "page_size": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
        },
    ),
    _tool("hscredit_target", "核对标签的有效样本、好坏样本数和坏样本率，缺失标签按平台口径剔除。", _LABEL, "target"),
    _tool(
        "hscredit_binning",
        "对一个特征计算分箱坏样本率、IV、WOE、KS 和 LIFT。类别值使用箱号代替。",
        {"feature": _FIELD, **_LABEL, **_BINS},
        "feature",
        "target",
    ),
    _tool(
        "hscredit_submit_job",
        "用户明确要求执行时提交后台任务。model 训练或对比，strategy 单/双变量挖掘，explore 全表概况和 1~3 个字段探索，third_party 特征分析报告。仅用决策时可用的特征。提交后用 job_id 查询进度，勿重复提交。",
        {
            "kind": {"type": "string", "enum": list(_KINDS)},
            "features": {"type": "array", "items": _FIELD, "minItems": 1, "maxItems": JOB_FEATURE_LIMIT, "uniqueItems": True},
            **_LABEL,
            **_BINS,
            **_MODEL_OPTIONS,
        },
        "kind",
        "features",
        "target",
    ),
    _tool(
        "hscredit_job",
        "查询当前数据版本的任务状态、报告和模型制品及可用的汇总指标。任务未完成时请告知用户稍后查询。",
        {"job_id": {"type": "string", "pattern": "^[0-9a-f]{32}$", "maxLength": 32}},
        "job_id",
    ),
]
_VALIDATORS = {item["name"]: Draft202012Validator(item["inputSchema"]) for item in _TOOLS}


def table_snapshot(workspace, dataset_id, revision):
    """只读页面选定版本的元数据，禁止自动回退到最新版本。"""
    if not isinstance(dataset_id, str) or type(revision) is not int or revision < 1:
        raise ValueError("请先选择数据集和版本")
    try:
        meta = workspace.dataset_version(dataset_id, revision, include_examples=False)
    except FileNotFoundError as exc:
        raise ValueError("当前数据版本不存在") from exc
    if meta.get("kind") == "graph":
        raise ValueError("请先选择表格数据集")
    return meta


def _outcome(metadata, field):
    """排除数据集登记的标签来源及标准放款数据中的贷后结果列。"""
    return field == metadata.get("default_target") or field in metadata.get("default_overdue", ()) or bool(re.fullmatch(r"(?:CURRENT_)?DPD|(?:MOB|FPD)\d*", field, re.I))


def validate_features(metadata, features, target):
    """平台任务与内嵌 Skill 共用字段存在性和标签泄漏检查。"""
    available = {column["name"] for column in metadata["columns"]}
    if target is not None:
        validate_columns(available, [target])
    if features:
        validate_columns(available, features)
    if any(field == target or _outcome(metadata, field) for field in features):
        raise ValueError("请从特征中移除目标标签和逾期结果字段")


def _fields(metadata, query="", page=1, page_size=20):
    aliases = feature_map(metadata)
    query = query.casefold()
    start = (int(page) - 1) * int(page_size)
    types = {"numeric": "数值", "category": "类别", "date": "日期"}
    matches, fields = 0, []
    for column in metadata["columns"]:
        name = column["name"]
        alias = aliases.get(name, "")
        if query not in name.casefold() and query not in alias.casefold():
            continue
        if start <= matches < start + page_size:
            item = {
                "字段": name if len(name) <= 128 else name[:127] + "…",
                "中文名": alias[:120],
                "类型": types[column["kind"]],
                "缺失数": column["missing"],
                "唯一值数": column["unique"],
                "用途": "仅作标签" if _outcome(metadata, name) else "",
            }
            fields.append(item)
        matches += 1
    return {"数据版本": metadata.get("revision", 1), "样本数": metadata["rows"], "字段数": len(metadata["columns"]), "匹配数": matches, "页码": page, "字段列表": fields}


def _label_config(args):
    target = args["target"]
    if "dpd" in args:
        if "positive_label" in args:
            raise ValueError("逾期阈值和二分类坏样本取值不能同时填写")
        return {"label_mode": "overdue", "overdue": [target], "dpds": [args["dpd"]], "overdue_operator": ">"}
    positive = args.get("positive_label", 1)
    if args.get("kind") == "explore":
        return {"targets": [target], "positive_labels": {target: positive}}
    return {"target": target, "positive_label": positive}


def _binning(data, labels, feature, method="quantile", bins=5):
    name, target = training_label(label_map(data, labels))
    valid = target.notna()
    binner = OptimalBinning(method=method, max_n_bins=int(bins), n_jobs=1, verbose=False)
    try:
        binner.fit(data.loc[valid, [feature]], target.loc[valid])
        table = binner.get_bin_table(feature)
    except (HSCreditError, TypeError, ValueError, ArithmeticError) as exc:
        # 部分底层错误包含原始字段取值。
        raise ValueError("分箱失败，请检查特征类型、有效样本或调整分箱方法") from exc
    if table.empty or len(table) > bins + 1:
        raise ValueError("分箱数量超出预期，请调整分箱参数或在平台中查看")
    if binner.feature_types_[feature] != "numerical":
        table["分箱标签"] = ["缺失" if value == -1 else f"类别箱 {value}" for value in table["分箱"]]
    return {"字段": feature, "标签": name, "方法": METHOD_NAMES[method], "指标IV值": float(table["指标IV值"].iloc[0]), "分箱统计": records(table[_STATS])}


def _job_options(args):
    kind = args["kind"]
    features = args["features"]
    config = {"kind": kind, "features": features, "workflow": True, **_label_config(args)}
    if kind == "explore":
        if len(features) > 3:
            raise ValueError("数据探索最多选择三个字段")
        config["bins"] = int(args.get("bins", 20))
        config["library_params"] = {"summary": {"method": args.get("method", "quantile"), "max_n_bins": int(args.get("bins", 5))}}
    else:
        config.update(method=args.get("method", "quantile"), max_n_bins=int(args.get("bins", 5)))
    if kind == "strategy":
        if len(features) > 2:
            raise ValueError("策略挖掘请选择一到两个字段")
        config["strategy_mode"] = "pair" if len(features) == 2 else "single"
    if kind == "model":
        config.update({key: args[key] for key in _MODEL_OPTIONS if key in args})
        if "selector_threshold" in args and args.get("selector", "none") == "none":
            raise ValueError("请先指定特征筛选方法再设置阈值")
        models = config.setdefault("models", ["logistic"])
        if any(not model_catalog().get(key, {}).get("available") for key in models):
            raise ValueError("所选模型依赖不可用，请在平台查看可用模型")
        config["model_mode"] = "compare" if len(models) > 1 else "experiment"
    elif _MODEL_OPTIONS.keys() & args.keys():
        raise ValueError("仅训练任务可以配置模型参数")
    return config


def _numbers(row, keys):
    return {k: v for k, v in row.items() if k in keys and isinstance(v, (int, float)) and math.isfinite(v)}


def _aggregate_metrics(result, config):
    """只选取固定表头下的数值，排除样本、配置、日志和模型预测明细。"""
    tables = result.get("tables", {})
    if config["kind"] == "model":
        metrics = []
        for key in config.get("models", [])[:6]:
            if key not in _MODELS:
                continue
            name = model_catalog()[key]["name"]
            rows = tables.get(f"{name} / 评估指标", [])
            for row in rows:
                if row.get("统计项") not in {"样本数", "坏样本率", "KS", "AUC", "PSI"}:
                    continue
                values = _numbers(row, {"训练集", "测试集"})
                if values:
                    metrics.append({"模型": name, "统计项": row["统计项"], "训练集": values.get("训练集"), "测试集": values.get("测试集")})
        summary = {"评估指标": metrics, "划分留出集": config.get("use_holdout", True)}
        if result.get("best_model") in _MODELS:
            summary["选定模型"] = model_catalog()[result["best_model"]]["name"]
        return summary
    if config["kind"] == "strategy":
        candidates = result.get("candidates", [])
        hits = []
        for index, candidate in enumerate(candidates[:20], 1):
            hit = next(iter(candidate.get("metrics", {}).values()), {})
            hits.append({"规则序号": index, **_numbers(hit, {"样本总数", "样本占比", "坏样本率", "LIFT值"})})
        return {"候选规则数": len(candidates), "命中统计": hits}
    fields = set(config.get("features", []))
    summary = []
    for row in tables.get("变量综合统计" if config["kind"] == "third_party" else "字段概况", []):
        if row.get("特征名") in fields:
            values = _numbers(row, {"样本数", "缺失率", "IV", "KS", "AUC"})
            summary.append({"特征名": row["特征名"][:128], **values})
            if len(summary) == 20:
                break
    return {"字段概况": summary} if summary else {}


def _job_summary(job):
    files = [item for item in job.get("artifacts", []) if re.fullmatch(r"[a-zA-Z0-9_-]{1,96}\.(?:xlsx|joblib)", item)]
    return {"job_id": job["id"], "任务类型": _KINDS[job["kind"]], "状态": job["status"], "进度": job.get("progress", 0), "制品": files[:24]}


class AssistantTools:
    """仅允许助手操作页面已选定的表格快照。

    **参数**

    :param workspace: 当前平台工作区。
    :param dataset_id: 页面绑定的数据集标识。
    :param revision: 固定的数据版本。
    :param submit_job: 将受限配置交给平台校验并入队的回调。

    **属性**

    :ivar revision: 本轮对话使用的快照版本。

    **参考样例**

    >>> tools = AssistantTools(workspace, dataset_id, revision, submit_job)  # doctest: +SKIP
    >>> tools.call("hscredit_fields", {"query": "评分"})  # doctest: +SKIP
    """

    def __init__(self, workspace, dataset_id, revision, submit_job):
        self.workspace = workspace
        self.dataset_id = dataset_id
        self.revision = revision
        self.submit_job = submit_job

    @staticmethod
    def definitions():
        """返回 MCP tools/list 格式的工具目录。"""
        return deepcopy(_TOOLS)

    def call(self, name, arguments):
        """按公开工具模式严格校验，禁止传入数据路径、外部绑定和任意代码。"""
        validator = _VALIDATORS.get(name) if isinstance(name, str) else None
        if validator is None:
            raise ValueError("未知的风控工具")
        error = next(validator.iter_errors(arguments), None)
        if error:
            field = str(error.path[0]) if error.path else "请求"
            raise ValueError(f"工具参数格式或范围不正确：{field}")
        if any(isinstance(v, float) and not math.isfinite(v) for v in arguments.values()):
            raise ValueError("工具参数需要有限数值")
        meta = table_snapshot(self.workspace, self.dataset_id, self.revision)
        if name == "hscredit_fields":
            return _fields(meta, **arguments)
        if name == "hscredit_job":
            return self._job(arguments["job_id"])
        target = arguments["target"]
        features = [arguments["feature"]] if name == "hscredit_binning" else arguments.get("features", [])
        validate_features(meta, features, target)
        selected = set(features)
        if any(column["kind"] == "date" and column["name"] in selected for column in meta["columns"]):
            raise ValueError("请选择数值或类别特征")
        if name == "hscredit_submit_job":
            payload = {"dataset_id": self.dataset_id, "dataset_revision": self.revision, **_job_options(arguments)}
            return _job_summary(self.submit_job(payload))
        labels = _label_config(arguments)
        if meta["rows"] * (len(features) + 1) > 5_000_000:
            raise ValueError("投影超过 500 万个单元格，请使用平台后台任务")
        data = self.workspace.read_snapshot_columns(meta, [target, *features])
        if name == "hscredit_target":
            result = next(preview_counts(data, labels))
        else:
            result = _binning(data, labels, features[0], arguments.get("method", "quantile"), arguments.get("bins", 5))
        names = feature_map(data)
        if names:
            result["字段含义"] = names
        return result

    def _job(self, job_id):
        try:
            job = self.workspace.get("jobs", job_id)
        except FileNotFoundError as exc:
            raise ValueError("当前数据版本下未找到该任务") from exc
        config = job["config"]
        if job["kind"] not in _KINDS or job.get("dataset_id") != self.dataset_id or job.get("dataset_revision") != self.revision or any(config.get(key) for key in ("test_dataset", "evaluation_datasets", "psi_dataset")):
            raise ValueError("当前数据版本下未找到该任务")
        summary = _job_summary(job)
        if job["status"] != "成功":
            return summary
        result_file = self.workspace.path("jobs", job_id) / "result.json"
        # 避免为了几个指标反序列化大体积图表、工作簿和样本结果。
        if result_file.is_file() and result_file.stat().st_size <= 16 * 1024**2:
            result = json.loads(result_file.read_text(encoding="utf-8"))
            summary.update(_aggregate_metrics(result, config))
        return summary
