"""将风控平台已绑定的数据快照、统计和后台任务作为受限的助手工具。"""

import json
import math
import re
from copy import deepcopy
from datetime import datetime

from jsonschema import Draft202012Validator

from hscredit.core.binning import OptimalBinning
from hscredit.exceptions import HSCreditError
from hscredit.utils.overdue import overdue_label

from .dictionary_labels import feature_map
from .form_catalog import METHOD_NAMES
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
    "svm",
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
    "selector": {"type": "string", "enum": ["none", "iv", "null", "iv_batch"], "description": "默认 none。iv 和 null 在训练折内筛选，iv_batch 按训练集分批预筛，仅用于无交叉验证的单模型。"},
    "sample_key": {**_FIELD, "description": "可选分组标识字段，同组样本不跨训练和测试分区，不能同时选作特征。"},
    "selector_threshold": {"type": "number", "minimum": 0, "maximum": 1},
    "cv": {"type": "integer", "minimum": 2, "maximum": 10, "description": "交叉验证折数，默认关闭"},
    "threshold": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1, "default": 0.5, "description": "预测正类的概率阈值"},
    "random_state": {"type": "integer", "minimum": 0, "maximum": 2147483647, "default": 42},
    "pdo": {"type": "number", "exclusiveMinimum": 0, "maximum": 10000, "description": "概率转评分时赔率翻倍分差，默认 20"},
    "base_score": {"type": "number", "minimum": -100000, "maximum": 100000, "description": "概率转评分时的基准分，默认 600"},
}
_REPORT_OPTIONS = {
    "date": {**_FIELD, "description": "特征分析报告的日期字段"},
    "amount": {**_FIELD, "description": "特征分析报告的金额字段"},
    "freq": {"type": "string", "enum": ["D", "W", "M", "Q"], "description": "报告日期分组周期，默认按月"},
    "corr": {"type": "boolean", "description": "生成特征分析报告的相关性分析"},
    "pictures": {"type": "array", "items": {"type": "string", "enum": ["bin", "ks", "hist"]}, "uniqueItems": True, "description": "报告图表，默认分箱图和 KS 图，传空数组关闭这些图表。"},
    "dropna": {"type": "boolean", "description": "按特征单独剔除缺失样本，默认保留。"},
    "margins": {"type": "boolean", "description": "是否添加分箱合计行，默认开启。"},
    "long_format": {"type": "boolean", "description": "是否按长表输出分箱结果，默认关闭。"},
}
_KINDS = {"model": "模型训练", "strategy": "策略挖掘", "explore": "数据探索", "third_party": "特征分析报告"}
JOB_NAMES = {**_KINDS, "flow": "流程画布", "interaction": "多变量交互", "ruleset": "规则集评估", "explain": "样本预测解释"}
_JOB_OPTIONS = {
    "kind": {"type": "string", "enum": list(_KINDS)},
    "features": {"type": "array", "items": _FIELD, "minItems": 1, "uniqueItems": True, "description": "显式列出全部选定字段。model 与 third_party 支持宽表，strategy 选 1~2 个，explore 选 1~3 个。"},
    **_LABEL,
    "target": {**_FIELD, "description": "目标或逾期天数字段。仅 explore 无标签探索时可省略，同时省略 positive_label 和 dpd。"},
    "dpds": {"type": "array", "minItems": 1, "maxItems": 20, "uniqueItems": True, "items": {"type": "integer", "minimum": 0, "maximum": 36500}, "description": "仅 third_party，可按指定顺序批量统计 target 严格大于各阈值的结果。不可同时传 dpd 或 positive_label。字段概况使用首个阈值。"},
    **_BINS,
    **_MODEL_OPTIONS,
    **_REPORT_OPTIONS,
}
_PAGE = {"type": "integer", "minimum": 1, "maximum": 100000, "default": 1}
_STATUS = ["排队中", "运行中", "停止中", "已停止", "成功", "失败"]
_STATS = ["分箱", "分箱标签", "样本总数", "好样本数", "坏样本数", "样本占比", "坏样本率", "分档WOE值", "分档IV值", "LIFT值", "分档KS值"]


def _tool(name, description, properties, *required):
    schema = {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}
    return {"name": name, "description": description, "inputSchema": schema}


_TOOLS = [
    _tool(
        "hscredit_fields",
        "分页查询字段名、类型、用途、缺失数及唯一值数。“仅作标签”不能用作特征。可按名称或字典中文名搜索，不返回样本值。",
        {
            "query": {"type": "string", "maxLength": 128},
            "page": _PAGE,
            "page_size": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
        },
    ),
    _tool(
        "hscredit_target",
        "剔除缺失标签后核对有效样本、好坏样本数和坏样本率。非 0/1 二分类先确认 positive_label，逾期天数用 dpd。",
        _LABEL,
        "target",
    ),
    _tool(
        "hscredit_binning",
        "对一个特征计算分箱坏样本率、IV、WOE、KS 和 LIFT。类别值使用箱号代替。",
        {"feature": _FIELD, **_LABEL, **_BINS},
        "feature",
        "target",
    ),
    _tool(
        "hscredit_plan_job",
        "配置普通任务并用当前版本真实预检，返回可复用的提交参数，不创建任务。model 训练或对比，strategy 单/双变量，explore 全表概况和 1~3 个字段探索（标签可选），third_party 特征分析报告。",
        _JOB_OPTIONS,
        "kind",
        "features",
    ),
    _tool(
        "hscredit_submit_job",
        "用户明确要求执行时按 hscredit_plan_job 相同参数提交普通任务。仅用决策时可用的特征。提交后用 job_id 查询进度，勿重复提交。",
        _JOB_OPTIONS,
        "kind",
        "features",
    ),
    _tool(
        "hscredit_jobs",
        "按创建时间倒序查询当前版本独立运行的普通任务，可按类型、状态筛选。用返回的 job_id 查询配置摘要、进度和结果。",
        {
            "kind": {"type": "string", "enum": list(_KINDS)},
            "status": {"type": "string", "enum": _STATUS},
            "page": _PAGE,
            "page_size": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
        },
    ),
    _tool(
        "hscredit_job",
        "查询当前版本的任务状态、失败排查建议、报告和模型制品及可用的汇总指标。每页 6 个模型、20 条规则或 20 个字段。未完成时告知进度，勿反复轮询。",
        {"job_id": {"type": "string", "pattern": "^[0-9a-f]{32}$", "maxLength": 32}, "page": _PAGE},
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
    excluded = [field for field in features if field == target or _outcome(metadata, field)]
    if excluded:
        names = json.dumps(excluded, ensure_ascii=False)
        raise ValueError(f"请从特征中移除目标和“仅作标签”的字段 {names}。可用 hscredit_fields 核对用途。")


def field_summary(metadata, column, alias):
    """只选取可交付的字段信息，不携带样例取值。"""
    name = column["name"]
    types = {"numeric": "数值", "category": "类别", "date": "日期"}
    return {
        "字段": name,
        "中文名": alias,
        "类型": types[column["kind"]],
        "缺失数": column["missing"],
        "唯一值数": column["unique"],
        "用途": "仅作标签" if _outcome(metadata, name) else "",
    }


def _fields(metadata, query="", page=1, page_size=20):
    aliases = feature_map(metadata)
    query = query.casefold()
    start = (int(page) - 1) * int(page_size)
    matches, fields = 0, []
    for column in metadata["columns"]:
        name = column["name"]
        alias = aliases.get(name, "")
        if query not in name.casefold() and query not in alias.casefold():
            continue
        if start <= matches < start + page_size:
            item = field_summary(metadata, column, alias[:120])
            if len(name) > 128:
                item["字段"] = name[:127] + "…"
            fields.append(item)
        matches += 1
    return {"数据版本": metadata.get("revision", 1), "样本数": metadata["rows"], "字段数": len(metadata["columns"]), "匹配数": matches, "页码": page, "字段列表": fields}


def read_skill_frame(workspace, meta, columns, args, *, action="读取指定版本的字段"):
    """统一投影和正类检查，避免不同工具在 1/2 等编码中各自猜测正类。"""
    try:
        data = workspace.read_snapshot_columns(meta, columns)
    except Exception:
        raise ValueError(f"{action}失败，请确认数据集仍然可用") from None
    target = args.get("target")
    if target and not {"dpd", "dpds", "positive_label"}.intersection(args) and not data[target].dropna().isin([0, 1]).all():
        raise ValueError("请确认二分类坏样本取值并传 positive_label，逾期天数请指定 dpd")
    return data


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


def _bin_table(data, labels, feature, method, bins):
    """分箱统计和工作区图表、工作簿共用未序列化的结果表。"""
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
    return name, table


def _binning(data, labels, feature, method="quantile", bins=5):
    name, table = _bin_table(data, labels, feature, method, bins)
    return {"字段": feature, "标签": name, "方法": METHOD_NAMES[method], "指标IV值": float(table["指标IV值"].iloc[0]), "分箱统计": records(table[_STATS])}


def _job_options(args, metadata):
    kind = args["kind"]
    features = args["features"]
    config = {"kind": kind, "features": features, "workflow": True}
    if "dpds" in args:
        if kind != "third_party" or "target" not in args or {"dpd", "positive_label"} & args.keys():
            raise ValueError("dpds 仅用于特征报告，需提供逾期天数字段 target，且不可同时指定 dpd 或 positive_label")
        config.update(label_mode="overdue", overdue=[args["target"]], dpds=args["dpds"], overdue_operator=">")
    elif "target" in args:
        config.update(_label_config(args))
    elif kind != "explore" or {"positive_label", "dpd"} & args.keys():
        raise ValueError("请指定目标字段 target，仅无标签数据探索可省略")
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
        if "sample_key" in args:
            validate_features(metadata, [args["sample_key"]], args["target"])
            if args["sample_key"] in features:
                raise ValueError("样本隔离字段不能同时作为训练特征")
        if "selector_threshold" in args and args.get("selector", "none") == "none":
            raise ValueError("请先指定特征筛选方法再设置阈值")
        if {"pdo", "base_score"} & args.keys() and not args.get("scorecard"):
            raise ValueError("设置 PDO 或基准分时请先启用概率转评分")
        models = config.setdefault("models", ["logistic"])
        if any(not model_catalog().get(key, {}).get("available") for key in models):
            raise ValueError("所选模型依赖不可用，请在平台查看可用模型")
        config["model_mode"] = "compare" if len(models) > 1 else "experiment"
    elif _MODEL_OPTIONS.keys() & args.keys():
        raise ValueError("仅训练任务可以配置模型参数")
    if kind == "third_party":
        config.update({key: args[key] for key in _REPORT_OPTIONS if key in args})
        if "freq" in args and "date" not in args:
            raise ValueError("请先选择报告日期字段再设置周期")
        dimensions = [args[key] for key in ("date", "amount") if key in args]
        validate_features(metadata, dimensions, args["target"])
        types = {column["name"]: column["kind"] for column in metadata["columns"]}
        if "amount" in args and types[args["amount"]] != "numeric":
            raise ValueError("报告金额字段应为数值类型")
        if "date" in args and types[args["date"]] != "date":
            raise ValueError("请选择日期类型的报告日期字段")
    elif _REPORT_OPTIONS.keys() & args.keys():
        raise ValueError("报告维度、图表和分箱表输出选项仅用于特征分析报告")
    return config


def _plan_summary(workspace, metadata, args, config):
    """在入队预检后复用训练时的留出划分，检查小样本和交叉验证是否可行。"""
    result = {
        "任务类型": _KINDS[config["kind"]],
        "数据版本": config["dataset_revision"],
        "预检": "通过，尚未提交",
        "特征数": len(args["features"]),
    }
    if "target" not in args:
        return {**result, "样本数": metadata["rows"], "提交参数": dict(args)}
    columns = [args["target"]]
    if args.get("sample_key"):
        columns.append(args["sample_key"])
    data = read_skill_frame(workspace, metadata, columns, args)
    counts = preview_counts(data, config)
    result["标签分布"] = list(counts) if "dpds" in args else next(counts)
    # 只回显助手工具接受的参数，避免回传带内部标识和整套平台默认值的 JobRequest。
    submit = dict(args)
    if not {"dpd", "dpds"} & args.keys():
        submit.setdefault("positive_label", 1)
    if config["kind"] != "explore":
        submit.update(method=config["method"], bins=config["max_n_bins"])
    if config["kind"] == "model":
        from .analysis import _bind_training_label, training_partition

        clean, _, name, _ = _bind_training_label(data, config)
        train, test = training_partition(clean, name, config)
        for label, rows in (("训练集", train), ("留出测试集", test)):
            counts = clean.loc[rows, name].value_counts()
            if len(counts) != 2:
                raise ValueError("训练和留出测试样本均须包含两类标签，请调整留出比例或补充样本")
            if label == "训练集" and config["cv"] and counts.min() < config["cv"]:
                raise ValueError("每类训练样本数必须不少于交叉验证折数，请减少折数或补充样本")
            result[label] = {"样本数": len(rows), "坏样本数": int(counts[1])}
        for key in ("models", "test_size", "threshold", "random_state", "selector", "scorecard"):
            submit[key] = config[key]
        if config["selector"] != "none":
            submit["selector_threshold"] = config["selector_threshold"]
        if config["scorecard"]:
            submit.update(base_score=config["base_score"], pdo=config["pdo"])
    if len(json.dumps([result, submit], ensure_ascii=False)) <= 19000:
        result["提交参数"] = submit
    else:
        result["提交说明"] = "参数较长，请按本次预检的原始参数提交，保留全部特征。"
    return result


def job_visible(job, dataset_id, revision):
    """任务目录和详情仅返回单一快照内的普通任务。"""
    config = job.get("config") or {}
    if job.get("kind") not in _KINDS or config.get("kind") != job["kind"]:
        return False
    if job.get("dataset_id") != dataset_id or job.get("dataset_revision") != revision:
        return False
    if config.get("dataset_id", dataset_id) != dataset_id or config.get("dataset_revision", revision) != revision:
        return False
    return not any(config.get(key) for key in ("test_dataset", "evaluation_datasets", "psi_dataset"))


def brief_job(job):
    """只返回定位和查询所需字段，不带任务配置、运行消息或文件名。"""
    item = {"job_id": job["id"], "任务类型": JOB_NAMES[job["kind"]], "状态": job["status"], "进度": job.get("progress", 0)}
    if job.get("created_at"):
        try:
            item["创建时间"] = datetime.fromisoformat(job["created_at"].replace("Z", "+00:00")).isoformat()
        except ValueError:
            pass
    return item


def _failure_hint(message):
    """仅披露与平台错误匹配的排查建议，原文可能包含样本取值或路径。"""
    hints = (
        (("SHAP基础依赖", "Numba needs NumPy"), "请检查任务环境的 SHAP、Numba 与 NumPy 版本兼容性，再生成模型解释报告。"),
        (("交叉验证折数", "n_splits"), "核对训练集最少类别的样本数，减少交叉验证折数或补充样本。"),
        (("两类标签", "两个非空类别", "坏样本取值", "only one class"), "检查标签定义、坏样本取值和留出划分，确保训练集和测试集都有好坏样本。"),
        (("缺少字段", "字段不存在", "不存在的字段"), "核对数据版本和所选字段名，检查是否有字段被改名或移除。"),
        (("IV 阈值", "未选中任何特征", "没有可用特征"), "核对训练样本的缺失率、IV 和筛选阈值，确认仍有入选特征。"),
        (("内存", "out of memory", "allocate"), "检查可用内存和并发任务数，考虑分批筛选特征。"),
        (("依赖", "No module named", "cannot import"), "检查所选模型和报告的运行依赖。"),
        (("进程异常退出", "服务重启"), "检查任务进程是否被中断，以及运行时的资源占用。"),
    )
    for keywords, hint in hints:
        if any(word.casefold() in message.casefold() for word in keywords):
            return hint
    return "仅凭汇总无法确认原因，请在任务管理中核对该任务的失败日志。"


def _numbers(row, keys):
    return {k: v for k, v in row.items() if k in keys and type(v) in (int, float) and math.isfinite(v)}


def _job_inputs(config, metadata):
    """给出排查所需的输入字段和少量数值选项，不回显自定义标签字典、原始类别值或模型参数。"""
    fields = {column["name"] for column in metadata["columns"]}
    features = config.get("features", [])
    info = {"特征数": len(features), "前20个特征": [field[:128] for field in features[:20] if field in fields]}
    if config.get("label_mode") == "overdue":
        info["逾期字段"] = [field[:128] for field in config.get("overdue", [])[:10] if field in fields]
        info["逾期阈值"] = [dpd for dpd in config.get("dpds", []) if type(dpd) in (int, float)]
        if config.get("overdue_operator") in {">", ">=", "<", "<="}:
            info["逾期比较符"] = config["overdue_operator"]
    elif isinstance(config.get("target"), str) and config["target"] in fields:
        info["标签字段"] = config["target"][:128]
        if type(config.get("positive_label")) in (bool, int, float):
            info["坏样本取值"] = config["positive_label"]
    elif config.get("targets"):
        info["标签字段"] = [field[:128] for field in config["targets"][:10] if field in fields]
    return info


def _aggregate_metrics(result, config, page):
    """只选取固定表头下的数值，排除样本、配置、日志和模型预测明细。"""
    tables = result.get("tables", {})
    start = (page - 1) * 20
    if config["kind"] == "model":
        metrics = []
        catalog = model_catalog()
        models = [key for key in config.get("models", []) if key in catalog]
        for key in models[(page - 1) * 6 : page * 6]:
            name = catalog[key]["name"]
            rows = tables.get(f"{name} / 评估指标", [])
            for row in rows:
                if row.get("统计项") not in {"样本数", "坏样本率", "KS", "AUC", "PSI"}:
                    continue
                values = _numbers(row, {"训练集", "测试集"})
                if values:
                    metrics.append({"模型": name, "统计项": row["统计项"], "训练集": values.get("训练集"), "测试集": values.get("测试集")})
        summary = {"评估指标": metrics, "划分留出集": config.get("use_holdout", True), "页码": page, "可查模型数": len(models)}
        if result.get("best_model") in models:
            summary["选定模型"] = catalog[result["best_model"]]["name"]
        validation = _numbers(result.get("validation_scores", {}), models)
        if validation:
            summary["选模依据"] = "训练集交叉验证 AUC" if config.get("cv") else "训练内单次验证 AUC"
            summary["验证AUC"] = {catalog[key]["name"]: value for key, value in validation.items()}
        if not summary["划分留出集"]:
            summary["评估口径"] = "测试列复用了训练样本，不能视为独立验证。"
        else:
            summary["训练减测试"] = [{"模型": row["模型"], "统计项": row["统计项"], "差值": row["训练集"] - row["测试集"]} for row in metrics if row["统计项"] in {"KS", "AUC"} and row["训练集"] is not None and row["测试集"] is not None]
        return summary
    if config["kind"] == "strategy":
        candidates = result.get("candidates", [])
        hits = []
        for index, candidate in enumerate(candidates[start : start + 20], start + 1):
            hit = next(iter(candidate.get("metrics", {}).values()), {})
            hits.append({"规则序号": index, **_numbers(hit, {"样本总数", "样本占比", "坏样本率", "LIFT值"})})
        return {"候选规则数": len(candidates), "页码": page, "命中统计": hits}
    fields = set(config.get("features", []))
    summary = []
    for row in tables.get("变量综合统计" if config["kind"] == "third_party" else "字段概况", []):
        if row.get("特征名") in fields:
            values = _numbers(row, {"样本数", "缺失率", "IV", "KS", "AUC"})
            summary.append({"特征名": row["特征名"][:128], **values})
    return {"字段概况": summary[start : start + 20], "可查字段数": len(summary), "页码": page} if summary else {}


def _job_summary(job):
    files = [item for item in job.get("artifacts", []) if re.fullmatch(r"[a-zA-Z0-9_-]{1,96}\.(?:xlsx|joblib)", item)]
    return {**brief_job(job), "制品": files[:24]}


class AssistantTools:
    """仅允许助手操作页面已选定的表格快照。

    **参数**

    :param workspace: 当前平台工作区。
    :param dataset_id: 页面绑定的数据集标识。
    :param revision: 固定的数据版本。
    :param submit_job: 将受限配置交给平台校验并入队的回调。
    :param plan_job: 仅运行平台入队预检并返回任务元数据的回调。

    **属性**

    :ivar revision: 本轮对话使用的快照版本。

    **参考样例**

    >>> tools = AssistantTools(workspace, dataset_id, revision, submit_job)  # doctest: +SKIP
    >>> tools.call("hscredit_fields", {"query": "评分"})  # doctest: +SKIP
    """

    def __init__(self, workspace, dataset_id, revision, submit_job, plan_job=None):
        self.workspace = workspace
        self.dataset_id = dataset_id
        self.revision = revision
        self.submit_job = submit_job
        self.plan_job = plan_job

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
        if name == "hscredit_jobs":
            return self._jobs(**arguments)
        if name == "hscredit_job":
            return self._job(meta, **arguments)
        target = arguments.get("target")
        features = [arguments["feature"]] if name == "hscredit_binning" else arguments.get("features", [])
        validate_features(meta, features, target)
        selected = set(features)
        if arguments.get("kind") != "explore" and any(column["kind"] == "date" and column["name"] in selected for column in meta["columns"]):
            raise ValueError("请选择数值或类别特征")
        if name in {"hscredit_plan_job", "hscredit_submit_job"}:
            payload = {"dataset_id": self.dataset_id, "dataset_revision": self.revision, **_job_options(arguments, meta)}
            if name == "hscredit_plan_job":
                if self.plan_job is None:
                    raise ValueError("当前环境未连接平台任务预检")
                config = self.plan_job(payload)["config"]
                return _plan_summary(self.workspace, meta, arguments, config)
            if target and not {"positive_label", "dpd", "dpds"}.intersection(arguments):
                read_skill_frame(self.workspace, meta, [target], arguments)
            return _job_summary(self.submit_job(payload))
        labels = _label_config(arguments)
        if meta["rows"] * (len(features) + 1) > 5_000_000:
            raise ValueError("投影超过 500 万个单元格，请使用平台后台任务")
        data = read_skill_frame(self.workspace, meta, [target, *features], arguments)
        if name == "hscredit_target":
            try:
                result = next(preview_counts(data, labels))
            except ValueError as exc:
                if "dpd" in arguments:
                    raise
                raise ValueError(f"{exc}。请确认二分类坏样本取值后传 positive_label，不要猜测。逾期天数请用 dpd。") from None
        else:
            result = _binning(data, labels, features[0], arguments.get("method", "quantile"), arguments.get("bins", 5))
        names = feature_map(data)
        if names:
            result["字段含义"] = names
        return result

    def _jobs(self, kind=None, status=None, page=1, page_size=10):
        start = (page - 1) * page_size
        count, rows = 0, []
        for job in self.workspace.list("jobs"):
            if not job_visible(job, self.dataset_id, self.revision):
                continue
            if (kind and job["kind"] != kind) or (status and job["status"] != status):
                continue
            if start <= count < start + page_size:
                rows.append(brief_job(job))
            count += 1
        return {"数据版本": self.revision, "匹配数": count, "页码": page, "还有更多": start + page_size < count, "任务列表": rows}

    def _job(self, metadata, job_id, page=1):
        try:
            job = self.workspace.get("jobs", job_id)
        except FileNotFoundError as exc:
            raise ValueError("当前数据版本下未找到该任务") from exc
        if not job_visible(job, self.dataset_id, self.revision):
            raise ValueError("当前数据版本下未找到该任务")
        config = job["config"]
        summary = _job_summary(job)
        summary.update(数据版本=self.revision, **_job_inputs(config, metadata))
        if job["kind"] == "model":
            catalog = model_catalog()
            summary["模型列表"] = [key for key in config.get("models", []) if key in catalog]
            params = _numbers(config, {"cv", "threshold", "random_state"})
            if config.get("use_holdout", True):
                params.update(_numbers(config, {"test_size"}))
            if config.get("selector") in {"iv", "iv_batch", "null"}:
                params.update(selector=config["selector"], **_numbers(config, {"selector_threshold"}))
            if config.get("sample_key") in {column["name"] for column in metadata["columns"]}:
                params["sample_key"] = config["sample_key"][:128]
            summary["训练参数"] = params
        if job["kind"] == "third_party":
            fields = {column["name"] for column in metadata["columns"]}
            summary["报告参数"] = {key: config[key] for key, option in _REPORT_OPTIONS.items() if key in config and Draft202012Validator(option).is_valid(config[key]) and (key not in {"date", "amount"} or config[key] in fields)}
            if summary.get("逾期字段") and summary.get("逾期阈值") and "逾期比较符" in summary:
                summary["字段概况标签"] = overdue_label(summary["逾期字段"][0], summary["逾期阈值"][0], summary["逾期比较符"])
        if job["status"] == "失败":
            summary["排查建议"] = _failure_hint(job.get("message", ""))
        if job["status"] != "成功":
            return summary
        result_file = self.workspace.path("jobs", job_id) / "result.json"
        # 避免为了几个指标反序列化大体积图表、工作簿和样本结果。
        if result_file.is_file() and result_file.stat().st_size <= 16 * 1024**2:
            result = json.loads(result_file.read_text(encoding="utf-8"))
            summary.update(_aggregate_metrics(result, config, int(page)))
        else:
            summary["结果提示"] = "结果文件缺失或超过 16 MiB，请在任务管理中查看报告。"
        return summary
