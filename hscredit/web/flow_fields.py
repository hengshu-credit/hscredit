"""流程标签、建模字段和报告维度，按分区独立解析并保持原行索引。"""

from functools import cached_property

import pandas as pd
from hscredit.utils.overdue import overdue_label
from hscredit.utils.data_contracts import validate_target
from hscredit.core.models._contracts import validate_labels
from .dictionary_labels import attach_dictionary, combined_dictionary
from .targets import LabelLogicParams, label_map, source_columns

META = "hscredit_flow_fields"


def label_names(config):
    """按配置生成标签名，将所选主标签排在首位。

    **参数**

    :param config: 本次调用的标签、搜索或任务配置。

    **输出结果**

    有序且唯一的标签名列表。

    **演示样例**

    .. code-block:: python

        label_names({"target":"坏样本"})
    """
    target = config.get("target")
    if config.get("label_mode") == "dict" and (not isinstance(target, dict) or not target):
        raise ValueError("请填写非空的标签字典")
    if config.get("task_type") == "regression":
        if not isinstance(target, str) or not target.strip():
            raise ValueError("回归标签需要选择一个连续目标字段")
        if config.get("label_mode") == "overdue" or config.get("overdue") or config.get("dpds") or config.get("evaluation_targets") or config.get("primary_index") or config.get("del_grey") or config.get("handle_missing_target") in {"positive", "negative"}:
            raise ValueError("回归标签仅支持单个连续目标及缺失行处理")
        return [target]
    if config.get("label_mode") == "python":
        from .flow_target_code import parse_target_program

        names = list(parse_target_program(config["target_code"]).names)
    elif config.get("label_mode") == "overdue":
        if target or not config.get("overdue") or not config.get("dpds"):
            raise ValueError("逾期模式需要单独配置 overdue 和 dpds")
        names = list(dict.fromkeys(overdue_label(c, d, config["overdue_operator"]) for c in config["overdue"] for d in config["dpds"]))
    elif isinstance(target, dict):
        names = config.get("target_order") or list(target)
    else:
        names = [n for n in [target, *config.get("evaluation_targets", [])] if n]
    index = config.get("primary_index", 0)
    if not names or not 0 <= index < len(names) or len(set(names)) != len(names):
        raise ValueError("请选择有效的标签口径及主标签")
    return [names[index], *names[:index], *names[index + 1 :]]


def report_columns(meta):
    """汇总时间、分组、金额和附加报告字段，按首次出现顺序去重。

    **参数**

    :param meta: 数据表 attrs 中保存的标签、来源字段和报告角色。

    **输出结果**

    报告使用的字段名列表。

    **演示样例**

    .. code-block:: python

        report_columns({"roles":{"amount":"金额"}})
    """
    return list(dict.fromkeys([*meta.get("roles", {}).values(), *meta.get("groups", []), *meta.get("report_fields", [])]))


def retained_columns(meta):
    """确定字段筛选后仍须随样本保留的标签和报告列。

    **参数**

    :param meta: 数据表 attrs 中保存的标签、来源字段和报告角色。

    **输出结果**

    保留列的有序列表。

    **演示样例**

    .. code-block:: python

        retained_columns({"labels":["坏样本"]})
    """
    return list(dict.fromkeys([*meta.get("labels", []), *report_columns(meta)]))


def context_columns(meta):
    """合并保留列及标签来源，供跨步骤传递上下文。

    **参数**

    :param meta: 数据表 attrs 中保存的标签、来源字段和报告角色。

    **输出结果**

    唯一字段名列表。

    **演示样例**

    .. code-block:: python

        context_columns({"labels":["逾期"],"sources":["MOB6"]})
    """
    return list(dict.fromkeys([*retained_columns(meta), *meta.get("sources", [])]))


def protected_fields(meta):
    """求取禁止进入训练的标签、来源和报告专用列。

    **参数**

    :param meta: 数据表 attrs 中保存的标签、来源字段和报告角色。

    **输出结果**

    受保护字段名集合。

    **演示样例**

    .. code-block:: python

        protected_fields({"labels":["坏样本"],"roles":{"date":"日期"}})
    """
    report_only = set(report_columns(meta)) - set(meta.get("train_roles", []))
    return report_only.union(meta.get("report_fields", []), meta.get("labels", []), meta.get("sources", []))


def candidate_fields(frame):
    """从表中排除受保护字段并保留原始列序。

    **参数**

    :param frame: 当前上游输入的数据表。

    **输出结果**

    可作为模型输入的字段名列表。

    **演示样例**

    .. code-block:: python

        features = candidate_fields(labeled_data)
    """
    reserved = protected_fields(frame.attrs.get(META, {}))
    return [name for name in frame if name not in reserved]


def combined_context(left, right, columns, left_names=None, right_names=None):
    """在拼接后合并两侧仍可用的字段角色，并跟随后缀改名。

    **参数**

    :param left: 左侧输入。
    :param right: 右侧输入。
    :param columns: 输入数据或推导模式中的可用列。
    :param left_names: 左表输入列到结果列的重命名字典。
    :param right_names: 右表输入列到结果列的重命名字典。

    **输出结果**

    可写入结果表 attrs 的合并元信息。

    **演示样例**

    .. code-block:: python

        meta = combined_context(left_meta, right_meta, joined.columns)
    """
    if not left and not right:
        return {}
    labels, sources, roles, extra = [], [], {}, []
    groups, train_roles, excluded = [], [], set()
    task = None
    for meta, renamed in [(left, left_names or {}), (right, right_names or {})]:

        def output(name):
            """查找合并后字段的最终名称。

            **参数**

            :param name: 当前一侧的原始列名。

            **输出结果**

            重命名后的列名；无冲突时返回原名。

            **演示样例**

            .. code-block:: python

                column = output("年龄")
            """
            return renamed.get(name, name)

        new_labels = [output(c) for c in meta.get("labels", []) if output(c) in columns]
        if new_labels:
            side_task = meta.get("task_type", "classification")
            task = task or side_task
            if side_task == task and (task != "regression" or not labels):
                labels.extend(new_labels)
            sources.extend(new_labels)
        sources.extend(output(c) for c in meta.get("sources", []) if output(c) in columns)
        extra.extend(output(c) for c in meta.get("report_fields", []) if output(c) in columns)
        groups.extend(output(c) for c in meta.get("groups", [meta.get("roles", {}).get("group")]) if c and output(c) in columns)
        train_roles.extend(output(c) for c in meta.get("train_roles", []) if output(c) in columns)
        excluded.update(output(c) for c in protected_fields(meta))
        for key, col in meta.get("roles", {}).items():
            name = output(col)
            if name in columns and roles.setdefault(key, name) != name:
                extra.append(name)
    return dict(labels=list(dict.fromkeys(labels)), sources=list(dict.fromkeys(sources)), roles=roles, report_fields=list(dict.fromkeys(extra)), groups=list(dict.fromkeys(groups)), train_roles=list(dict.fromkeys(c for c in train_roles if c not in excluded)), **({"task_type": task} if task else {}))


def preserve_context(out, frame):
    """把变换结果中缺少的标签及报告列按原索引补回。

    **参数**

    :param out: 已转换的结果表或筛选结果。
    :param frame: 当前上游输入的数据表。

    **输出结果**

    带有完整上下文的输出 DataFrame。

    **演示样例**

    .. code-block:: python

        filtered = preserve_context(selected, train)
    """
    meta = frame.attrs.get(META)
    if meta is not None:
        for name in context_columns(meta):
            if name in frame and name not in out:
                out[name] = frame[name]
        out.attrs[META] = meta
    return attach_dictionary(out, combined_dictionary(frame))


def prediction_details(frame, values):
    """将逐行预测与辅助标签、时间、分组和金额一起输出。

    **参数**

    :param frame: 当前上游输入的数据表。
    :param values: 按样本行顺序排列的输出值映射。

    **输出结果**

    按输入行顺序排列的预测明细 DataFrame。

    **演示样例**

    .. code-block:: python

        detail = prediction_details(test, {"预测值": prediction})
    """
    meta = frame.attrs.get(META, {})
    result = dict(values)
    for name in meta.get("labels", [])[1:]:
        result[f"真实标签（{name}）"] = frame[name].to_numpy()
    for name in report_columns(meta):
        column = name
        while column in result:
            column = "报告字段 · " + column
        result[column] = frame[name].to_numpy()
    from pandas import DataFrame

    return DataFrame(result)


def regression_values(series, *, allow_empty=False):
    """调用连续目标契约检查有效值，保留缺失行和索引。

    **参数**

    :param series: 带有原始索引的目标序列。
    :param allow_empty: 是否允许当前分区的有效目标数为零。

    **输出结果**

    浮点 Series，非法非缺失目标抛出 ValueError。

    **演示样例**

    .. code-block:: python

        target = regression_values(data["金额"])
    """
    numeric = pd.to_numeric(series, errors="coerce")
    try:
        validate_target(numeric[series.notna()], target_type="continuous", allow_empty=allow_empty)
    except ValueError as exc:
        raise ValueError("回归目标须为有限数值") from exc
    return numeric.astype(float)


def labeled_frame(frame, config):
    """对单份数据执行标签定义并记录来源字段，按配置处理主标签缺失行。

    **参数**

    :param frame: 当前上游输入的数据表。
    :param config: 本次调用的标签、搜索或任务配置。

    **输出结果**

    带有标签列和字段角色的独立 DataFrame。

    **演示样例**

    .. code-block:: python

        frame = labeled_frame(data, {"target":"坏样本"})
    """
    if config.get("overdue"):
        if config.get("target"):
            raise ValueError("现有标签与逾期口径只能选择一种")
        config = {"label_mode": "overdue", "overdue_operator": ">", **config}
    names = label_names(config)
    sources = source_columns(config, frame.columns)
    # 画布上的一个分区可只包含一类，是否可训练在组成建模样本时检查。
    task = config.get("task_type", "classification")
    if task == "regression":
        name = names[0]
        if name not in frame:
            raise ValueError("回归目标字段不存在：" + name)
        raw = frame[name]
        if pd.api.types.is_datetime64_any_dtype(raw) or pd.api.types.is_timedelta64_dtype(raw) or pd.api.types.is_bool_dtype(raw):
            raise ValueError("回归目标须为有限数值")
        numeric = regression_values(raw, allow_empty=True)
        if config.get("handle_missing_target") == "raise" and raw.isna().any():
            raise ValueError("回归目标含缺失值")
        labels = {name: numeric}
    elif config.get("label_mode") == "python":
        from .flow_target_code import evaluate_target_program

        labels = evaluate_target_program(frame, config)
    else:
        labels = label_map(frame, config, evaluation=True)
    out = frame.copy()
    for name in names:
        if name in frame and isinstance(config.get("target"), dict):
            definition = config["target"][name]
            if not isinstance(definition, dict) or definition.get("field") != name or definition.get("operator"):
                raise ValueError(f"标签名「{name}」与已有字段冲突，请修改标签名称")
        elif name in frame and config.get("label_mode") == "overdue":
            raise ValueError(f"标签名「{name}」与已有字段冲突")
        out[name] = labels[name].to_numpy()
    meta = dict(frame.attrs.get(META, {}))
    meta.update(task_type=task, labels=names, sources=list(dict.fromkeys([*meta.get("labels", []), *meta.get("sources", []), *sources])))
    out.attrs[META] = meta
    return out.loc[out[names[0]].notna()].copy() if config.get("drop_missing", True) else out


def model_samples(train, test):
    """从标注一致的两个分区构造建模样本，隔离训练目标缺失行。

    **参数**

    :param train: 用于拟合的训练分区或已经绑定的样本对。
    :param test: 独立评估分区，接入样本对时省略。

    **输出结果**

    含训练、评估、共有特征与主标签的 Samples。

    **演示样例**

    .. code-block:: python

        samples = model_samples(train, test)
    """
    from .flow_operators import Samples

    meta = train.attrs.get(META, {})
    other = test.attrs.get(META, {})
    if not meta.get("labels") or meta["labels"] != other.get("labels") or meta.get("task_type", "classification") != other.get("task_type", "classification"):
        raise ValueError("训练集和评估集需要配置相同的标签口径及主标签")
    if meta != other:
        common = set(train) & set(test)
        missing = (set(retained_columns(meta)) | set(retained_columns(other))) - common
        if missing:
            raise ValueError("训练集和评估集缺少共同报告字段：" + "、".join(sorted(missing)))
        meta = combined_context(meta, other, common)
        train, test = train.copy(deep=False), test.copy(deep=False)
        train.attrs[META] = test.attrs[META] = meta
    target = meta["labels"][0]
    features = [c for c in candidate_fields(train) if c in test]
    valid = train.loc[train[target].notna()].copy()
    if meta.get("task_type") == "regression":
        if valid.empty:
            raise ValueError("训练分区没有有效的回归目标")
    else:
        try:
            valid[target] = validate_labels(valid[target]).astype(int)
        except ValueError as exc:
            raise ValueError("训练分区主标签需要同时包含好坏样本（0 和 1）") from exc
    return Samples(valid, test, features, target, report_train=train if len(valid) != len(train) else None)


def define_labels(frame, test=None, **config):
    """在旧流程中为数据表或独立的训练与评估分区应用同一标签。

    **参数**

    :param frame: 当前上游输入的数据表。
    :param test: 独立评估分区，接入样本对时省略。
    :param config: 标签计算配置，例如 overdue、dpds 和 positive_label。

    **输出结果**

    单表输入返回带标签的 DataFrame，传入 test 时返回 Samples。

    **演示样例**

    .. code-block:: python

        labeled_data = flow.define_labels(data, overdue=['MOB6'], dpds=[30])
    """
    if isinstance(config.get("overdue"), str):
        config["overdue"] = [config["overdue"]]
    if isinstance(config.get("dpds"), (float, int)):
        config["dpds"] = [config["dpds"]]
    train = labeled_frame(frame, config)
    return train if test is None else model_samples(train, labeled_frame(test, config))


def label_definition(frame=None, **config):
    """在每份输入表上生成分类或回归主标签，也可以单独输出可复用的标签规则。

    **参数**

    :param frame: 当前上游输入的数据表。
    :param config: LabelLogicParams 的字段，例如 target、target_code 或 overdue 与 dpds。

    **输出结果**

    省略 frame 时返回可复用规则字典，传入表时返回带标签及来源信息的 DataFrame。

    **演示样例**

    .. code-block:: python

        label_rules = flow.label_definition(overdue=['MOB6'], dpds=[30])
        labeled_data = flow.label_definition(data, **label_rules)
    """
    config = LabelLogicParams(**config).recipe()
    label_names(config)
    return config if frame is None else apply_definition(frame, config)


def apply_definition(frame, labels):
    """给当前分区绑定规则，同一口径已应用时直接沿用。

    **参数**

    :param frame: 当前上游输入的数据表。
    :param labels: 可复用的标签规则，包含任务类型、目标与缺失值策略。

    **输出结果**

    含实际标签及 definition 元数据的表。

    **演示样例**

    .. code-block:: python

        labeled = apply_definition(data, labels)
    """
    if frame.attrs.get(META, {}).get("definition") == labels:
        return frame
    out = labeled_frame(frame, labels)
    out.attrs[META]["definition"] = labels
    return out


def bind_pair(pair, labels, task):
    """在进入模型前为双分区应用规则，核对任务类型。

    **参数**

    :param pair: 上游提供的双分区集合或建模样本。
    :param labels: 可复用的标签规则，包含任务类型、目标与缺失值策略。
    :param task: 目标任务类型，classification 或 regression。

    **输出结果**

    已绑定的样本对或原有可用产物。

    **演示样例**

    .. code-block:: python

        samples = bind_pair(partitions, labels, "classification")
    """
    from .flow_operators import Samples

    if labels is not None and labels.get("task_type", "classification") != task:
        raise ValueError("标签定义与模型任务类型不符")
    if isinstance(pair, Partitions):
        if labels is None:
            raise ValueError("未定义标签的建模样本需要连接标签定义")
        return model_samples(*(apply_definition(frame, labels) for frame in pair.values()))
    if isinstance(pair, Samples) and labels is not None:
        if pair.train.attrs.get(META, {}).get("definition") == labels:
            return pair
        if pair.steps or pair.fitted_steps or pair.search_origin is not None:
            raise ValueError("请在拟合筛选或编码步骤前绑定标签定义")
        return model_samples(apply_definition(pair.train, labels), apply_definition(pair.test, labels))
    return pair


def selected_context(meta, fields, mode):
    """明确保留的原始来源列可作为输入，内部计算出的目标保持独立。

    **参数**

    :param meta: 已绑定标签和字段角色。
    :param fields: 用户指定的字段。
    :param mode: 仅保留或排除字段。

    **输出结果**

    后续训练使用的字段角色。

    **演示样例**

    .. code-block:: python

        selected_context({"sources": ["逾期"]}, ["逾期"], "keep")
    """
    if mode != "keep":
        return meta
    return {**meta, "sources": [name for name in meta.get("sources", []) if name not in fields or name in meta.get("labels", [])]}


def filter_columns(columns, fields, mode, protected):
    """按 keep 或 exclude 选择列并排除受保护的训练字段。

    **参数**

    :param columns: 输入数据或推导模式中的可用列。
    :param fields: 节点配置中选定的字段名。
    :param mode: keep 仅保留所选字段，exclude 剔除所选字段。
    :param protected: 不能作为候选特征的字段集合。

    **输出结果**

    按输入或指定顺序排列的候选列名。

    **演示样例**

    .. code-block:: python

        filter_columns(["年龄","标签"], ["年龄"], "keep", {"标签"})
    """
    if mode not in {"exclude", "keep"} or len(fields) != len(set(fields)):
        raise ValueError("请选择有效的字段集筛选方式和不重复的字段")
    missing = set(fields) - set(columns)
    if missing:
        raise ValueError("字段集包含不存在的字段：" + "、".join(sorted(missing)))
    if mode == "keep" and not fields:
        raise ValueError("仅保留字段集时请至少选择一个字段")
    if mode == "keep":
        return [c for c in fields if c not in protected]
    excluded = set(fields) | protected
    return [c for c in columns if c not in excluded]


def field_context(previous, columns, *, date, group, amount, report_fields, train_roles):
    """合并旧有字段角色和本次配置，校验报告字段及允许入模的维度。

    **参数**

    :param previous: 上游步骤已登记的字段角色。
    :param columns: 输入数据或推导模式中的可用列。
    :param date: 用于时间报告的字段。
    :param group: 用于报告的一个或多个分组字段。
    :param amount: 用于金额统计的字段。
    :param report_fields: 随样本保留的报告专用列。
    :param train_roles: 允许同时进入训练的报告角色字段。

    **输出结果**

    新的字段上下文字典。

    **演示样例**

    .. code-block:: python

        meta = field_context({}, data.columns, date="", group=[], amount="", report_fields=[], train_roles=[])
    """
    roles = dict(previous.get("roles", {}))
    group_fields = [group] if isinstance(group, str) and group else list(group)
    prior_groups = previous.get("groups", [roles["group"]] if "group" in roles else [])
    groups = list(dict.fromkeys(group_fields or prior_groups))
    roles.update({k: v for k, v in dict(date=date, amount=amount, group=next(iter(groups), None)).items() if v})
    specified = {v for v in [date, amount, *group_fields] if v}
    report_only = list(dict.fromkeys([*previous.get("report_fields", []), *report_fields]))
    inherited = (set(roles.values()) | set(groups)) - specified - set(report_only)
    training = [c for c in previous.get("train_roles", []) if c in inherited]
    meta = {**previous, "roles": roles, "groups": groups, "report_fields": report_only, "train_roles": list(dict.fromkeys([*training, *train_roles]))}
    if set(report_columns(meta)) - set(columns):
        raise ValueError("请选择上游存在的报告字段")
    if set(train_roles) - specified or set(train_roles) & protected_fields(meta):
        raise ValueError("参与训练的报告字段必须来自时间、分组或金额字段，并排除标签、标签来源和专用保留字段")
    return meta


def field_set(data, *, mode="exclude", fields=(), date="", group="", amount="", report_fields=(), train_roles=(), labels=None):
    """规定哪些列用于训练，以及哪些列随样本保留用于报告。

    **参数**

    :param data: 当前输入数据表或建模样本对象，具体类型由节点端口决定。
    :param mode: keep 仅保留所选字段，exclude 剔除所选字段。
    :param fields: 节点配置中选定的字段名。
    :param date: 用于时间报告的字段。
    :param group: 用于报告的一个或多个分组字段。
    :param amount: 用于金额统计的字段。
    :param report_fields: 随样本保留的报告专用列。
    :param train_roles: 允许同时进入训练的报告角色字段。
    :param labels: 可复用的标签规则，包含任务类型、目标与缺失值策略。

    **输出结果**

    与输入对应的 DataFrame、Partitions 或 Samples，其中保留指定特征和报告所需字段。

    **演示样例**

    .. code-block:: python

        model_data = flow.field_set(labeled_data, mode='keep', fields=['age_year', 'loan_amt'], date='授信时间')
    """
    from dataclasses import replace
    from .flow_operators import Samples

    if labels is not None:
        data = bind_pair(data, labels, labels.get("task_type", "classification")) if isinstance(data, (Samples, Partitions)) else apply_definition(data, labels)
    if isinstance(data, Partitions):
        return Partitions((name, field_set(frame, mode=mode, fields=fields, date=date, group=group, amount=amount, report_fields=report_fields, train_roles=train_roles)) for name, frame in data.items())

    def project(frame, candidates):
        """把同一组字段选择和报告维度应用到一个分区。

        **参数**

        :param frame: 待投影的数据表。
        :param candidates: 上游允许进入训练的列名。

        **输出结果**

        输出表与实际可训练的列名列表。

        **演示样例**

        .. code-block:: python

            new_train, features = project(train, candidates)
        """
        meta = dict(frame.attrs.get(META, {}))
        if isinstance(data, Samples):
            meta.setdefault("labels", [data.target])
        meta = field_context(meta, frame.columns, date=date, group=group, amount=amount, report_fields=report_fields, train_roles=train_roles)
        meta = selected_context(meta, fields, mode)
        protected = protected_fields(meta)
        selected = filter_columns(frame.columns, fields, mode, set(protected))
        features = [c for c in selected if c in candidates or (mode == "keep" and c in frame.attrs.get(META, {}).get("sources", []))]
        features.extend(c for c in meta["train_roles"] if c not in protected and c not in features)
        out = frame.loc[:, list(dict.fromkeys([*features, *(c for c in retained_columns(meta) if c in frame)]))].copy()
        out.attrs[META] = meta
        attach_dictionary(out, combined_dictionary(frame))
        return out, features

    if isinstance(data, Samples):
        train, features = project(data.train, data.features)
        test, _ = project(data.test, features)
        if not features:
            raise ValueError("字段集筛选后没有可训练的特征")
        origin = data.search_origin
        if origin is not None:
            origin = field_set(origin, mode=mode, fields=fields, date=date, group=group, amount=amount, report_fields=report_fields, train_roles=train_roles)
        report_train = project(data.report_train, features)[0] if data.report_train is not None else None
        return replace(data, train=train, test=test, features=features, search_origin=origin, report_train=report_train)
    return project(data, candidate_fields(data))[0]


class Partitions(dict):
    """按稳定端口标识保存拆分后的 DataFrame，缓存两个有序分区的建模样本。

    **参数**

    :param partitions: 稳定分区标识到 DataFrame 的映射。

    **输出结果**

    返回 Partitions 实例。

    **演示样例**

    .. code-block:: python

        partitions = Partitions(train=train, test=test)
    """

    @cached_property
    def samples(self):
        """将恰好两份分区按顺序绑定为建模样本。

        **参数**

        无。

        **输出结果**

        有标签时为 Samples，未绑定标签时为原分区对象。

        **演示样例**

        .. code-block:: python

            samples = partitions.samples
        """
        if len(self) != 2:
            raise ValueError("建模样本端口需要两个分区，依次作为训练集和评估集")
        if not next(iter(self.values())).attrs.get(META, {}).get("labels"):
            return self
        return model_samples(*self.values())
