"""可视化流程使用的 hscredit 算子，拟合仅使用训练分区。"""

from dataclasses import dataclass, replace
import json
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd

from hscredit.core.models._contracts import positive_probability
from .deployment import export_model, rules_document
from .dictionary_labels import attach_dictionary, combined_dictionary, model_dictionary_options, report_dictionary, rule_options, swap_options, with_feature_map
from .execution import check_frame_overlap, reference_bins, rules_predictor
from .flow_algorithms import native_transform
from .analysis import display_table
from .flow_business import comparison_report, exploration_report, feature_batch_report, mine_tree_rules
from . import flow_training
from .flow_graph_learning import temporal_graph, split_graph, graph_search, train_graph, graph_report
from . import flow_fields
from .flow_fields import define_labels, field_set, label_definition
from .splitting import SplitPart, SplitRequest, split_frame
from .storage import write_json
from .targets import label_map, validate_columns


@dataclass
class Source:
    """携带历史建模数据、候选字段与正类编码后的目标名。

    **参数**

    :param frame: 当前上游输入的数据表。
    :param features: 按模型输入顺序排列的候选字段列表。
    :param target: 主标签列名或标签定义。

    **输出结果**

    返回 Source 实例。

    **演示样例**

    .. code-block:: python

        source = select_fields(data, target="坏样本", features=["年龄"])
    """

    frame: pd.DataFrame
    features: list
    target: str


@dataclass
class Samples:
    """携带训练及评估分区、目标、特征和待拟合步骤。添加变换时创建新样本描述，可保留折内搜索谱系。

    **参数**

    :param train: 用于拟合预处理与模型的训练表。
    :param test: 仅用于独立评估的数据表。
    :param features: 按模型输入顺序排列的候选字段列表。
    :param target: 主标签列名或标签定义。
    :param steps: 按调用次序保存的待拟合原生变换器。
    :param fitted_steps: 已经在训练集上拟合的变换器序列。
    :param search_origin: 在搜索折内重新拟合前的原始样本。
    :param search_steps: 搜索各折需要重建的处理步骤。
    :param report_train: 用于报告的完整训练分区，可包含缺失标签行。

    **输出结果**

    返回 Samples 实例。

    **演示样例**

    .. code-block:: python

        samples = Samples(train, test, ["年龄"], "坏样本")
    """

    train: pd.DataFrame
    test: pd.DataFrame
    features: list
    target: str
    steps: tuple = ()
    fitted_steps: tuple = ()
    search_origin: object = None
    search_steps: tuple = ()
    report_train: pd.DataFrame = None

    @property
    def raw_features(self):
        """仅在首个变换之前提供原始候选列，避免沿用失效字段。

        **参数**

        无。

        **输出结果**

        原始字段列表或 None。

        **演示样例**

        .. code-block:: python

            from hscredit.core.encoders import WOEEncoder
            encoder = WOEEncoder(features=samples.raw_features)
        """
        return None if self.steps or self.fitted_steps else self.features

    def then(self, transformer):
        """在样本上追加一个未拟合原生估计器，在训练折中学习变换。

        **参数**

        :param transformer: 具有 fit_transform 和 transform 接口的原生估计器。

        **输出结果**

        新的 Samples，原对象及评估集保持完整。

        **演示样例**

        .. code-block:: python

            from hscredit.core.selectors import NullSelector
            next_samples = samples.then(NullSelector(threshold=0.9))
        """
        return replace(self, steps=(*self.steps, transformer))


@dataclass
class Rules:
    """将候选 Rule 对象和产生它们的样本关联起来。

    **参数**

    :param samples: 已绑定训练、评估分区及特征处理步骤的 Samples 对象。
    :param items: 在该样本上得到的候选规则列表。
    :param tree: 完整树输出关联的已拟合提取器，供跨样本节点报告复用。
    :param feature_map: 规则挖掘节点显式指定的字段含义。

    **输出结果**

    返回 Rules 实例。

    **演示样例**

    .. code-block:: python

        group = Rules(samples, [rule])
    """

    samples: Samples
    items: list
    tree: object = None
    feature_map: dict = None


@dataclass
class Artifact:
    """把已拟合的预测器、样本分区及可选搜索摘要传给校准、评分和报告。

    **参数**

    :param samples: 已绑定训练、评估分区及特征处理步骤的 Samples 对象。
    :param model: 已经拟合的预测器。
    :param rules: 生成策略的原始规则序列。
    :param logic: 组合方式，or 表示任一命中，and 表示同时命中。
    :param tuning: 搜索配置或执行后的调参摘要，视调用位置而定。
    :param feature_map: 合并各规则挖掘节点显式指定的字段含义。

    **输出结果**

    返回 Artifact 实例。

    **演示样例**

    .. code-block:: python

        artifact = Artifact(samples, fitted_model)
    """

    samples: Samples
    model: object
    rules: tuple = ()
    logic: str = "or"
    tuning: dict = None
    feature_map: dict = None

    def prediction_frame(self, frame):
        """取出制品实际使用的原始输入字段，避免规则将评估标签记为推理字段。

        **参数**

        :param frame: 当前评估数据表。

        **输出结果**

        与模型字段顺序一致的 DataFrame。

        **演示样例**

        .. code-block:: python

            x = classifier.prediction_frame(test)
        """
        fields = self.samples.features
        if self.rules:
            from hscredit.core.rules.rule import get_columns_from_query

            fields = getattr(self.model, "feature_names_in_", None)
            if fields is None:
                fields = sorted({c for rule in self.rules for c in get_columns_from_query(rule.expr)})
        missing = [c for c in fields if c not in frame]
        if missing:
            raise ValueError("评估样本缺少预测字段：" + "、".join(missing))
        return frame[list(fields)]


def read_source(workspace, dataset_id, revision, *, target, features, positive_label=1):
    """旧流程从任务快照选择目标和特征，构造拆分节点所需的建模数据。

    **参数**

    :param workspace: 工作空间，负责按版本读取快照及定位资源。
    :param dataset_id: 已登记数据集的内部标识。
    :param revision: 要读取的数据集版本号。
    :param target: 主标签列名或标签定义。
    :param features: 按模型输入顺序排列的候选字段列表。
    :param positive_label: 二分类中映射为坏样本 1 的原始取值。

    **输出结果**

    Source，包含数据、候选特征和编码后的主标签。

    **演示样例**

    .. code-block:: python

        model_source = flow.read_source(workspace, asset['id'], asset['revision'], target='坏样本', features=['age_year'])
    """
    frame = workspace.read_flow_frame(dataset_id, revision)
    return select_fields(frame, target=target, features=features, positive_label=positive_label)


def select_fields(frame, *, target, features, positive_label=1):
    """按旧版建模节点配置提取训练字段，将指定正类转为 1。

    **参数**

    :param frame: 当前上游输入的数据表。
    :param target: 主标签列名或标签定义。
    :param features: 按模型输入顺序排列的候选字段列表。
    :param positive_label: 二分类中映射为坏样本 1 的原始取值。

    **输出结果**

    Source，含对齐的数据、特征及主标签。

    **演示样例**

    .. code-block:: python

        source = select_fields(data, target="坏样本", features=["年龄"])
    """
    validate_columns(frame, features)
    if target in features:
        raise ValueError("目标字段不能作为输入特征")
    y = label_map(frame, {"target": target, "positive_label": positive_label})[target].dropna()
    return Source(frame.loc[y.index].assign(**{target: y.astype(int)}), features, target)


def split_samples(source, *, method="random", test_ratio=0.25, time_col="", cutoff="", seed=42):
    """按旧版 Source 中的分类目标执行随机分层留出或时间外验证。

    **参数**

    :param source: 携带特征和主目标的 Source。
    :param method: 当前算子选择的算法或切分方式。
    :param test_ratio: 随机留出用于评估的样本比例。
    :param time_col: 用于排序或时间边界的列名。
    :param cutoff: 时间外验证的起始边界。
    :param seed: 抽样、搜索或估计器使用的随机种子。

    **输出结果**

    Samples，包含互斥的训练集和评估集。

    **演示样例**

    .. code-block:: python

        samples = flow.split_samples(model_source, test_ratio=0.25, seed=42)
    """
    if method == "oot" and (not cutoff or not time_col):
        raise ValueError("时间外验证需要时间字段和起始日期")
    request = SplitRequest(expected_revision=1, method=method, stratify=source.target if method == "random" else None, random_state=seed, time_col=time_col or None, oot_start=cutoff or None, parts=[SplitPart(name="训练", ratio=1 - test_ratio), SplitPart(name="评估", ratio=test_ratio)])
    (_, train), (_, test) = split_frame(source.frame, request)
    if any(part[source.target].nunique() != 2 for part in (train, test)):
        raise ValueError("训练与评估分区均须包含两类标签，请调整样本划分")
    return Samples(train, test, source.features, source.target)


def null_filter(samples, *, threshold=0.95):
    """旧版流水线在训练分区拟合缺失率筛选。

    **参数**

    :param samples: 已绑定训练、评估分区及特征处理步骤的 Samples 对象。
    :param threshold: 筛选阈值，按当前筛选器的统计口径解释。

    **输出结果**

    新的 Samples，原生变换器已追加到待拟合步骤，将在下游训练时拟合。

    **演示样例**

    .. code-block:: python

        filtered_samples = flow.null_filter(samples, threshold=0.9)
    """
    cls, settings = native_transform("null_filter", {"threshold": threshold}, samples.raw_features)
    return samples.then(cls(**settings))


def default_flow_parts():
    """创建独立的默认训练与评估分区配置。

    **参数**

    无。

    **输出结果**

    两项字典列表，训练占 70%，评估占 30%。

    **演示样例**

    .. code-block:: python

        parts = default_flow_parts()
    """
    return [{"id": "train", "name": "训练集", "ratio": 0.7}, {"id": "test", "name": "测试集", "ratio": 0.3}]


def split_dataset(frame, *, parts=None, method="random", seed=42, stratify="", time_col="", group_col="", time_mode="ratio", cutoffs=None, gap=0, oot_start="", oot_end="", labels=None):
    """根据划分方法拆分输入表，将每份结果绑定到稳定输出端口。

    **参数**

    :param frame: 当前上游输入的数据表。
    :param parts: 有序分区配置，每项包含 id、名称及比例或分支条件。
    :param method: 当前算子选择的算法或切分方式。
    :param seed: 抽样、搜索或估计器使用的随机种子。
    :param stratify: 随机切分时用于分层的列名。
    :param time_col: 用于排序或时间边界的列名。
    :param group_col: 组标识字段，相同组应进入同一分区。
    :param time_mode: 时间切分模式，ratio 按比例，cutoff 按日期边界。
    :param cutoffs: 相邻时间分区间递增的日期边界。
    :param gap: 时间分区之间排除的行数。
    :param oot_start: 时间外评估窗口起点。
    :param oot_end: 可选的时间外评估窗口终点。
    :param labels: 可复用的标签规则，包含任务类型、目标与缺失值策略。

    **输出结果**

    Partitions，以稳定的分区端口 ID 取出各份 DataFrame。

    **演示样例**

    .. code-block:: python

        partitions = flow.split_dataset(labeled_data, parts=parts, method='random', seed=42)
    """
    if parts is None:
        parts = default_flow_parts()
    if isinstance(frame, Source):
        frame = frame.frame
    if labels is not None:
        frame = flow_fields.apply_definition(frame, labels)
    if method == "stratified":
        if not stratify:
            raise ValueError("分层抽样需要选择分层字段")
        method = "random"
    if method == "condition":
        from .split_tree import condition_mask
        from .storage import column_kind

        remaining = frame
        result = flow_fields.Partitions()
        kinds = {col: column_kind(col, frame[col]) for col in frame}
        for part, rule in zip(parts, partition_conditions(parts)):
            mask = condition_mask(remaining, rule, kinds)
            result[part["id"]] = remaining.loc[mask]
            remaining = remaining.loc[~mask]
        result[parts[-1]["id"]] = remaining
        return result
    request = SplitRequest(expected_revision=1, method=method, random_state=seed, stratify=(stratify or None) if method == "random" else None, time_col=time_col or None, group_col=group_col or None, time_mode=time_mode, cutoffs=cutoffs or [], gap=gap, oot_start=oot_start or None, oot_end=oot_end or None, parts=[SplitPart(name=p["name"], ratio=p["ratio"]) for p in parts])
    return flow_fields.Partitions((p["id"], subset) for p, (_, subset) in zip(parts, split_frame(frame, request)))


def partition_conditions(parts):
    """校验顺序分配的条件树，最后一份承接其余样本。

    **参数**

    :param parts: 有序分区配置，每项包含 id、名称及比例或分支条件。

    **输出结果**

    前面各分区的条件表达式列表。

    **演示样例**

    .. code-block:: python

        conditions = partition_conditions(parts)
    """
    from .split_tree import validate_tree

    rules = [{"condition": p.get("condition"), "action": {"type": "dataset", "name": p["name"]}} for p in parts[:-1]]
    validate_tree({"type": "condition", "rules": rules, "otherwise": {"type": "dataset", "name": parts[-1]["name"]}}, 1)
    return [r["condition"] for r in rules]


def concat_columns(left, right, join):
    """根据并集、交集或单侧规则推导追加后的列序。

    **参数**

    :param left: 左侧输入。
    :param right: 右侧输入。
    :param join: 纵向追加时的列集合策略，可取 inner、outer、left 或 right。

    **输出结果**

    输出列名列表。

    **演示样例**

    .. code-block:: python

        concat_columns(["a","b"], ["b","c"], "inner")
    """
    if join == "inner":
        return [c for c in left if c in right]
    if join == "outer":
        return list(dict.fromkeys([*left, *right]))
    if join == "left":
        return list(left)
    if join == "right":
        return list(right)
    raise ValueError("请选择有效的字段合并方式")


def concat_frames(left, right, *, join="outer"):
    """按行追加两张表，左表记录排在右表之前。

    **参数**

    :param left: 左侧输入。
    :param right: 右侧输入。
    :param join: 纵向追加时的列集合策略，可取 inner、outer、left 或 right。

    **输出结果**

    按所选列集合纵向追加的 DataFrame，包含合并后的字段元数据。

    **演示样例**

    .. code-block:: python

        stacked_data = flow.concat_frames(left=train, right=test, join='inner')
    """
    from .storage import MAX_DATASET_ROWS

    columns = concat_columns(left.columns, right.columns, join)
    if len(left) + len(right) > MAX_DATASET_ROWS:
        raise ValueError("合并结果超过平台数据集大小上限")
    result = pd.concat([left.reindex(columns=columns), right.reindex(columns=columns)], ignore_index=True)
    meta = flow_fields.combined_context(left.attrs.get(flow_fields.META, {}), right.attrs.get(flow_fields.META, {}), columns)
    if meta:
        result.attrs[flow_fields.META] = meta
    return attach_dictionary(result, combined_dictionary(left, right))


def _merge_keys(on, left_on, right_on):
    """解析同名或异名连接键并校验配对。

    **参数**

    :param on: 两侧同名的关联键，支持复合键。
    :param left_on: 左表键名，顺序与 right_on 对应。
    :param right_on: 右表键名，顺序与 left_on 对应。

    **输出结果**

    左键列表和右键列表。

    **演示样例**

    .. code-block:: python

        left_keys, right_keys = _merge_keys(["客户"], None, None)
    """

    def names(keys):
        """将单列或复合关联键统一成有序列表。

        **参数**

        :param keys: 单个键名、键名列表或 None。

        **输出结果**

        保留原顺序的列名列表。

        **演示样例**

        .. code-block:: python

            left_keys = names("客户号")
        """
        return [keys] if isinstance(keys, str) else list(keys or [])

    shared, left, right = map(names, (on, left_on, right_on))
    if shared:
        if left or right:
            raise ValueError("同名关联键和左右关联键只能选择一种")
        left = right = shared
    if not left or len(left) != len(right):
        raise ValueError("请选择同名关联键，或依次选择数量相同的左右关联键")
    if len(set(left)) != len(left) or len(set(right)) != len(right):
        raise ValueError("同一侧的关联键不能重复")
    return left, right


def merge_schema(left, right, on=None, left_on=None, right_on=None, suffixes=("_x", "_y")):
    """验证关联键与重名后缀，推导实际拼接列和两侧改名映射。

    **参数**

    :param left: 左侧输入。
    :param right: 右侧输入。
    :param on: 两侧同名的关联键，支持复合键。
    :param left_on: 左表键名，顺序与 right_on 对应。
    :param right_on: 右表键名，顺序与 left_on 对应。
    :param suffixes: 左右表重名非键列各自追加的后缀。

    **输出结果**

    列名列表、左表改名字典和右表改名字典。

    **演示样例**

    .. code-block:: python

        columns, lhs, rhs = merge_schema(["id","x"], ["id","x"], on=["id"])
    """
    lhs, rhs = _merge_keys(on, left_on, right_on)
    for label, keys, columns in [("左表", lhs, left), ("右表", rhs, right)]:
        missing = [key for key in keys if key not in columns]
        if missing:
            raise ValueError(label + "缺少关联键：" + "、".join(missing))
    shared = {a for a, b in zip(lhs, rhs) if a == b}
    overlap = (set(left) & set(right)) - shared
    left_names = {c: c + suffixes[0] for c in overlap}
    right_names = {c: c + suffixes[1] for c in overlap}
    columns = [left_names.get(c, c) for c in left]
    columns.extend(right_names.get(c, c) for c in right if c not in shared)
    if len(set(columns)) != len(columns):
        raise ValueError("拼接后的字段重名，请调整左右后缀或重命名输入字段")
    return columns, left_names, right_names


def merge_columns(left, right, on=None, left_on=None, right_on=None, suffixes=("_x", "_y")):
    """按关联配置返回输出表列名，供旧调用和预览使用。

    **参数**

    :param left: 左侧输入。
    :param right: 右侧输入。
    :param on: 两侧同名的关联键，支持复合键。
    :param left_on: 左表键名，顺序与 right_on 对应。
    :param right_on: 右表键名，顺序与 left_on 对应。
    :param suffixes: 左右表重名非键列各自追加的后缀。

    **输出结果**

    有序列名列表。

    **演示样例**

    .. code-block:: python

        columns = merge_columns(["id","x"], ["id","y"], on="id")
    """
    return merge_schema(left, right, on, left_on, right_on, suffixes)[0]


def merge_frames(left, right, *, how="inner", on=None, left_on=None, right_on=None, suffixes=("_x", "_y")):
    """按业务键横向补充字段，适用于主表关联客户属性。

    **参数**

    :param left: 左侧输入。
    :param right: 右侧输入。
    :param how: 横向关联方式，可取 inner、left、right 或 outer。
    :param on: 两侧同名的关联键，支持复合键。
    :param left_on: 左表键名，顺序与 right_on 对应。
    :param right_on: 右表键名，顺序与 left_on 对应。
    :param suffixes: 左右表重名非键列各自追加的后缀。

    **输出结果**

    按指定键关联得到的 DataFrame，保留可用的标签及报告字段。

    **演示样例**

    .. code-block:: python

        attributes = data[['用户编码', 'age_year']].drop_duplicates('用户编码')
        joined_data = flow.merge_frames(data[['用户编码', 'loan_amt']], attributes, on=['用户编码'], how='left')
    """
    from .storage import MAX_DATASET_ROWS

    if how not in {"inner", "left", "right", "outer"}:
        raise ValueError("请选择有效的横向关联方式")
    columns, left_names, right_names = merge_schema(left.columns, right.columns, on, left_on, right_on, suffixes)
    lhs, rhs = _merge_keys(on, left_on, right_on)
    # 多对多匹配可能远大于输入，先按键频数计算行数，再构造实际结果。
    if (len(left) + 1) * (len(right) + 1) > MAX_DATASET_ROWS:

        def counts(frame, keys, name):
            """按复合键统计各键行数，用于在合并前估算结果大小。

            **参数**

            :param frame: 一侧待关联的数据表。
            :param keys: 按同一顺序列出的关联键。
            :param name: 当前侧的计数字段名。

            **输出结果**

            包含有序键值及对应计数的 DataFrame。

            **演示样例**

            .. code-block:: python

                sizes = counts(left, ["客户号"], "left")
            """
            keys_frame = frame[keys].set_axis(range(len(keys)), axis=1)
            for col in keys_frame.select_dtypes(include="category"):
                keys_frame[col] = keys_frame[col].astype(object)
            return keys_frame.groupby(list(keys_frame), dropna=False, sort=False, observed=True).size().rename(name).reset_index()

        sizes = counts(left, lhs, "left").merge(counts(right, rhs, "right"), on=list(range(len(lhs))), how=how)
        if (sizes["left"].fillna(1) * sizes["right"].fillna(1)).sum() > MAX_DATASET_ROWS:
            raise ValueError("合并结果超过平台行数上限，请检查重复关联键")
    keys = {"on": lhs} if lhs == rhs else {"left_on": lhs, "right_on": rhs}
    result = left.merge(right, how=how, suffixes=suffixes, **keys).loc[:, columns]
    meta = flow_fields.combined_context(left.attrs.get(flow_fields.META, {}), right.attrs.get(flow_fields.META, {}), columns, left_names, right_names)
    if meta:
        result.attrs[flow_fields.META] = meta
    return attach_dictionary(result, combined_dictionary(left, right, renames=(left_names, right_names)))


def derive_feature(frame, *, field_name, expression):
    """按表达式给每张输入表增加一列，保留既有标签与字段角色。

    **参数**

    :param frame: 当前上游输入的数据表。
    :param field_name: 新增字段的名称。
    :param expression: 在上游数据上求值的表达式。

    **输出结果**

    包含新字段及原始上下文的 DataFrame。

    **演示样例**

    .. code-block:: python

        derived_data = flow.derive_feature(data, field_name='金额平方', expression='loan_amt * loan_amt')
    """
    from .processing import field_type, parse_expression_text, process_frame

    parsed = parse_expression_text(expression, {name: field_type(frame[name]) for name in frame})
    rule = {"target": field_name, "mode": "add", "expression": parsed["expression"]}
    result, _, _ = process_frame(frame, [rule], freeze=True)
    rule = result.attrs.pop("_hs_frozen")[0]
    result.attrs.update(frame.attrs)
    prior = frame.attrs.get("_hs_processing", {})
    result.attrs["_hs_processing"] = {"rules": [*prior.get("rules", []), rule], "types": prior.get("types") or {k: str(v) for k, v in frame.dtypes.items()}}
    if flow_fields.META in frame.attrs:
        result.attrs[flow_fields.META] = frame.attrs[flow_fields.META]
    return result


def save_frames(value, directory, name):
    """按输出端口保存 Parquet，保留零列表的行数。

    **参数**

    :param value: 需要转换或校验的值。
    :param directory: 当前任务的制品输出目录。
    :param name: 结果名称或稳定的步骤标识。

    **输出结果**

    文件名列表，格式为 dataset_步骤_端口.parquet。

    **演示样例**

    .. code-block:: python

        files = save_frames(partitions, output, "n3")
    """
    frames = output_frames(value)
    files = []
    for port, frame in frames.items():
        filename = f"dataset_{name}_{port}.parquet"
        # 交集可能为零列，通过索引保存这类结果的行数。
        exported = frame.copy(deep=False)
        exported.attrs.pop("_hs_rows", None)
        exported.attrs.pop("_hs_processing", None)
        exported.attrs.pop("_hs_dictionary", None)
        exported.to_parquet(Path(directory) / filename, index=frame.shape[1] == 0)
        files.append(filename)
    return files


def output_frames(value):
    """将单表、分区字典或样本对展开为可展示的数据输出。

    **参数**

    :param value: 需要转换或校验的值。

    **输出结果**

    {端口名: DataFrame}。

    **演示样例**

    .. code-block:: python

        frames = output_frames(samples)
    """
    if isinstance(value, Samples):
        return {"train": value.report_train if value.report_train is not None else value.train, "test": value.test}
    return value if isinstance(value, dict) else {"out": value}


def pair_samples(train, test, *, target, features, positive_label=1, all_features=False):
    """旧流程将两份已有分区按同一二分类目标组合为建模样本。

    **参数**

    :param train: 用于拟合的训练分区或已经绑定的样本对。
    :param test: 独立评估分区，接入样本对时省略。
    :param target: 主标签列名或标签定义。
    :param features: 按模型输入顺序排列的候选字段列表。
    :param positive_label: 二分类中映射为坏样本 1 的原始取值。
    :param all_features: 为真时采用两表共有的全部非目标字段。

    **输出结果**

    Samples，封装训练集、评估集与双方共用特征。

    **演示样例**

    .. code-block:: python

        paired = flow.pair_samples(train, test, target='坏样本', features=['age_year'])
    """
    if all_features:
        features = [c for c in train if c != target and c in test]
    a = select_fields(train, target=target, features=features, positive_label=positive_label)
    b = select_fields(test, target=target, features=features, positive_label=positive_label)
    return Samples(a.frame, b.frame, features, target)


def iv_filter(samples, *, threshold=0.02):
    """旧版流水线按单变量信息价值筛选分类特征。

    **参数**

    :param samples: 已绑定训练、评估分区及特征处理步骤的 Samples 对象。
    :param threshold: 筛选阈值，按当前筛选器的统计口径解释。

    **输出结果**

    新的 Samples，原生变换器已追加到待拟合步骤，将在下游训练时拟合。

    **演示样例**

    .. code-block:: python

        filtered_samples = flow.iv_filter(samples, threshold=0.02)
    """
    cls, settings = native_transform("iv_filter", {"threshold": threshold}, samples.raw_features)
    return samples.then(cls(**settings))


def bin_features(samples, *, method="quantile", max_bins=5, options=None):
    """将指定分箱策略的 OptimalBinning 追加到样本流水线。

    **参数**

    :param samples: 已绑定训练、评估分区及特征处理步骤的 Samples 对象。
    :param method: 当前算子选择的算法或切分方式。
    :param max_bins: 分箱数上限。
    :param options: 传给选定原生算法的构造参数覆盖项。

    **输出结果**

    新的 Samples，原生变换器已追加到待拟合步骤，将在下游训练时拟合。

    **演示样例**

    .. code-block:: python

        binned_samples = flow.bin_features(samples, method='quantile', max_bins=4)
    """
    cls, settings = native_transform("bin_features", {"method": method, "max_bins": max_bins, "options": options}, samples.raw_features)
    return samples.then(cls(**settings))


def encode_features(samples, *, encoder, features=None, options=None, model_type=None):
    """按登记类名构造 hscredit 编码器并追加到样本流水线。

    **参数**

    :param samples: 已绑定训练、评估分区及特征处理步骤的 Samples 对象。
    :param encoder: hscredit 编码器类名。
    :param features: 按模型输入顺序排列的候选字段列表。
    :param options: 传给选定原生算法的构造参数覆盖项。
    :param model_type: GBM 编码器选用的提升树后端。

    **输出结果**

    新的 Samples，原生变换器已追加到待拟合步骤，将在下游训练时拟合。

    **演示样例**

    .. code-block:: python

        encoded_samples = flow.encode_features(samples, encoder='WOEEncoder',
                                               features=['age_year'], options={'regularization': 1.0})
    """
    cls, settings = native_transform(
        "encode_features",
        {"encoder": encoder, "features": features, "options": options, "model_type": model_type},
        samples.raw_features,
    )
    return samples.then(cls(**settings))


def woe_encode(samples, *, regularization=1.0):
    """旧版流水线将类别或箱编号映射为证据权重。

    **参数**

    :param samples: 已绑定训练、评估分区及特征处理步骤的 Samples 对象。
    :param regularization: WOE 统计的平滑强度。

    **输出结果**

    新的 Samples，原生变换器已追加到待拟合步骤，将在下游训练时拟合。

    **演示样例**

    .. code-block:: python

        encoded_samples = flow.woe_encode(samples, regularization=1.0)
    """
    cls, settings = native_transform("woe_encode", {"regularization": regularization}, samples.raw_features)
    return samples.then(cls(**settings))


def fit_transforms(samples):
    """在当前训练分区复用已有转换并拟合新增步骤。

    **参数**

    :param samples: 已绑定训练、评估分区及特征处理步骤的 Samples 对象。

    **输出结果**

    已拟合变换器列表与转换后的训练表。

    **演示样例**

    .. code-block:: python

        steps, X_train = fit_transforms(samples)
    """
    return flow_training.transform_training(samples.train[samples.features], samples.train[samples.target], samples.steps, samples.fitted_steps)


DEFAULT_METRIC_CODE = "def metric(y_true, y_pred):\n    import numpy as np\n    return float(np.mean(np.abs(y_true - y_pred)))"


def configure_search(*, search_space, n_trials=10, cv=3, sampler="tpe", metric="auto", validation_fraction=0.2, sampler_kwargs=None, hub_package="samplers/auto_sampler", hub_class="AutoSampler", metric_params=None, metric_code="", metric_direction="minimize"):
    """为模型声明候选参数空间和选模指标，接入模型后才开始搜索。

    **参数**

    :param search_space: 模型构造参数到候选列表或维度配置的映射。
    :param n_trials: 搜索试验次数上限。
    :param cv: 训练分区内部的折数；None 表示单次留出。
    :param sampler: Optuna 或 OptunaHub 采样器名称。
    :param metric: 评分指标标识，auto 按任务类型选择默认值。
    :param validation_fraction: 单次留出时分配给内部验证的比例。
    :param sampler_kwargs: 采样器构造参数。
    :param hub_package: OptunaHub 采样器包路径。
    :param hub_class: 包内采样器类名。
    :param metric_params: 传给选模评分函数的额外参数。
    :param metric_code: 自定义评分函数的 Python 定义。
    :param metric_direction: 自定义指标的优化方向。

    **输出结果**

    供模型 tuning 端口使用的搜索配置字典。

    **演示样例**

    .. code-block:: python

        search = flow.configure_search(search_space={'C': [0.1, 1.0]}, sampler='grid', cv=3)
        classifier = flow.train_model(samples, model='logistic', tuning=search)
    """
    from .flow_search import resolve_metric, validate_sampler

    config = dict(search_space=search_space, n_trials=n_trials, cv=cv, sampler=sampler, metric=metric, validation_fraction=validation_fraction, sampler_kwargs=sampler_kwargs or {}, hub_package=hub_package, hub_class=hub_class, metric_params=metric_params or {}, metric_code=metric_code, metric_direction=metric_direction)
    validate_sampler(config)
    resolve_metric(config)
    flow_training.search_dimensions(config)
    return config


def _train_samples(samples, model, params, seed, regression, unlabeled, pretraining, fit_params, tuning):
    """按样本谱系选择原始训练数据，组织拟合、预训练或逐折搜索。

    **参数**

    :param samples: 已绑定训练、评估分区及特征处理步骤的 Samples 对象。
    :param model: 已登记的模型标识或 hscredit 原生模型类。
    :param params: 当前节点的有效参数。
    :param seed: 抽样、搜索或估计器使用的随机种子。
    :param regression: 为真时使用连续目标与回归指标。
    :param unlabeled: 独立无标签训练表，仅供预训练使用。
    :param pretraining: 网络预训练的参数字典。
    :param fit_params: 传给估计器 fit 的参数，可包含逐样本数组。
    :param tuning: 搜索配置或执行后的调参摘要，视调用位置而定。

    **输出结果**

    含最终预测器与搜索摘要的 Artifact。

    **演示样例**

    .. code-block:: python

        artifact = _train_samples(samples, "logistic", {}, 42, False, None, {}, {}, None)
    """
    check_frame_overlap(samples.train, samples.test)
    origin = samples.search_origin if tuning and samples.search_origin is not None else samples
    replay = origin is not samples
    pending = (*samples.search_steps, *samples.steps) if replay else samples.steps
    fitted = () if replay else samples.fitted_steps
    if unlabeled is not None:
        validate_columns(unlabeled, origin.features)
    recipe = dict(model=model, settings=params or {}, seed=seed, regression=regression, pending=pending, fitted=fitted, unlabeled=unlabeled, pretraining=pretraining)
    runtime = flow_training.training_arguments(fit_params, origin.train, samples.search_origin.train if samples.search_origin else None)
    estimator, summary = flow_training.train(origin.train[origin.features], origin.train[origin.target], recipe=recipe, fit_params=runtime, tuning=tuning)
    return Artifact(origin, estimator, tuning=summary)


def train_model(samples, test=None, *, model="logistic", params=None, seed=42, unlabeled=None, pretrain_epochs=10, pretraining_ratio=0.5, pretrain_params=None, fit_params=None, tuning=None, labels=None):
    """调用所选分类器拟合训练分区，可连接搜索配置及独立预训练数据。

    **参数**

    :param samples: 已绑定训练、评估分区及特征处理步骤的 Samples 对象。
    :param test: 独立评估分区，接入样本对时省略。
    :param model: 已登记的模型标识或 hscredit 原生模型类。
    :param params: 当前节点的有效参数。
    :param seed: 抽样、搜索或估计器使用的随机种子。
    :param unlabeled: 独立无标签训练表，仅供预训练使用。
    :param pretrain_epochs: 无标签预训练轮数。
    :param pretraining_ratio: 预训练时的特征遮盖比例。
    :param pretrain_params: 传给 pretrain 方法的参数覆盖项。
    :param fit_params: 传给估计器 fit 的参数，可包含逐样本数组。
    :param tuning: 搜索配置或执行后的调参摘要，视调用位置而定。
    :param labels: 可复用的标签规则，包含任务类型、目标与缺失值策略。

    **输出结果**

    Artifact，含拟合后的分类器、样本及可选调参摘要。

    **演示样例**

    .. code-block:: python

        from hscredit.core.models import LogisticRegression
        classifier = flow.train_model(samples, model=LogisticRegression, params={'C': 0.5})
    """
    if isinstance(samples, pd.DataFrame):
        if test is None:
            raise ValueError("请连接独立评估集")
        if labels is not None and labels.get("task_type", "classification") != "classification":
            raise ValueError("分类模型需要分类标签定义")
        if labels is not None:
            samples, test = flow_fields.apply_definition(samples, labels), flow_fields.apply_definition(test, labels)
        samples = flow_fields.model_samples(samples, test)
    else:
        if test is not None:
            raise ValueError("建模样本已包含独立评估集")
        samples = flow_fields.bind_pair(samples, labels, "classification")
    if samples.train.attrs.get(flow_fields.META, {}).get("task_type") == "regression":
        raise ValueError("分类模型不能使用回归建模样本")
    pretraining = dict(max_epochs=pretrain_epochs, pretraining_ratio=pretraining_ratio, **(pretrain_params or {}))
    return _train_samples(samples, model, params, seed, False, unlabeled, pretraining, fit_params, tuning)


def train_regression(train, test=None, *, target="", features=(), model="resnet", params=None, seed=42, unlabeled=None, pretrain_epochs=10, pretraining_ratio=0.5, pretrain_params=None, fit_params=None, tuning=None, labels=None):
    """调用所选回归器拟合连续目标，可连接搜索配置及独立预训练数据。

    **参数**

    :param train: 用于拟合的训练分区或已经绑定的样本对。
    :param test: 独立评估分区，接入样本对时省略。
    :param target: 主标签列名或标签定义。
    :param features: 按模型输入顺序排列的候选字段列表。
    :param model: 已登记的模型标识或 hscredit 原生模型类。
    :param params: 当前节点的有效参数。
    :param seed: 抽样、搜索或估计器使用的随机种子。
    :param unlabeled: 独立无标签训练表，仅供预训练使用。
    :param pretrain_epochs: 无标签预训练轮数。
    :param pretraining_ratio: 预训练时的特征遮盖比例。
    :param pretrain_params: 传给 pretrain 方法的参数覆盖项。
    :param fit_params: 传给估计器 fit 的参数，可包含逐样本数组。
    :param tuning: 搜索配置或执行后的调参摘要，视调用位置而定。
    :param labels: 可复用的标签规则，包含任务类型、目标与缺失值策略。

    **输出结果**

    Artifact，含拟合后的回归器、样本及可选调参摘要。

    **演示样例**

    .. code-block:: python

        regressor = flow.train_regression(reg_samples, model='resnet', params={'max_epochs': 5})
    """
    if isinstance(train, (flow_fields.Partitions, Samples)):
        train = flow_fields.bind_pair(train, labels, "regression")
    elif labels is not None:
        if test is None or labels.get("task_type") != "regression":
            raise ValueError("回归训练需要回归标签定义及训练、评估分区")
        train, test = flow_fields.model_samples(flow_fields.apply_definition(train, labels), flow_fields.apply_definition(test, labels)), None
    bound = train if isinstance(train, Samples) else None
    if bound is not None:
        if test is not None or bound.train.attrs.get(flow_fields.META, {}).get("task_type") != "regression":
            raise ValueError("请接入回归建模样本，或分别接入训练集和评估集")
        train, test = bound.train, bound.test
    if test is None:
        raise ValueError("请接入独立评估集")
    meta = train.attrs.get(flow_fields.META, {})
    if meta.get("task_type") == "regression" and meta.get("labels"):
        inherited = meta["labels"][0]
        if target and target != inherited:
            raise ValueError("模型目标与上游回归标签不一致")
        target = inherited
        if bound is None and test.attrs.get(flow_fields.META, {}).get("labels") == meta["labels"]:
            bound = flow_fields.model_samples(train, test)
            train, test = bound.train, bound.test
    if flow_fields.META in train.attrs:
        allowed = set(flow_fields.candidate_fields(train)) & set(flow_fields.candidate_fields(test))
        if set(features) - allowed:
            raise ValueError("回归输入特征不能包含标签、标签来源或报告专用字段")
        features = features or [c for c in train if c in allowed and c != target]
    if target in features:
        raise ValueError("目标字段不能作为输入特征")

    def labeled(frame):
        """为直接接入回归模型的数据表准备连续目标。

        **参数**

        :param frame: 训练或评估表。

        **输出结果**

        仅保留非缺失目标行、已校验目标数值的副本。

        **演示样例**

        .. code-block:: python

            clean_train = labeled(train)
        """
        validate_columns(frame, [target, *features])
        clean = frame.loc[frame[target].notna()].copy()
        clean[target] = flow_fields.regression_values(clean[target])
        return clean

    samples = replace(bound, features=features) if bound is not None else Samples(labeled(train), labeled(test), features, target)
    pretraining = dict(max_epochs=pretrain_epochs, pretraining_ratio=pretraining_ratio, **(pretrain_params or {}))
    return _train_samples(samples, model, params, seed, True, unlabeled, pretraining, fit_params, tuning)


def calibrate_model(artifact, calibration, *, method="platt", positive_label=None, options=None):
    """在独立校准表拟合指定方法，将校准器与原预测器组合。

    **参数**

    :param artifact: 上游已拟合的分类、规则或回归制品。
    :param calibration: 与训练、评估分区独立的校准数据。
    :param method: 当前算子选择的算法或切分方式。
    :param positive_label: 二分类中映射为坏样本 1 的原始取值。
    :param options: 传给选定原生算法的构造参数覆盖项。

    **输出结果**

    Artifact，其中的 CalibratedModel 采用独立分区学到的概率校准。

    **演示样例**

    .. code-block:: python

        calibrated = flow.calibrate_model(classifier, calibration, method='platt')
    """
    from hscredit.core.models import CalibratedModel, ProbabilityCalibrator

    samples = artifact.samples
    check_frame_overlap(samples.train, calibration)
    check_frame_overlap(samples.test, calibration)
    if positive_label is None:
        # 标签节点输出统一为 0/1；原始校准表复用训练时的同一份定义。
        meta = samples.train.attrs.get(flow_fields.META, {})
        if meta.get("definition") and not calibration.attrs.get(flow_fields.META, {}).get("labels"):
            calibration = flow_fields.apply_definition(calibration, meta["definition"])
        positive_label = 1
    data = select_fields(calibration, target=samples.target, features=samples.features, positive_label=positive_label)
    if data.frame[data.target].nunique() != 2:
        raise ValueError("独立校准集必须包含正负两类样本")
    settings = dict(options or {})
    calibrator = ProbabilityCalibrator(method=method, model=artifact.model, calib_ratio=None, positive_class=1, n_bins=settings.pop("n_bins", 10), calibrator_params=settings)
    calibrator.fit(data.frame[data.features], data.frame[data.target])
    return Artifact(samples, CalibratedModel(artifact.model, calibrator))


def mine_rules(samples, *, method="quantile", max_bins=5, min_lift=1.0, min_samples=10, top_n=5, options=None):
    """在训练样本中按单特征分箱生成候选规则，并按提升度与覆盖样本量筛选。

    **参数**

    :param samples: 已绑定训练、评估分区及特征处理步骤的 Samples 对象。
    :param method: 当前算子选择的算法或切分方式。
    :param max_bins: 分箱数上限。
    :param min_lift: 候选规则的最小提升度。
    :param min_samples: 候选规则的最少命中样本数。
    :param top_n: 保留排名靠前的规则条数。
    :param options: 传给选定原生算法的构造参数覆盖项。

    **输出结果**

    Rules，含原始建模样本和排序后的候选规则。

    **演示样例**

    .. code-block:: python

        mined_rules = flow.mine_rules(samples, min_lift=1.0, min_samples=10, top_n=5)
    """
    from hscredit.report.mining import SingleFeatureRuleMiner

    settings = {"min_n_bins": 1, "min_bin_size": 1, "n_jobs": 1, **(options or {})}
    settings = with_feature_map(settings, samples.train, samples.features)
    miner = SingleFeatureRuleMiner(method=method, max_n_bins=max_bins, min_lift=min_lift, min_samples=min_samples, **settings)
    miner.fit(samples.train[samples.features], samples.train[samples.target])
    rules = miner.get_rules(top_n=top_n)
    if not rules:
        raise ValueError("没有符合条件的规则，请调整最小 LIFT 或命中数")
    return Rules(samples, rules, feature_map=(options or {}).get("feature_map"))


def combine_rules(*groups, logic="or", name="组合策略", description=""):
    """把同一份样本上的候选规则组合成可预测的策略。

    **参数**

    :param groups: 共享同一份建模样本的候选规则组，按端口顺序传入。
    :param logic: 组合方式，or 表示任一命中，and 表示同时命中。
    :param name: 结果名称或稳定的步骤标识。
    :param description: 节点或组合策略的业务说明。

    **输出结果**

    Artifact，封装规则分类器及完整组合逻辑。

    **演示样例**

    .. code-block:: python

        strategy = flow.combine_rules(business_rule, logic='or', name='年龄策略')
    """
    from hscredit.core.rules import Rule

    samples = groups[0].samples
    if any(group.samples is not samples for group in groups):
        raise ValueError("组合规则须来自同一个样本划分节点")
    unique = {}
    for group in groups:
        for rule in group.items:
            unique.setdefault(rule.expr, rule)
    if not unique:
        raise ValueError("没有达到训练筛选条件的有效规则，请调整最小 LIFT 或最少命中数")
    rules, used_names = [], set()
    for rule in unique.values():
        label = (rule.name or "规则")[:100]
        number = 1
        while label in used_names:
            number += 1
            suffix = f" ({number})"
            label = (rule.name or "规则")[: 100 - len(suffix)] + suffix
        used_names.add(label)
        rules.append(Rule(rule.expr, name=label, description=rule.description, weight=rule.weight, n_jobs=1))
    rules = tuple(rules)
    meanings = {key: value for group in reversed(groups) for key, value in (group.feature_map or {}).items()}
    return Artifact(samples, rules_predictor(rules, logic, name, description), rules, logic, feature_map=meanings)


def define_rule(samples, *, name="业务规则", expression="", description=""):
    """用已有输入特征编写一条可评估、可组合的业务规则。

    **参数**

    :param samples: 已绑定训练、评估分区及特征处理步骤的 Samples 对象。
    :param name: 结果名称或稳定的步骤标识。
    :param expression: 在上游数据上求值的表达式。
    :param description: 节点或组合策略的业务说明。

    **输出结果**

    Rules，含按表达式定义的规则。

    **演示样例**

    .. code-block:: python

        business_rule = flow.define_rule(samples, name='年轻客户', expression='age_year < 25')
    """
    from hscredit.core.rules.rule import get_columns_from_query
    from .serving import validated_rules

    rules = validated_rules([{"name": name, "expression": expression}])
    rules[0].description = description
    if not set(get_columns_from_query(rules[0].expr)) <= set(samples.features):
        raise ValueError("规则引用了输入特征之外的字段")
    rules[0].predict(samples.train[samples.features].head(5))
    return Rules(samples, rules)


def score_model(artifact, *, base_score=600, pdo=20, method="standard", options=None):
    """使用原生评分转换器将分类模型输出映射到分值。

    **参数**

    :param artifact: 上游已拟合的分类、规则或回归制品。
    :param base_score: 评分转换的基准分。
    :param pdo: 赔率翻倍对应的分差。
    :param method: 当前算子选择的算法或切分方式。
    :param options: 传给选定原生算法的构造参数覆盖项。

    **输出结果**

    Artifact，含可计算评分的 ProbabilityScoreCard。

    **演示样例**

    .. code-block:: python

        scorecard = flow.score_model(classifier, method='standard', options={'direction': 'descending'})
    """
    from hscredit.core.models import ProbabilityScoreCard

    samples = artifact.samples
    settings = {"base_score": base_score, "pdo": pdo, **(options or {})}
    model = ProbabilityScoreCard(model=artifact.model, prefit=True, method=method, **settings)
    model.fit(samples.train[samples.features], samples.train[samples.target])
    return Artifact(samples, model)


def save_artifact(artifact, directory, name):
    """把推理模型写为 joblib，并保存关联的规则或调参摘要。

    **参数**

    :param artifact: 上游已拟合的分类、规则或回归制品。
    :param directory: 当前任务的制品输出目录。
    :param name: 结果名称或稳定的步骤标识。

    **输出结果**

    None；文件位于目标任务目录。

    **演示样例**

    .. code-block:: python

        save_artifact(classifier, output, "n5")
    """
    directory = Path(directory)
    fields = artifact.prediction_frame(artifact.samples.train).columns
    export_model(artifact.model, directory / f"model_{name}.joblib", artifact.samples.train, features=fields)
    if artifact.tuning is not None:
        write_json(directory / f"tuning_{name}.json", artifact.tuning)
    if artifact.rules:
        items = [{"name": r.name, "expression": r.expr} for r in artifact.rules]
        write_json(directory / f"rules_{name}.json", rules_document(items, artifact.logic, name, frame=artifact.samples.train))


def regression_report(artifact, directory, name, *, metrics=("MAE", "MSE", "RMSE", "R²"), datasets=(), input_names=()):
    """评估连续目标预测误差，按已配置的时间或分组维度拆解结果。

    **参数**

    :param artifact: 上游已拟合的分类、规则或回归制品。
    :param directory: 当前任务的制品输出目录。
    :param name: 结果名称或稳定的步骤标识。
    :param metrics: 要写入汇总的误差指标，例如 MAE、RMSE 或 R²。
    :param datasets: 追加的已定义连续目标的评估表。
    :param input_names: 追加评估表的显示名称，按接线顺序对应。

    **输出结果**

    命名报告表映射，同时将回归评估工作簿写入 directory。

    **演示样例**

    .. code-block:: python

        evaluation = flow.regression_report(regressor, output, 'regression', metrics=['MAE', 'RMSE'])
    """
    from hscredit.report._regression_model import error_values, METRICS
    from .job_reports import write_result_workbook

    samples = artifact.samples
    rows = []
    tables = {"回归评估指标": rows}
    from .flow_business import _input_names

    extras = dict(zip(_input_names(datasets, input_names), datasets))
    if extras.keys() & {"训练集", "评估集"}:
        raise ValueError("追加样本名称与默认分区重名")
    details = []

    def summarize(part):
        """调用原生回归误差指标，补充分区的样本数和报告金额。

        **参数**

        :param part: 包含 true、pred 和可选 amount 列的分区。

        **输出结果**

        一个分区或分组的指标字典。

        **演示样例**

        .. code-block:: python

            summary = summarize(part)
        """
        valid = part.dropna(subset=["true"])
        native = error_values(valid.true, valid.pred)
        values = {key: native[METRICS["r2" if key == "R²" else key.lower()]] for key in metrics}
        if samples.train.attrs.get(flow_fields.META, {}).get("task_type") == "regression":
            values["有效目标数"] = len(valid)
        if "amount" in part:
            values["金额合计"] = part.amount.sum(min_count=1)
        return {"样本数": len(part), **values}

    for role, frame in [("训练集", samples.report_train if samples.report_train is not None else samples.train), ("评估集", samples.test), *extras.items()]:
        meta = frame.attrs.get(flow_fields.META, {})
        roles = meta.get("roles", {})
        group_names = meta.get("groups") or ([roles["group"]] if "group" in roles else [])
        y = frame[(meta.get("labels") or [samples.target])[0]]
        predictions = artifact.model.predict(frame[samples.features])
        part = pd.DataFrame({"true": y, "pred": predictions})
        if roles.get("amount"):
            part["amount"] = pd.to_numeric(frame[roles["amount"]], errors="raise")
        rows.append({"分区": role, **summarize(part)})
        dimensions = [(c, "分组") for c in group_names]
        if roles.get("date"):
            dimensions.append((roles["date"], "月份"))
        for column, title in dimensions:
            groups = frame[column]
            if title == "月份":
                groups = pd.to_datetime(groups, errors="raise").dt.to_period("M").astype("string")
            table = tables.setdefault("回归评估 / " + title, [])
            for value, subset in part.groupby(groups, dropna=False, observed=True):
                table.append({"分区": role, **({"分组字段": column} if title == "分组" else {}), title: str(value), **summarize(subset)})
        if role != "训练集":
            detail = flow_fields.prediction_details(frame, {"原始行号": frame.index, "真实值": y, "预测值": predictions})
            if extras:
                detail["评估样本"] = role
            details.append(detail)
    pd.concat(details, ignore_index=True).to_csv(Path(directory) / f"predictions_{name}.csv", index=False, encoding="utf-8-sig")
    tables = {title: display_table(pd.DataFrame(data)) for title, data in tables.items()}
    write_result_workbook(Path(directory), {"tables": tables}, f"report_{name}.xlsx")
    return tables


def add_group_summary(tables, path, frames, meta, default_target):
    """按各分组维度分别汇总多标签样本分布并写入同一工作簿。

    **参数**

    :param tables: 任务结果中的命名表格映射。
    :param path: 目标文件路径。
    :param frames: 分区名称到数据表的映射。
    :param meta: 数据表 attrs 中保存的标签、来源字段和报告角色。
    :param default_target: 缺省主标签列名。

    **输出结果**

    追加分组样本统计的结果表字典。

    **演示样例**

    .. code-block:: python

        tables = add_group_summary(tables, path, frames, meta, "坏样本")
    """
    if len(meta.get("groups", [])) < 2:
        return tables
    rows = []
    for role, frame in frames.items():
        for column in meta["groups"]:
            for group, subset in frame.groupby(column, dropna=False, observed=True):
                for label in meta.get("labels") or [default_target]:
                    row = {"分区": role, "分组字段": column, "分组取值": str(group), "标签": label, "样本数": len(subset), "有效标签数": subset[label].count(), "坏样本率": subset[label].mean()}
                    if meta["roles"].get("amount"):
                        row["金额合计"] = pd.to_numeric(subset[meta["roles"]["amount"]], errors="raise").sum(min_count=1)
                    rows.append(row)
    result = pd.DataFrame(rows)
    tables["分组样本统计"] = display_table(result)
    with pd.ExcelWriter(path, engine="openpyxl", mode="a", if_sheet_exists="new") as writer:
        result.to_excel(writer, sheet_name="分组样本统计", index=False)
    return tables


def evaluate_report(artifact, directory, name, *, bins=5, method="quantile", datasets=(), input_names=()):
    """分别统计分类模型或规则策略在训练集和评估集上的表现。

    **参数**

    :param artifact: 上游已拟合的分类、规则或回归制品。
    :param directory: 当前任务的制品输出目录。
    :param name: 结果名称或稳定的步骤标识。
    :param bins: 报告评分分箱数。
    :param method: 当前算子选择的算法或切分方式。
    :param datasets: 可选的追加评估表，每表沿用上游分类标签。
    :param input_names: 与追加评估表一一对应的显示名称。

    **输出结果**

    命名报告表映射，同时写出分类或规则评估工作簿。

    **演示样例**

    .. code-block:: python

        evaluation = flow.evaluate_report(classifier, output, 'classification', bins=5)
    """
    from hscredit.report import auto_model_report, ruleset_analysis, swap_out_report
    from .flow_business import _input_names

    samples, model = artifact.samples, artifact.model
    directory = Path(directory)
    extras = dict(zip(_input_names(datasets, input_names), datasets))
    if extras.keys() & {"训练集", "评估集"}:
        raise ValueError("追加样本名称与默认分区重名")
    evaluations = {"评估集": samples.test} if not samples.test.empty else {}
    evaluations.update(extras)
    if not evaluations:
        raise ValueError("请将带标签的数据表连接到追加评估样本端口")
    details = []
    for role, frame in evaluations.items():
        check_frame_overlap(samples.train, frame)
        X = artifact.prediction_frame(frame)
        target = (frame.attrs.get(flow_fields.META, {}).get("labels") or [samples.target])[0]
        probability = positive_probability(model.predict_proba(X), getattr(model, "classes_", None), positive_class=1)
        detail = flow_fields.prediction_details(frame, {"原始行号": X.index, "真实标签": frame[target], "正类概率": probability, "预测": np.asarray(model.predict(X))})
        if extras:
            detail["评估样本"], detail["评估主标签"] = role, target
        details.append(detail)
    pd.concat(details, ignore_index=True).to_csv(directory / f"predictions_{name}.csv", index=False, encoding="utf-8-sig")
    path = str(directory / f"report_{name}.xlsx")
    frames = {"训练集": samples.report_train if samples.report_train is not None else samples.train, **evaluations}
    meta = samples.train.attrs.get(flow_fields.META, {})
    names = meta.get("labels") or [samples.target]
    target = {n: (lambda frame, col=n: frame[col]) for n in names} if len(names) > 1 else names[0]
    if artifact.rules:
        rules = list(artifact.rules)
        combined = reduce((lambda a, b: a & b) if artifact.logic == "and" else (lambda a, b: a | b), rules)
        bin_params = {"method": method, "max_n_bins": bins, "min_n_bins": 1, "min_bin_size": 1}
        fields = list(combined.feature_names_in_)

        dictionaries = {role: report_dictionary(frame, samples.train, overrides=artifact.feature_map) for role, frame in frames.items()}
        if extras:
            from hscredit.excel import ExcelWriter
            from .job_reports import _report_sheet

            tables = {"报告目录": []}
            with ExcelWriter().set_filename(path) as writer:
                for i, (role, frame) in enumerate(evaluations.items(), 1):
                    sample_meta = frame.attrs.get(flow_fields.META, {})
                    labels = sample_meta.get("labels") or [samples.target]
                    targets = {col: frame[col] for col in labels}
                    sheet = _report_sheet(writer, role)
                    if sheet.title == "变量分箱":
                        sheet.title = "样本 · 变量分箱"
                    options = swap_options({"bin_params": bin_params}, dictionaries[role], fields, targets=labels)
                    swap_out_report(frame, rules if artifact.logic == "or" else combined, target=targets, save=writer, sheet=sheet, n_jobs=1, **options, **sample_meta.get("roles", {}))
                    entry = {"评估样本": role, "工作表": sheet.title, "标签": "、".join(labels)}
                    if "变量分箱" in writer.workbook.sheetnames:
                        detail_sheet = writer.workbook["变量分箱"]
                        detail_sheet.title = f"分箱明细 {i}"
                        entry["变量分箱"] = detail_sheet.title
                    tables["报告目录"].append(entry)
                    tables[role + " / 组合命中"] = display_table(combined.report(frame, target=targets, **rule_options({}, dictionaries[role], combined)))
                    tables[role + " / 规则累积"] = display_table(ruleset_analysis(frame, rules, target=targets, n_jobs=1))
            return tables
        options = swap_options({"bin_params": bin_params}, dictionaries["评估集"], fields, targets=names)
        swap_out_report(samples.test, rules if artifact.logic == "or" else combined, target=target, save=path, n_jobs=1, **options, **meta.get("roles", {}))
        tables = {role + " / 组合命中": display_table(combined.report(frame, target=samples.target, **rule_options({}, dictionaries[role], combined))) for role, frame in frames.items()}
        tables["评估集 / 规则累积"] = display_table(ruleset_analysis(samples.test, rules, target=samples.target, n_jobs=1))
        return add_group_summary(tables, path, frames, meta, samples.target)
    train_x = samples.train[samples.features]
    rules = reference_bins(train_x, samples.train[samples.target], {"method": method, "max_n_bins": bins})
    groups = {}
    for role, frame in frames.items():
        field_meta = frame.attrs.get(flow_fields.META, meta)
        labels = tuple(field_meta.get("labels") or [samples.target])
        dimensions = tuple(sorted(field_meta.get("roles", {}).items()))
        definition = json.dumps(field_meta.get("definition"), ensure_ascii=False, sort_keys=True) if extras else ""
        group = groups.setdefault((labels, dimensions, tuple(field_meta.get("groups", [])), definition), {})
        columns = list(dict.fromkeys([*samples.features, *flow_fields.retained_columns(field_meta), *labels]))
        group[role] = frame[columns]
    tables, catalog = {}, []
    for i, ((labels, dimensions, _, _), group) in enumerate(groups.items(), 1):
        target = {col: (lambda frame, c=col: frame[c]) for col in labels} if len(labels) > 1 else labels[0]
        report = auto_model_report(model, datasets=group, target=target, features=samples.features, rules=rules, method=method, max_n_bins=bins, verbose=False, n_jobs=1)
        filename = f"report_{name}.xlsx" if i == 1 else f"report_{name}_labels_{i}.xlsx"
        source = report_dictionary(*group.values(), samples.train)
        options = model_dictionary_options(dict(dimensions), source, samples.features, frame=next(iter(group.values())))
        report.to_excel(str(directory / filename), method=method, max_n_bins=bins, mode="strict", return_result=True, **options).ensure_publishable()
        group_tables = {"跨样本评估指标": display_table(report.get_metrics())}
        if len(labels) > 1:
            from hscredit.report._model_protocol import display_label

            for label in labels:
                group_tables["标签评估 / " + label] = display_table(report.get_metrics(label=display_label(label)))
        group_meta = next(iter(group.values())).attrs.get(flow_fields.META, meta)
        add_group_summary(group_tables, str(directory / filename), group, group_meta, labels[0])
        prefix = f"口径组 {i} / " if len(groups) > 1 else ""
        tables.update({prefix + k: v for k, v in group_tables.items()})
        catalog.append({"工作簿": filename, "样本": "、".join(group), "标签": "、".join(labels)})
    if extras or len(catalog) > 1:
        tables["报告目录"] = catalog
    return tables
