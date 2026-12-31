"""流程画布算子目录、图校验、代码生成与任务执行。"""

import math
import re
import inspect
from collections import Counter
from functools import lru_cache
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from pprint import pformat
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError, conint, validator

from . import flow_operators as ops
from .downloads import DownloadOptions
from .job_output import preview_table
from .flow_algorithms import TRANSFORM_FAMILIES, algorithm_catalog, mining_options, native_transform, pretrain_options
from .flow_graph_learning import (
    GRAPH_LEARNERS,
    GRAPH_LEARNER_INPUTS,
    GRAPH_TASKS,
    graph_learners_for,
    temporal_builder,
    validate_temporal_model,
)
from .flow_regressors import regressor_catalog
from . import flow_selectors as selection
from . import custom_operators as custom
from .splitting import SplitPart
from .targets import LabelParams, LabelLogicParams, source_columns
from . import flow_fields


class ConfigModel(BaseModel):
    """画布参数模型的基类，拒绝未登记字段和非有限数。

    **参数**

    无。

    **输出结果**

    返回 ConfigModel 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        ConfigModel()
    """

    class Config:
        """设置请求字段校验约束。

        **参数**

        无。

        **输出结果**

        Pydantic 读取该内部配置以拒绝未知字段。

        **演示样例**

        .. code-block:: python

            policy = ConfigModel.Config.extra
        """

        extra = "forbid"
        allow_inf_nan = False


class SourceParams(ConfigModel):
    """描述旧版建模字段和二分类正类口径。

    **参数**

    :param target: 目标字段。
    :param features: 输入特征。
    :param positive_label: 坏样本取值。

    **输出结果**

    返回 SourceParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        SourceParams(target="坏样本", features=["年龄"])
    """

    target: str = Field("", title="目标字段")
    features: List[str] = Field(default_factory=list, title="输入特征")
    positive_label: Any = Field(1, title="坏样本取值")


class PairParams(SourceParams):
    """配置旧版训练表与评估表的共同特征。

    **参数**

    :param target: 目标字段。
    :param features: 输入特征。
    :param positive_label: 坏样本取值。
    :param all_features: 使用两侧全部共有非目标字段。

    **输出结果**

    返回 PairParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        PairParams(target="坏样本", all_features=True)
    """

    all_features: bool = Field(False, title="使用两侧全部共有非目标字段")


class FieldSetParams(ConfigModel):
    """配置候选列投影、报告维度及其入模权限。

    **参数**

    :param mode: 字段筛选方式。
    :param fields: 字段集。
    :param date: 报告时间字段。
    :param group: 一个或多个报告分组字段。
    :param amount: 报告金额字段。
    :param report_fields: 其他保留字段（不参与训练）。
    :param train_roles: 同时参与训练的报告字段。

    **输出结果**

    返回 FieldSetParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        FieldSetParams(mode="keep", fields=["年龄"], group=["渠道"])
    """

    mode: Literal["exclude", "keep"] = Field("exclude", title="字段筛选方式")
    fields: List[str] = Field(default_factory=list, title="字段集")
    date: str = Field("", title="报告时间字段")
    group: List[str] = Field(default_factory=list, title="报告分组字段")
    amount: str = Field("", title="报告金额字段")
    report_fields: List[str] = Field(default_factory=list, title="其他保留字段（不参与训练）")
    train_roles: List[str] = Field(default_factory=list, title="同时参与训练的报告字段")

    @validator("group", pre=True)
    def accept_group_name(cls, value):
        """兼容单个分组字段名和多个字段名。

        **参数**

        :param value: 需要转换或校验的值。

        **输出结果**

        归一化后的分组字段配置。

        **演示样例**

        .. code-block:: python

            FieldSetParams(group="渠道").group
        """
        return ([value] if value else []) if isinstance(value, str) else value


class Acquisition(DownloadOptions, ConfigModel):
    """记录重取快照所需的文件、内置数据或数据库查询配置。

    **参数**

    :param filename: 输入文件名，用于选择读取器。
    :param builtin: 内置数据集名称。
    :param format: 表格文件格式。
    :param encoding: 读取 CSV 时使用的字符编码。
    :param sheet: Excel 工作表名称或序号。
    :param url: 远程表格地址。
    :param db_type: 数据库驱动类型。
    :param sql: SQL 数据库的取数语句。
    :param query: NoSQL 的 JSON 查询或图数据库的原生取数语句。
    :param required_headers: 刷新时另行提供值的 HTTP 请求头名称。
    :param require_body: 刷新时是否需要重新提供请求体。

    **输出结果**

    返回 Acquisition 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        Acquisition(filename="订单.csv", encoding="utf-8")
    """

    filename: str = ""
    builtin: Literal["hscredit_dataset", "hscredit_full", "germancredit", "iris", "titanic"] = "hscredit_dataset"
    format: Literal["auto", "csv", "xlsx", "parquet"] = "auto"
    encoding: Literal["utf-8-sig", "utf-8", "gb18030"] = "utf-8-sig"
    sheet: str = ""
    url: str = ""
    db_type: str = ""
    sql: str = ""
    query: str = ""
    required_headers: List[str] = Field(default_factory=list)
    require_body: bool = False


class SnapshotParams(ConfigModel):
    """将数据源节点固定到具体的数据集版本。

    **参数**

    :param dataset_id: 数据集标识。
    :param revision: 快照版本。
    :param acquisition: 取数方式附带的文件、链接或查询配置。

    **输出结果**

    返回 SnapshotParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        SnapshotParams(dataset_id="sample", revision=2)
    """

    dataset_id: str = Field("", title="数据集标识")
    revision: int = Field(1, ge=1, title="快照版本")
    acquisition: Acquisition = Field(default_factory=Acquisition)


DATA_SOURCES = {"pandas_frame": "pandas 数据表", "load_pickle": "Pickle 数据表", "load_datasets": "衡枢内置数据集", "download_table": "链接下载", "query_database": "数据库直连", "graph_dataset": "图数据集"}


class TemporalGraphParams(ConfigModel):
    """配置订单到节点或用户图的转换。

    **参数**

    :param features: 数值特征列。
    :param target: 目标列。连接标签表时可直接沿用主标签。
    :param objective: 分类或回归。
    :param time_col: 放款时间列。
    :param cutoff: 全局快照时间。
    :param cutoff_col: 逐笔回溯时间列。
    :param user_col: 用户标识字段。
    :param freq: 计算时间间隔的 pandas 频率。
    :param max_neighbors: 邻居数量上限。
    :param report_fields: 需额外带入报告的目标级字段。

    **输出结果**

    时序图的建图和监督配置。

    **演示样例**

    .. code-block:: python

        TemporalGraphParams(features=["评分"], target="FPD")
    """

    objective: Literal["classification", "regression"] = Field("classification", title="预测任务")
    target: str = Field("", title="目标字段", description="分类标签从 0 连续编号，回归使用连续数值。")
    features: List[str] = Field(default_factory=list, title="节点特征", description="只选回溯时已知的数值字段。")
    user_col: Optional[str] = Field(None, title="用户标识字段", description="留空逐笔预测。选定后每人一图，目标取最后一笔可见订单的标签。")
    time_col: str = Field("放款时间", title="放款时间字段")
    cutoff: Optional[str] = Field(None, title="全局快照时间", description="只保留在此之前放款的订单。留空使用整张表。")
    cutoff_col: Optional[str] = Field(None, title="逐笔回溯时间字段", description="仅连接早于目标放款和回溯时点的历史订单。")
    freq: str = Field("D", title="时间间隔单位", description="按 pandas 频率计算，如 D、6h、W、M。间隔最低为 1，边权为间隔的倒数。")
    max_neighbors: Optional[conint(strict=True, ge=1)] = Field(None, title="最多历史邻居数", description="留空保留全部历史。大表可只连接最近的若干邻居。")
    report_fields: List[str] = Field(default_factory=list, title="附带报告字段", description="按目标订单对齐金额、分群、权重等字段，供报告选用。")


class GraphSplitParams(ConfigModel):
    """一次分层留出，验证与测试目标互斥。

    **参数**

    :param mode: auto 按任务选择，inductive 留出独立图，transductive 共享图结构。
    :param validation_ratio: 验证比例，默认 0.2。
    :param test_ratio: 测试比例，默认 0.2。
    :param seed: 分层抽样种子，默认 42。

    **输出结果**

    固定划分配置。

    **参考引用**

    :func:`~hscredit.web.flow_graph_learning.split_graph`。

    **演示样例**

    .. code-block:: python

        config = GraphSplitParams(seed=42)
    """

    mode: Literal["auto", "inductive", "transductive"] = Field("auto", title="图划分模式")
    validation_ratio: float = Field(0.2, gt=0, lt=1, title="验证比例")
    test_ratio: float = Field(0.2, gt=0, lt=1, title="测试比例")
    seed: int = Field(42, ge=0, le=4294967295, title="划分种子")


class GraphSearchParams(ConfigModel):
    """配置固定验证集上的网格搜索或 Optuna 搜索。

    **参数**

    :param search_method: grid 穷举候选组合，optuna 按指定空间采样。
    :param candidates: 参数名称到候选列表或 Optuna 数值区间的字典。
    :param n_trials: Optuna 试验次数，默认 20，最多 64。
    :param metric: 验证指标，默认分类 log_loss、回归 rmse。

    **输出结果**

    传给图训练节点的选模配置。

    **参考引用**

    :func:`~hscredit.web.flow_graph_learning.graph_search`。

    **演示样例**

    .. code-block:: python

        config = GraphSearchParams(candidates={'hidden_dim': [16, 32]})
    """

    search_method: Literal["grid", "optuna"] = Field("grid", title="搜索方法")
    candidates: Optional[Dict[str, Any]] = Field(None, title="参数搜索空间", description="未填写时按搜索方法选择默认学习率空间。")
    n_trials: Optional[conint(strict=True, ge=1, le=64)] = Field(None, title="Optuna 试验次数")
    metric: Literal["auto", "accuracy", "macro_f1", "f1", "log_loss", "brier", "auc", "ks", "rmse", "mae", "mse", "r2"] = Field("auto", title="验证指标")


class GraphModelParams(ConfigModel):
    """配置由算子名称确定的图分类模型。

    **参数**

    :param params: 传给图模型的构造参数。

    **输出结果**

    图分类算子的可编辑参数，学习器由算子固定。

    **演示样例**

    .. code-block:: python

        GraphModelParams(params={"max_epochs": 12, "hidden_dim": 32})
    """

    params: Dict[str, Any] = Field(default_factory=lambda: {"max_epochs": 12, "hidden_dim": 32}, title="模型参数")


class GraphTrainParams(GraphModelParams):
    """兼容旧画布中通过参数指定学习器的图模型训练节点。

    **参数**

    :param learner: 已注册的图模型名称。
    :param params: 传给该模型的构造参数。

    **输出结果**

    训练节点配置。

    **参考引用**

    :func:`~hscredit.web.flow_graph_learning.train_graph`。

    **演示样例**

    .. code-block:: python

        config = GraphTrainParams(learner='HGT', params={'heads': 2})
    """

    learner: str = Field("GraphSAGE", title="图学习器")


class GraphReportParams(ConfigModel):
    """导出标准模型报告并附上图任务分析。

    **参数**

    :param with_plots: 是否嵌入标准评估图并另存交互图，默认 True。
    :param bins: 分箱数上限。
    :param method: 分箱方法。
    :param report_class: 标准章节使用的正类编号。
    :param include_sample_records: 是否输出部署样例，以及各分区漏判、误报概率最高的各 5 个难样本。
    :param feature_view: 分析原始变量或分类头输入表示。
    :param features: 可选的报告变量列表。
    :param amount: 目标级金额字段。
    :param date: 目标级日期字段。
    :param group: 目标级分组字段。
    :param weight_col: 生成加权指标对照的目标级权重字段。

    **输出结果**

    图报告节点配置。

    **参考引用**

    :func:`~hscredit.web.flow_graph_learning.graph_report`。

    **演示样例**

    .. code-block:: python

        config = GraphReportParams(with_plots=False)
    """

    with_plots: bool = Field(True, title="导出评估图与交互图")
    bins: int = Field(10, ge=2, le=50, title="分箱数上限")
    method: str = Field("quantile", title="报告分箱方法")
    report_class: Optional[int] = Field(None, ge=0, title="报告正类编号")
    include_sample_records: bool = Field(True, title="输出部署样例与难样本")
    feature_view: Literal["auto", "embedding"] = Field("auto", title="图报告变量视图")
    features: Optional[List[str]] = Field(None, title="分析变量（可选）")
    amount: Optional[str] = Field(None, title="目标金额字段")
    date: Optional[str] = Field(None, title="目标日期字段")
    group: Optional[str] = Field(None, title="目标分组字段")
    weight_col: Optional[str] = Field(None, title="加权指标对照字段")


class SplitParams(ConfigModel):
    """描述历史建模样本的随机留出或时间外切分。

    **参数**

    :param method: 验证方式。
    :param test_ratio: 留出比例。
    :param time_col: 时间字段。
    :param cutoff: 时间外起始日期。
    :param seed: 随机种子。

    **输出结果**

    返回 SplitParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        SplitParams(test_ratio=0.25, seed=42)
    """

    method: Literal["random", "oot"] = Field("random", title="验证方式")
    test_ratio: float = Field(0.25, ge=0.05, le=0.8, title="留出比例")
    time_col: str = Field("", title="时间字段")
    cutoff: str = Field("", title="时间外起始日期")
    seed: int = Field(42, ge=0, le=2147483647, title="随机种子")


class NullParams(ConfigModel):
    """配置旧缺失率流水线节点的剔除阈值。

    **参数**

    :param threshold: 缺失率上限。

    **输出结果**

    返回 NullParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        NullParams(threshold=0.9)
    """

    threshold: float = Field(0.95, ge=0, le=1, title="缺失率上限")


class OutputPart(SplitPart):
    """为一份输出分区绑定稳定端口、显示名和分配规则。

    **参数**

    :param name: 结果名称或稳定的步骤标识。
    :param ratio: 分配给该分区的比例。
    :param id: 保存或连接时使用的稳定标识。
    :param condition: 当前分支的字段条件树。

    **输出结果**

    返回 OutputPart 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        OutputPart(id="holdout", name="评估集", ratio=0.3)
    """

    id: str = Field(min_length=1, max_length=60)
    condition: Optional[Dict[str, Any]] = None


class PartitionFields(ConfigModel):
    """保存多份输出分区的名称、顺序及比例。

    **参数**

    :param parts: 输出数据集。

    **输出结果**

    返回 PartitionFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        PartitionFields()
    """

    parts: List[OutputPart] = Field(default_factory=lambda: [OutputPart(**part) for part in ops.default_flow_parts()], min_items=2, max_items=10, title="输出数据集")


class RandomFields(PartitionFields):
    """配置随机划分的分区及可复现种子。

    **参数**

    :param parts: 输出数据集。
    :param seed: 随机种子。

    **输出结果**

    返回 RandomFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        RandomFields(seed=7)
    """

    seed: int = Field(42, ge=0, le=2147483647, title="随机种子")


class StratifiedFields(RandomFields):
    """将训练与评估分区按指定标签分层抽样。

    **参数**

    :param parts: 输出数据集。
    :param seed: 随机种子。
    :param stratify: 分层字段。

    **输出结果**

    返回 StratifiedFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        StratifiedFields(stratify="坏样本")
    """

    stratify: str = Field("", title="分层字段")


class GroupFields(RandomFields):
    """指定同一实体不能跨区的分组切分方式。

    **参数**

    :param parts: 输出数据集。
    :param seed: 随机种子。
    :param group_col: 分组字段。

    **输出结果**

    返回 GroupFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        GroupFields(group_col="客户编号")
    """

    group_col: str = Field("", title="分组字段")


class DateFields(PartitionFields):
    """配置时间切分共同使用的日期字段与间隔。

    **参数**

    :param parts: 输出数据集。
    :param time_col: 时间字段。
    :param gap: 间隔行数。

    **输出结果**

    返回 DateFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        DateFields(time_col="申请日期", gap=2)
    """

    time_col: str = Field("", title="时间字段")
    gap: int = Field(0, ge=0, le=2000000, title="间隔行数")


class TimeFields(DateFields):
    """按时间顺序的比例或显式日期边界分区。

    **参数**

    :param parts: 输出数据集。
    :param time_col: 时间字段。
    :param gap: 间隔行数。
    :param time_mode: 时间划分方式。
    :param cutoffs: 时间边界。

    **输出结果**

    返回 TimeFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        TimeFields(time_col="日期", time_mode="cutoff", cutoffs=["2025-05-01"])
    """

    time_mode: Literal["ratio", "cutoff"] = Field("ratio", title="时间划分方式")
    cutoffs: List[str] = Field(default_factory=list, max_items=9, title="时间边界")


class OotFields(DateFields):
    """划定时间外评估窗口并保留开发分区。

    **参数**

    :param parts: 输出数据集。
    :param time_col: 时间字段。
    :param gap: 间隔行数。
    :param oot_start: 时间外起始日期。
    :param oot_end: 时间外结束日期（可选）。

    **输出结果**

    返回 OotFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        OotFields(time_col="日期", oot_start="2025-06-01")
    """

    oot_start: str = Field("", title="时间外起始日期")
    oot_end: str = Field("", title="时间外结束日期（可选）")


class DatasetSplitParams(StratifiedFields, GroupFields, TimeFields, OotFields):
    """兼容旧图中通过 method 选择算法的拆分节点。

    **参数**

    :param parts: 输出数据集。
    :param time_col: 时间字段。
    :param gap: 间隔行数。
    :param oot_start: 时间外起始日期。
    :param oot_end: 时间外结束日期（可选）。
    :param time_mode: 时间划分方式。
    :param cutoffs: 时间边界。
    :param seed: 随机种子。
    :param group_col: 分组字段。
    :param stratify: 分层字段。
    :param method: 拆分方法。

    **输出结果**

    返回 DatasetSplitParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        DatasetSplitParams(method="group", group_col="客户编号")
    """

    method: Literal["random", "time", "group", "oot", "condition"] = Field("random", title="拆分方法")


SPLITTERS = {
    "split_random": ("随机拆分", "random", RandomFields),
    "split_stratified": ("分层抽样", "stratified", StratifiedFields),
    "split_time": ("时间拆分", "time", TimeFields),
    "split_group": ("分组拆分", "group", GroupFields),
    "split_oot": ("时间外拆分（OOT）", "oot", OotFields),
    "split_condition": ("条件拆分", "condition", PartitionFields),
}


class ConcatParams(ConfigModel):
    """定义纵向拼接时参与输出的列集合。

    **参数**

    :param join: 字段对齐方式。

    **输出结果**

    返回 ConcatParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        ConcatParams(join="inner")
    """

    join: Literal["inner", "left", "right", "outer"] = Field("outer", title="字段对齐方式")


class MergeParams(ConfigModel):
    """定义横向拼接的行匹配、键与后缀。

    **参数**

    :param how: 关联方式（how）。
    :param on: 同名关联键（on）。
    :param left_on: 左表关联键（left_on）。
    :param right_on: 右表关联键（right_on）。
    :param suffixes: 左右重名字段后缀。

    **输出结果**

    返回 MergeParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        MergeParams(how="left", on=["客户编号"])
    """

    how: Literal["inner", "left", "right", "outer"] = Field("inner", title="关联方式（how）")
    on: List[str] = Field(default_factory=list, title="同名关联键（on）")
    left_on: List[str] = Field(default_factory=list, title="左表关联键（left_on）")
    right_on: List[str] = Field(default_factory=list, title="右表关联键（right_on）")
    suffixes: Tuple[str, str] = Field(("_x", "_y"), title="左右重名字段后缀")

    @validator("on", "left_on", "right_on", pre=True)
    def normalize_keys(cls, keys):
        """把单列关联键转为列表，使左右键按位置配对。

        **参数**

        :param keys: 单个关联键或有序关联键列表。

        **输出结果**

        关联键列表。

        **演示样例**

        .. code-block:: python

            MergeParams(on="客户编号").on
        """
        return [keys] if isinstance(keys, str) else keys


class IVParams(ConfigModel):
    """配置旧 IV 筛选步骤的信息价值阈值。

    **参数**

    :param threshold: 最小 IV。

    **输出结果**

    返回 IVParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        IVParams(threshold=0.02)
    """

    threshold: float = Field(0.02, ge=0, title="最小 IV")


class SelectorParams(ConfigModel):
    """描述监督或无监督筛选的候选字段与构造参数。

    **参数**

    :param target: 目标字段。
    :param features: 候选字段（留空使用全部非目标字段）。
    :param options: 筛选参数。

    **输出结果**

    返回 SelectorParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        SelectorParams(features=["年龄"], options={"threshold":0.05})
    """

    target: str = Field("", title="目标字段")
    features: List[str] = Field(default_factory=list, title="候选字段（留空使用全部非目标字段）")
    options: Dict[str, Any] = Field(default_factory=dict, title="筛选参数")


class BinParams(ConfigModel):
    """配置旧通用分箱节点的算法与最大箱数。

    **参数**

    :param method: 分箱方法。
    :param max_bins: 最大箱数。

    **输出结果**

    返回 BinParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        BinParams(method="quantile", max_bins=4)
    """

    method: Literal["quantile", "uniform", "tree"] = Field("quantile", title="分箱方法")
    max_bins: int = Field(5, ge=2, le=50, title="最大箱数")


class EstimatorParams(ConfigModel):
    """将模型构造、训练参数与随机种子分别保存。

    **参数**

    :param params: 模型构造参数。
    :param fit_params: 模型训练参数（fit）。
    :param seed: 随机种子。

    **输出结果**

    返回 EstimatorParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        EstimatorParams(params={"C":0.5}, seed=42)
    """

    params: Dict[str, Any] = Field(default_factory=dict, title="模型构造参数")
    fit_params: Dict[str, Any] = Field(default_factory=dict, title="模型训练参数（fit）")
    seed: int = Field(42, ge=0, le=2147483647, title="随机种子")


class SearchParams(ConfigModel):
    """定义搜索空间、采样器、评分指标与折内验证方案。

    **参数**

    :param search_space: 超参数搜索空间。
    :param sampler: 采样方法。
    :param sampler_kwargs: 采样器构造参数。
    :param hub_package: OptunaHub 包路径。
    :param hub_class: 采样器类名。
    :param n_trials: 试验次数。
    :param cv: 验证方式。
    :param validation_fraction: 验证集比例。
    :param metric: 选模指标。
    :param metric_params: 指标参数。
    :param metric_code: 自定义指标函数。
    :param metric_direction: 自定义指标优化方向。

    **输出结果**

    返回 SearchParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        SearchParams(search_space={"C":[0.1,1.0]}, cv=3)
    """

    search_space: Dict[str, Any] = Field(default_factory=dict, title="超参数搜索空间")
    sampler: str = Field("tpe", title="采样方法")
    sampler_kwargs: Dict[str, Any] = Field(default_factory=dict, title="采样器构造参数")
    hub_package: str = Field("samplers/auto_sampler", title="OptunaHub 包路径")
    hub_class: str = Field("AutoSampler", title="采样器类名")
    n_trials: int = Field(10, ge=1, title="试验次数")
    cv: Optional[int] = Field(3, ge=2, title="验证方式")
    validation_fraction: float = Field(0.2, gt=0, lt=1, title="验证集比例")
    metric: str = Field("auto", title="选模指标")
    metric_params: Dict[str, Any] = Field(default_factory=dict, title="指标参数")
    metric_code: str = Field(ops.DEFAULT_METRIC_CODE, max_length=32000, title="自定义指标函数")
    metric_direction: Literal["minimize", "maximize"] = Field("minimize", title="自定义指标优化方向")


class ModelParams(EstimatorParams):
    """记录旧分类模型节点的注册名及训练设置。

    **参数**

    :param params: 模型构造参数。
    :param fit_params: 模型训练参数（fit）。
    :param seed: 随机种子。
    :param model: 训练模型。

    **输出结果**

    返回 ModelParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        ModelParams(model="logistic", params={"C":1.0})
    """

    model: str = Field("logistic", title="训练模型")


class RegressionFields(EstimatorParams):
    """配置连续目标与回归输入字段，允许继承上游标签。

    **参数**

    :param params: 模型构造参数。
    :param fit_params: 模型训练参数（fit）。
    :param seed: 随机种子。
    :param target: 连续目标字段。
    :param features: 输入特征。

    **输出结果**

    返回 RegressionFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        RegressionFields(features=["年龄"])
    """

    target: str = Field("", title="连续目标字段")
    features: List[str] = Field(default_factory=list, title="输入特征")


class PretrainingFields(ConfigModel):
    """配置独立无标签数据上的预训练阶段。

    **参数**

    :param pretrain_epochs: 预训练轮数。
    :param pretraining_ratio: 预训练遮盖比例。
    :param pretrain_params: 其他预训练参数（pretrain）。

    **输出结果**

    返回 PretrainingFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        PretrainingFields(pretrain_epochs=3)
    """

    pretrain_epochs: int = Field(10, ge=1, le=1000, title="预训练轮数")
    pretraining_ratio: float = Field(0.5, gt=0, le=1, title="预训练遮盖比例")
    pretrain_params: Dict[str, Any] = Field(default_factory=dict, title="其他预训练参数（pretrain）")


class SemiClassificationFields(PretrainingFields, EstimatorParams):
    """把预训练选项与分类训练配置绑定到同一模型节点。

    **参数**

    :param params: 模型构造参数。
    :param fit_params: 模型训练参数（fit）。
    :param seed: 随机种子。
    :param pretrain_epochs: 预训练轮数。
    :param pretraining_ratio: 预训练遮盖比例。
    :param pretrain_params: 其他预训练参数（pretrain）。

    **输出结果**

    返回 SemiClassificationFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        SemiClassificationFields(pretrain_epochs=3, fit_params={})
    """

    pass


class SemiRegressionFields(PretrainingFields, RegressionFields):
    """把预训练选项与回归训练配置绑定到同一模型节点。

    **参数**

    :param params: 模型构造参数。
    :param fit_params: 模型训练参数（fit）。
    :param seed: 随机种子。
    :param target: 连续目标字段。
    :param features: 输入特征。
    :param pretrain_epochs: 预训练轮数。
    :param pretraining_ratio: 预训练遮盖比例。
    :param pretrain_params: 其他预训练参数（pretrain）。

    **输出结果**

    返回 SemiRegressionFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        SemiRegressionFields(pretrain_epochs=3, features=["年龄"])
    """

    pass


class RegressionParams(ModelParams):
    """保存历史回归模型及显式目标和特征。

    **参数**

    :param params: 模型构造参数。
    :param fit_params: 模型训练参数（fit）。
    :param seed: 随机种子。
    :param model: 回归模型。
    :param target: 连续目标字段。
    :param features: 输入特征。

    **输出结果**

    返回 RegressionParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        RegressionParams(model="resnet", target="金额", features=["年龄"])
    """

    model: Literal["resnet", "fttransformer", "tabm", "tabnet", "tabpfn"] = Field("resnet", title="回归模型")
    target: str = Field("", title="连续目标字段")
    features: List[str] = Field(default_factory=list, title="输入特征")


class DeriveParams(ConfigModel):
    """为表达式结果指定新字段名。

    **参数**

    :param field_name: 新增字段名。
    :param expression: 衍生表达式。

    **输出结果**

    返回 DeriveParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        DeriveParams(field_name="金额平方", expression="loan_amt * loan_amt")
    """

    field_name: str = Field("衍生特征", min_length=1, max_length=150, title="新增字段名")
    expression: str = Field("", max_length=10000, title="衍生表达式")


class CalibrationParams(ConfigModel):
    """配置旧校准节点采用的概率映射与正类。

    **参数**

    :param method: 校准方法。
    :param positive_label: 校准集正类取值。

    **输出结果**

    返回 CalibrationParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        CalibrationParams(method="platt", positive_label=1)
    """

    method: Literal["platt", "isotonic", "beta", "histogram"] = Field("platt", title="校准方法")
    positive_label: Any = Field(1, title="校准集正类取值")


class WoeParams(ConfigModel):
    """配置旧版 WOE 节点的平滑强度。

    **参数**

    :param regularization: 平滑系数。

    **输出结果**

    返回 WoeParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        WoeParams(regularization=1.0)
    """

    regularization: float = Field(1.0, gt=0, title="平滑系数")


class MineParams(BinParams):
    """设置分箱、规则命中量及提升度门槛。

    **参数**

    :param method: 规则分箱方法。
    :param max_bins: 最大箱数。
    :param options: 规则挖掘参数。
    :param min_lift: 最小 LIFT。
    :param min_samples: 最小命中数。
    :param top_n: 保留规则数。

    **输出结果**

    返回 MineParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        MineParams(top_n=5, min_lift=1.1)
    """

    method: str = Field("quantile", title="规则分箱方法")
    options: Dict[str, Any] = Field(default_factory=dict, title="规则挖掘参数")
    min_lift: float = Field(1.0, ge=0, title="最小 LIFT")
    min_samples: int = Field(10, ge=1, title="最小命中数")
    top_n: int = Field(5, ge=1, le=100, title="保留规则数")


class StrategyParams(ConfigModel):
    """描述候选规则组的名称、组合逻辑及业务说明。

    **参数**

    :param logic: 组合逻辑。
    :param name: 规则集名称。
    :param description: 规则集说明。

    **输出结果**

    返回 StrategyParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        StrategyParams(logic="or", name="准入策略")
    """

    logic: Literal["or", "and"] = Field("or", title="组合逻辑")
    name: str = Field("组合策略", min_length=1, max_length=100, title="规则集名称")
    description: str = Field("", title="规则集说明")


class RuleParams(ConfigModel):
    """描述单条业务规则的显示名与可校验表达式。

    **参数**

    :param name: 规则名称。
    :param description: 规则说明。
    :param expression: 规则表达式。

    **输出结果**

    返回 RuleParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        RuleParams(name="年龄规则", expression="age_year < 25")
    """

    name: str = Field("业务规则", min_length=1, max_length=100, title="规则名称")
    description: str = Field("", title="规则说明")
    expression: str = Field("", max_length=20000, title="规则表达式")


class ScoreParams(ConfigModel):
    """为历史概率转分数节点定义评分刻度。

    **参数**

    :param base_score: 基准分。
    :param pdo: 赔率翻倍分差。

    **输出结果**

    返回 ScoreParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        ScoreParams(base_score=600, pdo=20)
    """

    base_score: int = Field(600, title="基准分")
    pdo: float = Field(20, gt=0, title="赔率翻倍分差")


class ReportParams(ConfigModel):
    """配置分类或规则评估的分箱展示方式。

    **参数**

    :param bins: 报告分箱数。
    :param method: 报告分箱方法。

    **输出结果**

    返回 ReportParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        ReportParams(bins=5)
    """

    bins: int = Field(5, ge=2, le=50, title="报告分箱数")
    method: str = Field("quantile", title="报告分箱方法")


class RegressionReportParams(ConfigModel):
    """声明回归工作簿需要输出的误差指标。

    **参数**

    :param metrics: 回归评估指标。

    **输出结果**

    返回 RegressionReportParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        RegressionReportParams(metrics=["MAE","RMSE"])
    """

    metrics: List[Literal["MAE", "MSE", "RMSE", "R²"]] = Field(default_factory=lambda: ["MAE", "MSE", "RMSE", "R²"], min_items=1, title="回归评估指标")


class AlgorithmOptions(ConfigModel):
    """保存具体原生算法可选的构造参数。

    **参数**

    :param options: 构造参数。

    **输出结果**

    返回 AlgorithmOptions 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        AlgorithmOptions(options={})
    """

    options: Dict[str, Any] = Field(default_factory=dict, title="构造参数")


class EncoderFields(AlgorithmOptions):
    """为具体编码器选择处理列及底层选项。

    **参数**

    :param options: 构造参数。
    :param features: 编码字段（可选）。

    **输出结果**

    返回 EncoderFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        EncoderFields(features=["渠道"])
    """

    features: List[str] = Field(default_factory=list, title="编码字段（可选）")


class BinningFields(AlgorithmOptions):
    """为已确定方法的分箱节点设置箱数上限。

    **参数**

    :param options: 构造参数。
    :param max_bins: 最大箱数。

    **输出结果**

    返回 BinningFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        BinningFields(max_bins=4)
    """

    max_bins: int = Field(5, ge=2, le=50, title="最大箱数")


class CalibrationFields(AlgorithmOptions):
    """记录具体概率校准器的扩展参数与历史正类口径。

    **参数**

    :param options: 构造参数。
    :param positive_label: 校准集正类取值。

    **输出结果**

    返回 CalibrationFields 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        CalibrationFields(options={})
    """

    positive_label: Any = Field(1, title="校准集正类取值")


# 算子的输入输出类型同时供后端校验和画布连线使用。
class ExplorationParams(ConfigModel):
    """变量探索设置。

    **参数**

    features 指定一至三个字段，bins 与 freq 控制分布。

    **输出结果**

    经过校验的节点配置。

    **演示样例**

    .. code-block:: python

        ExplorationParams()"""

    features: List[str] = Field(default_factory=list, max_items=3, title="探索字段（至多三项）")
    group_col: str = Field("", title="图表分组字段（可选）")
    bins: int = Field(10, ge=2, le=100, title="分布格数")
    freq: Literal["D", "W", "M"] = Field("M", title="日期频率")


class FeatureReportParams(ConfigModel):
    """多份数据和客群的报告设置。

    **参数**

    features、group_col、分箱和图表配置在每份样本独立应用。

    **输出结果**

    经过校验的节点配置。

    **演示样例**

    .. code-block:: python

        FeatureReportParams()"""

    group_col: str = Field("", title="按客群分别分析（可选）")
    features: List[str] = Field(default_factory=list, title="分析特征（留空沿用上游字段集）")
    bins: int = Field(5, ge=2, le=100, title="最大分箱数")
    min_n_bins: int = Field(1, ge=1, le=100, title="最少分箱数")
    min_bin_size: float = Field(1, ge=0.000001, le=1000000, title="每箱最少样本（小于 1 时按比例）")
    method: str = Field("quantile", title="分箱方法")
    pictures: List[Literal["bin", "ks", "hist"]] = Field(default_factory=lambda: ["bin", "ks"], title="报告图表")
    corr: bool = Field(False, title="相关性分析")
    margins: bool = Field(False, title="合计行")
    dropna: bool = Field(False, title="剔除特征缺失样本")
    long_format: bool = Field(False, title="长表输出")
    freq: Literal["D", "W", "M", "Q"] = Field("M", title="日期频率")


class TreeMiningParams(ConfigModel):
    """手工树拟合和有效规则筛选设置。

    **参数**

    mode 选择树类型，tree_edits 按序应用，min_lift 与 top_n 筛选规则。

    **输出结果**

    经过校验的节点配置。

    **演示样例**

    .. code-block:: python

        TreeMiningParams()"""

    mode: Literal["binary", "multiway"] = Field("binary", title="树类型")
    max_depth: int = Field(3, ge=1, le=20, title="最大树深")
    min_samples_leaf: int = Field(20, ge=1, title="叶节点最少样本数")
    min_lift: float = Field(1, ge=0, title="有效规则最小训练 LIFT")
    top_n: int = Field(5, ge=1, title="最多保留有效规则数")
    tree_edits: List[Dict[str, Any]] = Field(default_factory=list, title="手工分裂与剪枝")
    seed: int = Field(42, title="随机种子")


# 每个集合端口只接收所声明的类型；同一端口中的连线各自保留顺序。
REPORT_INPUTS = {
    "feature_batch_report": {"sample": ("分析样本", ["frame"])},
    "comparison_report": {"model": ("评估对象", ["artifact", "rules"]), "sample": ("评估样本", ["frame"])},
}
PREDICTION_REPORTS = {"evaluate_report", "regression_report"}
COLLECTION_INPUTS = {
    **REPORT_INPUTS,
    "combine_rules": {"group": ("候选规则组", ["rules"])},
    **{op: {"sample": ("追加评估样本", ["frame"])} for op in PREDICTION_REPORTS},
}

BUSINESS_OPERATORS = {
    "exploration_report": ("变量探索", "分析报告", ("frame",), "report", ExplorationParams),
    "feature_batch_report": ("三方变量评估", "分析报告", ("frame",), "report", FeatureReportParams),
    "comparison_report": ("跨样本多标签对比", "分析报告", ("frame", "artifact", "rules"), "report", ConfigModel),
    "mine_tree_rules": ("手工树规则挖掘", "数据挖掘", ("frame", "samples"), "rules", TreeMiningParams),
}

OPERATORS = {
    **{key: (label, "数据获取", (), "frame", SnapshotParams) for key, label in DATA_SOURCES.items()},
    "split_dataset": ("数据集拆分", "样本划分", ("frame",), "partitions", DatasetSplitParams),
    **{key: (label, "样本划分", ("frame", "data"), "partitions", schema) for key, (label, _, schema) in SPLITTERS.items()},
    "split_samples": ("样本划分", "样本划分", ("data",), "samples", SplitParams),
    "merge_frames": ("横向拼接", "数据合并", ("frame",), "frame", MergeParams),
    "concat_frames": ("纵向拼接", "数据合并", ("frame",), "frame", ConcatParams),
    "read_source": ("数据集字段", "特征工程", ("frame",), "data", SourceParams),
    "define_labels": ("应用标签（旧版）", "特征工程", ("frame",), "frame", LabelParams),
    "label_definition": ("标签定义", "特征工程", ("frame",), "label_config", LabelLogicParams),
    "field_set": ("字段集筛选", "特征工程", ("frame", "samples", "regression_samples", "split_pair"), "frame", FieldSetParams),
    "pair_samples": ("绑定训练与评估集", "特征工程", ("frame",), "samples", PairParams),
    "derive_feature": ("表达式衍生特征", "特征工程", ("frame",), "frame", DeriveParams),
    "mine_rules": ("单特征规则挖掘", "数据挖掘", ("samples",), "rules", MineParams),
    "null_filter": ("流水线缺失率筛选", "特征筛选", ("samples", "pipeline"), "pipeline", NullParams),
    "iv_filter": ("流水线 IV 筛选", "特征筛选", ("samples", "pipeline"), "pipeline", IVParams),
    **{key: (getattr(cls, "method_name", None) or "组合特征筛选", "特征筛选", ("frame", "samples", "pipeline"), "selected", SelectorParams) for key, cls in selection.SELECTORS.items()},
    "apply_selection": ("应用筛选结果", "特征筛选", ("fitted", "frame"), "frame", ConfigModel),
    "woe_encode": ("WOE 编码", "编码器", ("samples", "pipeline"), "pipeline", WoeParams),
    "bin_features": ("最优分箱", "分箱器", ("samples", "pipeline"), "pipeline", BinParams),
    "configure_search": ("超参数搜索", "模型调参", (), "tuning", SearchParams),
    "train_model": ("分类模型训练", "分类模型", ("samples", "pipeline"), "artifact", ModelParams),
    "train_regression": ("回归模型训练", "回归模型", ("frame",), "regression_artifact", RegressionParams),
    "calibrate_model": ("二分类概率校准", "概率校准", ("artifact", "frame"), "artifact", CalibrationParams),
    "score_model": ("概率转评分", "评分转换", ("artifact",), "artifact", ScoreParams),
    "define_rule": ("业务规则", "规则", ("samples",), "rules", RuleParams),
    "combine_rules": ("规则集策略", "规则", ("rules",), "artifact", StrategyParams),
    "evaluate_report": ("分类与规则评估", "分析报告", ("artifact", "frame"), "report", ReportParams),
    "regression_report": ("回归评估", "分析报告", ("regression_artifact", "frame"), "report", RegressionReportParams),
}

OPERATORS.update(BUSINESS_OPERATORS)
OPERATORS.update(
    {
        "graph_dataset": ("图数据集", "数据获取", (), "graph_data", SnapshotParams),
        "temporal_graph": ("表格转时序图", "特征工程", ("frame",), "graph_data", TemporalGraphParams),
        "split_graph": ("图目标划分", "样本划分", ("graph_data",), "graph_split", GraphSplitParams),
        "graph_search": ("图超参数搜索", "模型调参", (), "graph_search", GraphSearchParams),
        "train_graph": ("图模型训练", "分类模型", ("graph_split", "graph_search"), "graph_model", GraphTrainParams),
        "graph_report": ("图模型报告", "分析报告", ("graph_model",), "report", GraphReportParams),
    }
)
ALGORITHMS = algorithm_catalog()
ALGORITHM_SCHEMAS = {"train_model": EstimatorParams, "train_regression": RegressionFields, "train_graph": GraphModelParams, "encode_features": EncoderFields, "bin_features": BinningFields, "calibrate_model": CalibrationFields, "score_model": AlgorithmOptions}
LEGACY_OPERATORS = {"train_model", "train_regression", "train_graph", "bin_features", "calibrate_model", "score_model", "woe_encode", "split_dataset", "split_samples", "null_filter", "iv_filter", "read_source", "pair_samples", "define_labels"}
SEMI_INPUTS = {}
for key, algorithm in ALGORITHMS.items():
    template = "woe_encode" if algorithm.family == "encode_features" else algorithm.family
    _, group, inputs, output, _ = OPERATORS[template]
    schema = ALGORITHM_SCHEMAS[algorithm.family]
    if algorithm.subgroup == "半监督学习":
        if algorithm.family == "train_model":
            ports = [("samples", "有标签训练与评估样本", inputs)]
            schema = SemiClassificationFields
        else:
            ports = [("train", "有标签训练集", inputs), ("test", "独立评估集", inputs)]
            schema = SemiRegressionFields
        ports.append(("unlabeled", "无标签预训练集", ("frame",)))
        SEMI_INPUTS[key] = {port: dict(id=port, label=label, binding=port, types=kinds) for port, label, kinds in ports}
        inputs = tuple(dict.fromkeys(kind for _, _, kinds in ports for kind in kinds))
    OPERATORS[key] = (algorithm.label, group, inputs, output, schema)


def operator_family(key):
    """查找稳定节点标识对应的执行族。

    **参数**

    :param key: 已注册的算子、模型或数据集标识。

    **输出结果**

    拆分、估计器或原算子标识。

    **演示样例**

    .. code-block:: python

        operator_family("QuantileBinning")
    """
    if key in SPLITTERS:
        return "split_dataset"
    return ALGORITHMS[key].family if key in ALGORITHMS else key


MODEL_PORTS = {}
for key, (label, group, inputs, output, schema) in list(OPERATORS.items()):
    family = operator_family(key)
    if family == "train_graph":
        MODEL_PORTS[key] = {
            "in": dict(id="in", label="固定图划分", binding="samples", types=["graph_split"]),
            "tuning": dict(id="tuning", label="验证搜索（可选）", binding="tuning", types=["graph_search"]),
        }
        continue
    if family not in {"train_model", "train_regression"}:
        continue
    if key in SEMI_INPUTS:
        ports = dict(SEMI_INPUTS[key])
    elif family == "train_regression":
        ports = {p: dict(id=p, label=name, binding=p, types=["frame"]) for p, name in [("train", "训练集"), ("test", "评估集")]}
    else:
        ports = {"in": dict(id="in", label="训练与评估样本", binding="samples", types=inputs)}
    if family == "train_regression":
        ports["train"] = {**ports["train"], "label": "训练集 / 回归建模样本", "types": ["frame", "regression_samples", "split_pair"]}
        inputs = (*inputs, "regression_samples")
    else:
        entry_port = "samples" if key in SEMI_INPUTS else "in"
        ports = {entry_port: {**ports[entry_port], "label": "训练集 / 分类建模样本", "types": [*ports[entry_port]["types"], "split_pair", "frame"]}, "test": dict(id="test", label="独立评估集（分表时）", binding="test", types=["frame"]), **{p: v for p, v in ports.items() if p != entry_port}}
        inputs = tuple(dict.fromkeys((*inputs, "frame")))
    ports["tuning"] = dict(id="tuning", label="搜索配置（可选）", binding="tuning", types=["tuning"])
    ports["labels"] = dict(id="labels", label="标签定义（可选）", binding="labels", types=["label_config"])
    MODEL_PORTS[key] = ports
    OPERATORS[key] = (label, group, (*inputs, "tuning", "label_config", "split_pair"), output, schema)

for key in [*SPLITTERS, "field_set"]:
    label, group, inputs, output, schema = OPERATORS[key]
    OPERATORS[key] = (label, group, (*inputs, "label_config"), output, schema)


class CustomParams(ConfigModel):
    r"""保存用户在任务中显式执行的 Python 函数体。

    **参数**

    :param code: Python 函数。

    **输出结果**

    返回 CustomParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        CustomParams(code="def run():\n    return {}")
    """

    code: str = Field("", max_length=32000, title="Python 函数")


class CustomFrameParams(CustomParams):
    """为用户函数声明可供下游使用的输出列。

    **参数**

    :param code: Python 函数。
    :param output_columns: 输出字段。

    **输出结果**

    返回 CustomFrameParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        CustomFrameParams(output_columns=["年龄","年龄平方"])
    """

    output_columns: List[str] = Field(default_factory=list, title="输出字段")


class CustomSourceParams(CustomFrameParams):
    """为自定义取数提供固定输入快照和输出结构。

    **参数**

    :param code: Python 函数。
    :param output_columns: 输出字段。
    :param dataset_id: 输入快照。
    :param revision: 快照版本。

    **输出结果**

    返回 CustomSourceParams 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        CustomSourceParams(dataset_id="sample", revision=1)
    """

    dataset_id: str = Field("", title="输入快照")
    revision: int = Field(1, ge=1, title="快照版本")


for key, contract in custom.CONTRACTS.items():
    kinds = tuple(dict.fromkeys(kind for port in contract.inputs for kind in port.types))
    out = "partitions" if len(contract.outputs) > 1 else contract.outputs[0].types[0]
    OPERATORS[key] = ("自定义" + contract.category, contract.category, kinds, out, CustomSourceParams if key == "custom_source" else CustomFrameParams if out in {"frame", "partitions"} else CustomParams)

FRAME_TERMINALS = {"split_dataset", *SPLITTERS, "merge_frames", "concat_frames", "apply_selection", "derive_feature", "define_labels", "field_set"} | {key for key in custom.CONTRACTS if OPERATORS[key][3] in {"frame", "partitions"}}
REPORTS = PREDICTION_REPORTS | set(REPORT_INPUTS) | {"exploration_report", "graph_report"}
PARTITION_OUTPUTS = {key for key, spec in OPERATORS.items() if spec[3] == "partitions"}


class FlowNode(ConfigModel):
    """保存算子身份、参数、画布坐标和尺寸。

    **参数**

    :param id: 保存或连接时使用的稳定标识。
    :param op: 画布节点的注册算子标识。
    :param title: 画布上显示的名称。
    :param rule_inputs: 规则组合输入端口个数。
    :param params: 按 op 对应参数模型校验的节点设置。
    :param x: 左侧画布坐标。
    :param y: 顶部画布坐标。
    :param width: 画布坐标系中的宽度。
    :param height: 画布坐标系中的高度。

    **输出结果**

    返回 FlowNode 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        FlowNode(id="read", op="pandas_frame", x=100, y=80)
    """

    id: str = Field(min_length=1, max_length=80)
    op: str
    title: str = Field("", max_length=80)
    rule_inputs: int = Field(1, ge=1, le=160)
    params: Dict[str, Any] = Field(default_factory=dict)
    x: float = Field(ge=-1000000, le=1000000)
    y: float = Field(ge=-1000000, le=1000000)
    width: float = Field(200, ge=144, le=2000)
    height: float = Field(96, ge=80, le=2000)


class FlowEdge(ConfigModel):
    """连接一个具名输出端口与下游输入端口。

    **参数**

    :param source: 上游节点标识。
    :param target: 下游节点标识。
    :param source_port: 上游输出端口标识。
    :param target_port: 下游输入端口标识。
    :param input_order: 集合端口内的输入序号；省略时按接线顺序追加。

    **输出结果**

    返回 FlowEdge 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        FlowEdge(source="split", source_port="train", target="join", target_port="left")
    """

    source: str
    target: str
    source_port: str = "out"
    target_port: str = "in"
    input_order: Optional[conint(strict=True, ge=1, le=2147483647)] = None


class CanvasGroup(ConfigModel):
    """保存组框和直接成员关系，成员也可为子组。

    **参数**

    :param id: 保存或连接时使用的稳定标识。
    :param title: 画布上显示的名称。
    :param x: 左侧画布坐标。
    :param y: 顶部画布坐标。
    :param width: 画布坐标系中的宽度。
    :param height: 画布坐标系中的高度。
    :param children: 组内直属节点或子组标识。

    **输出结果**

    返回 CanvasGroup 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        CanvasGroup(id="g", title="准备数据", children=["read"], x=100, y=80, width=240, height=160)
    """

    id: str = Field(min_length=1, max_length=80)
    title: str = Field("分组", max_length=80)
    x: float
    y: float
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    children: List[str] = Field(default_factory=list, max_items=100)


class FlowGraph(ConfigModel):
    """保存流程版本、布局方向、业务节点、连线和组框。

    **参数**

    :param version: 画布图协议版本。
    :param direction: LR 从左到右，TB 从上到下。
    :param nodes: 按标识区分的流程节点。
    :param edges: 连接具名输入和输出端口的有向边。
    :param groups: 组框及其成员关系。

    **输出结果**

    返回 FlowGraph 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        FlowGraph(version=2, nodes=[], edges=[])
    """

    version: Literal[1, 2] = 1
    direction: Literal["LR", "TB"] = "LR"
    nodes: List[FlowNode] = Field(default_factory=list, max_items=80)
    edges: List[FlowEdge] = Field(default_factory=list, max_items=160)
    groups: List[CanvasGroup] = Field(default_factory=list, max_items=80)


class FlowPreview(ConfigModel):
    """描述待校验的画布及任务绑定的快照。

    **参数**

    :param dataset_id: 已登记数据集的内部标识。
    :param dataset_revision: 数据集的固定版本号。
    :param flow_graph: 包含节点和有向连线的画布图。

    **输出结果**

    返回 FlowPreview 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        FlowPreview(dataset_id="sample", dataset_revision=1, flow_graph=graph)
    """

    dataset_id: str
    dataset_revision: int = Field(ge=1)
    flow_graph: FlowGraph


def implementation_api(key):
    """解析画布节点实际使用的计算入口，供属性面板和离线手册查询。

    **参数**

    :param key: 算子目录中的节点标识。

    **输出结果**

    Python 导入路径元组。仅做端口编排或使用自定义代码的节点返回空元组。

    **演示样例**

    .. code-block:: python

        implementation_api("QuantileBinning")
        # ("hscredit.core.binning.OptimalBinning", "hscredit.core.binning.QuantileBinning")
    """
    if key in selection.SELECTORS:
        return ("hscredit.core.selectors." + key,)
    if key in ALGORITHMS:
        algorithm = ALGORITHMS[key]
        if key in regressor_catalog():
            return (regressor_catalog()[key]["module"] + "." + key,)
        if algorithm.family == "bin_features":
            return ("hscredit.core.binning.OptimalBinning", "hscredit.core.binning." + algorithm.class_name)
        if algorithm.family == "encode_features":
            return ("hscredit.core.encoders." + algorithm.class_name,)
        if algorithm.family == "calibrate_model":
            return ("hscredit.core.models.ProbabilityCalibrator",)
        if algorithm.family == "score_model":
            return ("hscredit.core.models.ProbabilityScoreCard",)
        return ("hscredit.core.models." + algorithm.class_name,)
    if key in SPLITTERS:
        return () if key == "split_condition" else ("hscredit.core.model_selection.partition_frame",)
    apis = {
        "temporal_graph": ("hscredit.core.models.TemporalGraphBuilder",),
        "mine_tree_rules": ("hscredit.report.mining.ManualTreeExtractor", "hscredit.report.mining.MultiwayTreeExtractor"),
        "feature_batch_report": ("hscredit.report.auto_feature_analysis",),
        "comparison_report": ("hscredit.core.metrics.classification.auc", "hscredit.core.metrics.classification.ks"),
        "exploration_report": ("hscredit.web.analysis.explore_summary", "hscredit.web.interactions.interactions"),
        "split_dataset": ("hscredit.core.model_selection.partition_frame",),
        "split_samples": ("hscredit.core.model_selection.partition_frame",),
        "read_source": ("hscredit.utils.targets.bind_targets",),
        "define_labels": ("hscredit.utils.targets.bind_targets",),
        "label_definition": ("hscredit.utils.targets.bind_targets",),
        "derive_feature": ("hscredit.core.feature_engineering.NumExprDerive",),
        "null_filter": ("hscredit.core.selectors.NullSelector",),
        "iv_filter": ("hscredit.core.selectors.IVSelector",),
        "bin_features": ("hscredit.core.binning.OptimalBinning",),
        "woe_encode": ("hscredit.core.encoders.WOEEncoder",),
        "configure_search": ("hscredit.core.models.ModelTuner",),
        "calibrate_model": ("hscredit.core.models.ProbabilityCalibrator",),
        "score_model": ("hscredit.core.models.ProbabilityScoreCard",),
        "mine_rules": ("hscredit.report.mining.SingleFeatureRuleMiner",),
        "combine_rules": ("hscredit.core.models.combine_rules", "hscredit.core.models.RulesClassifier"),
        "define_rule": ("hscredit.core.rules.Rule",),
        "evaluate_report": ("hscredit.report.auto_model_report", "hscredit.report.swap_out_report"),
        "regression_report": ("hscredit.report._regression_model.error_values",),
        "load_pickle": ("hscredit.utils.io.load_pickle",),
    }
    return apis.get(key, ())


def operator_catalog():
    """从 hscredit 类注册表、端口模式和帮助条目构建画布目录。

    **参数**

    无。

    **输出结果**

    按分类排序的 {算子标识: 元数据}。

    **演示样例**

    .. code-block:: python

        operator_catalog()["WOEEncoder"]
    """
    from .database_import import query_dataframe
    from .flow_sources import download_frame, read_table, load_datasets, pickle_dataframe

    readers = {"pandas_frame": read_table, "query_database": query_dataframe, "load_datasets": load_datasets, "download_table": download_frame, "load_pickle": pickle_dataframe}
    from .flow_operator_guides import operator_guide
    from .storage import Workspace

    readers["graph_dataset"] = Workspace.read_graph_dataset

    catalog = {}
    for key, (label, group, inputs, output, schema) in OPERATORS.items():
        entry = {"label": label, "group": group, "inputs": inputs, "output": output, "params": dict(schema.schema()["properties"]), "defaults": schema().dict()}
        # 时序图也可直接读取原表的数值目标。复杂口径仍由上游标签定义节点处理。
        if key not in {"label_definition", "define_labels", "read_source", "pair_samples", "temporal_graph"}:
            for field in ("target", "positive_label"):
                entry["params"].pop(field, None)
                entry["defaults"].pop(field, None)
        if key == "train_graph":
            entry["params"]["learner"]["enum"] = list(GRAPH_LEARNERS)
            entry["params"]["learner"]["compatible"] = {kind: {task: graph_learners_for(kind, task) for task in GRAPH_TASKS} for kind in ("homogeneous", "heterogeneous")}
        if key == "graph_search":
            from hscredit.core.models.graph._search import default_graph_search_space

            entry["default_spaces"] = {method: default_graph_search_space(method) for method in ("grid", "optuna")}
        if key in LEGACY_OPERATORS:
            entry["legacy"] = True
        if key in SPLITTERS:
            entry.update(family="split_dataset", fixed={"method": SPLITTERS[key][1]})
        if key in ALGORITHMS:
            alg = ALGORITHMS[key]
            entry.update(family=alg.family, fixed=alg.fixed, class_name=alg.class_name, class_options=alg.options, unavailable=alg.unavailable)
            if alg.subgroup:
                entry["subgroup"] = alg.subgroup
            if alg.family == "train_graph":
                entry["graph_input"] = GRAPH_LEARNER_INPUTS[alg.fixed["learner"]]
            if key in regressor_catalog():
                entry["model_info"] = regressor_catalog()[key]
        if key in MODEL_PORTS:
            entry["input_ports"] = list(MODEL_PORTS[key].values())
        if key in SPLITTERS or key == "field_set":
            entry["input_ports"] = [dict(id="in", label="上游数据", binding=input_parameters(key)["in"], types=[t for t in inputs if t != "label_config"]), dict(id="labels", label="标签定义（可选）", binding="labels", types=["label_config"])]
        if key == "configure_search":
            from .flow_search import search_catalog

            entry["search_choices"] = search_catalog()
        if key in SEMI_INPUTS:
            entry["pretrain_options"] = pretrain_options(ALGORITHMS[key].fixed["model"])
        if key == "mine_rules":
            entry.update(class_name="SingleFeatureRuleMiner", class_options=mining_options())
        if key == "exploration_report":
            entry["input_ports"] = [dict(id="in", label="分析数据", types=["frame"], binding="frame"), dict(id="reference", label="PSI 对照表（可选）", types=["frame"], binding="reference")]
        if key in COLLECTION_INPUTS:
            ports = [dict(id="in", label="评估制品", types=[inputs[0]], binding="artifact")] if key in PREDICTION_REPORTS else []
            ports.extend(dict(id=k, label=v[0], types=v[1], multiple=True, binding=input_parameters(key)[k]) for k, v in COLLECTION_INPUTS[key].items())
            entry["input_ports"] = ports
        if key == "mine_tree_rules":
            entry["output_ports"] = [dict(id=port, label=caption, type="rules", binding=f"[{port!r}]") for port, caption in [("out", "有效规则"), ("all", "全部叶规则")]]
        if key in {"mine_rules", "evaluate_report", "feature_batch_report"}:
            from hscredit.core.binning import OptimalBinning

            entry["params"]["method"] = {**entry["params"]["method"], "enum": list(OptimalBinning._method_classes())}
        if key in selection.SELECTORS:
            entry["subgroup"] = selection.selector_subgroup(key)
        if key in {"define_rule", "combine_rules"}:
            entry["class_name"] = "Rule" if key == "define_rule" else "RuleSet"
        if key in DATA_SOURCES:
            entry["data_source"] = True
        entry["input_parameters"] = input_parameters(key)
        if "input_ports" not in entry and key not in custom.CONTRACTS:
            entry["input_ports"] = fixed_input_ports(key, entry)
        if key in custom.CONTRACTS:
            contract = custom.CONTRACTS[key]
            entry.update(custom=True, category=contract.category, signature=contract.signature, wiring=contract.wiring, implementation=contract.body, input_ports=[dict(id=p.key, label=p.label, types=p.types, binding=p.key) for p in contract.inputs], output_ports=[dict(id=p.key, label=p.label, type=p.types[0], binding=f'["{p.key}"]' if len(contract.outputs) > 1 else "返回值") for p in contract.outputs])
            entry["defaults"]["code"] = contract.template
        elif key in selection.SELECTORS:
            entry.update(selector_options=selection.option_specs(key), reference=key in REFERENCE_INPUTS, implementation=f"hscredit.core.selectors.{key}\n\n" + inspect.getsource(selection.fit_selector))
            if key == "CompositeFeatureSelector":
                entry["defaults"]["options"]["selectors"] = selection.DEFAULT_STAGES
        else:
            function = selection.apply_selection if key == "apply_selection" else readers.get(key) or getattr(ops, operator_family(key))
            entry["implementation"] = inspect.getsource(function)
        entry["implementation_api"] = implementation_api(key)
        entry["guide"] = operator_guide(key, entry)
        catalog[key] = entry
    groups = list(dict.fromkeys(entry["group"] for entry in catalog.values()))
    order = {name: i for i, name in enumerate(("过滤法", "包装法", "嵌入法", "其他", "组合筛选", "经典模型", "提升模型", "神经网络", "规则模型", "评分卡", "半监督学习", "图分类模型"))}
    return dict(sorted(catalog.items(), key=lambda item: (groups.index(item[1]["group"]), order.get(item[1].get("subgroup"), -1))))


REFERENCE_INPUTS = selection.REFERENCE | {"CompositeFeatureSelector"}
SLOTS = {"exploration_report": ("in", "reference"), "define_labels": ("in", "test"), "concat_frames": ("left", "right"), "merge_frames": ("left", "right"), "pair_samples": ("train", "test"), "apply_selection": ("fitted", "data"), "train_regression": ("train", "test"), "calibrate_model": ("artifact", "calibration"), **{op: tuple(p.key for p in c.inputs) for op, c in custom.CONTRACTS.items()}, **{op: ("in", "reference") for op in REFERENCE_INPUTS}}


PORT_TYPES = {"reference": ("frame",), "fitted": ("fitted",), "data": ("frame",), "calibration": ("frame",), "artifact": ("artifact",)}


def fixed_input_ports(key, entry):
    """从执行端口生成静态接线定义，界面只展开动态端口。

    **参数**

    :param key: 注册算子名。
    :param entry: 含形参映射和支持类型的目录项。

    **输出结果**

    带名称、类型和绑定信息的端口列表。

    **演示样例**

    .. code-block:: python

        ports = fixed_input_ports("merge_frames", {"inputs": ["frame"], "input_parameters": {"left": "left", "right": "right"}})
    """
    labels = {"in": "拟合数据" if key in REFERENCE_INPUTS else "上游节点", "reference": "对照集（可选）", "left": "左数据集", "right": "右数据集", "train": "训练集", "test": "评估集", "artifact": "分类模型", "calibration": "独立校准集", "fitted": "已拟合筛选器", "data": "待筛数据集"}
    if key == "define_labels":
        labels.update({"in": "数据表 / 训练集", "test": "独立评估集（可选）"})
    return [dict(id=port, label=labels.get(port, port), binding=binding, types=PORT_TYPES.get(port, entry["inputs"])) for port, binding in entry["input_parameters"].items() if entry["inputs"]]


@lru_cache(maxsize=None)
def input_parameters(op):
    """把稳定输入端口映射到实际 Python 形参。

    **参数**

    :param op: 画布节点的注册算子标识。

    **输出结果**

    {端口标识: 形参名}，规则组使用 *groups。

    **演示样例**

    .. code-block:: python

        input_parameters("merge_frames")
    """
    if op == "exploration_report":
        return {"in": "frame", "reference": "reference"}
    if op == "label_definition":
        return {"in": "frame"}
    if op == "define_labels":
        return {"in": "frame", "test": "test"}
    if op in SPLITTERS or op == "field_set":
        return {"in": "data" if op == "field_set" else "frame", "labels": "labels"}
    if op in MODEL_PORTS:
        return {k: p["binding"] for k, p in MODEL_PORTS[op].items()}
    op = operator_family(op)
    if op in DATA_SOURCES or op in {"configure_search", "graph_search", "label_definition"}:
        return {}
    if op in REPORT_INPUTS:
        return {prefix: ("*frames" if op == "feature_batch_report" else "*inputs") for prefix in REPORT_INPUTS[op]}
    if op in PREDICTION_REPORTS:
        return {"in": "artifact", "sample": "datasets"}
    if op == "combine_rules":
        return {"in": "*groups", "group": "*groups"}
    if op in selection.SELECTORS:
        return {"in": "data", **({"reference": "reference"} if op in REFERENCE_INPUTS else {})}
    if op in SLOTS:
        return {slot: slot for slot in SLOTS[op]}
    function = ops.select_fields if op == "read_source" else getattr(ops, op)
    return {"in": next(iter(inspect.signature(function).parameters))}


def incoming(graph, node):
    """按调用契约排序流入节点的边。

    **参数**

    :param graph: 包含节点、端口连线和画布布局的 FlowGraph。
    :param node: 待处理的 FlowNode。

    **输出结果**

    FlowEdge 列表，规则组按编号排列。

    **演示样例**

    .. code-block:: python

        incoming(graph, graph.nodes[-1])
    """
    edges = [e for e in graph.edges if e.target == node.id]
    if node.op in COLLECTION_INPUTS:
        if node.op == "combine_rules" and all(e.target_port == "in" for e in edges):
            edges = [e.copy(update={"target_port": "group"}) for e in edges]
        last = Counter()
        for edge in edges:
            role, _, number = edge.target_port.partition("_")
            if role in COLLECTION_INPUTS[node.op]:
                index = int(number) if re.fullmatch(r"[1-9][0-9]{0,9}", number) else edge.input_order or 0
                last[role] = max(last[role], index)
        numbered = []
        for edge in edges:
            role = edge.target_port
            if role in COLLECTION_INPUTS[node.op]:
                index = edge.input_order
                if index is None:
                    last[role] += 1
                    index = last[role]
                edge = edge.copy(update={"target_port": f"{role}_{index}"})
            numbered.append(edge)

        def port_order(edge):
            """按报告端口编号排序。

            **参数**

            :param edge: 上游连线。

            **输出结果**

            端口族与数字编号。

            **演示样例**

            .. code-block:: python

                order = port_order(edge)"""
            prefix, _, number = edge.target_port.partition("_")
            return prefix, int(number) if re.fullmatch(r"[1-9][0-9]{0,9}", number) else 0

        return sorted(numbered, key=port_order)
    slots = tuple(input_parameters(node.op)) if node.op in MODEL_PORTS or node.op in SPLITTERS or node.op == "field_set" else SLOTS.get(operator_family(node.op), ())
    return sorted(edges, key=lambda e: slots.index(e.target_port) if e.target_port in slots else len(slots))


def output_type(node, port, selected_types=None):
    """根据上游节点及选定端口解析产物类型。

    **参数**

    :param node: 待处理的 FlowNode。
    :param port: 输入或输出端口的稳定标识。
    :param selected_types: 由上游数据与标签连线推导出的实际类型表。

    **输出结果**

    frame、samples、artifact 等端口类型标识。

    **演示样例**

    .. code-block:: python

        output_type(source_node, "out")
    """
    if node.op == "mine_tree_rules" and port in {"out", "all"}:
        return "rules"
    if node.op == "label_definition" and port == "out":
        return (selected_types or {}).get(node.id, "label_config")
    if node.op in {"define_labels", "field_set"} and port == "out":
        return (selected_types or {}).get(node.id, "frame")
    if node.op in custom.CONTRACTS:
        for output in custom.CONTRACTS[node.op].outputs:
            if output.key == port:
                return output.types[0]
        raise ValueError("自定义算子的输出端口不存在：" + port)
    if node.op in selection.SELECTORS:
        if port == "fitted":
            return "fitted"
        if port == "out":
            return (selected_types or {}).get(node.id, "frame")
    if operator_family(node.op) == "split_dataset":
        if node.op in SPLITTERS and port == "@samples" and len(OPERATORS[node.op][4](**node.params).parts) == 2:
            return (selected_types or {}).get(node.id, "samples")
        if port in {p.id for p in OPERATORS[node.op][4](**node.params).parts}:
            return "frame"
    elif node.op == "split_samples" and port in {"train", "test"}:
        return "frame"
    elif port == "out":
        return OPERATORS[node.op][3]
    raise ValueError("输出端口不存在，请重新连接数据集")


def validate_partition(p, columns):
    """检查分区标识、比例、字段或时间边界。

    **参数**

    :param p: 经校验的分区参数字典。
    :param columns: 输入数据或推导模式中的可用列。

    **输出结果**

    成功返回 None，配置冲突时抛出 ValueError。

    **演示样例**

    .. code-block:: python

        validate_partition(split.params, set(data.columns))
    """
    parts = p["parts"]
    if len({r["id"] for r in parts}) != len(parts) or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", r["id"]) for r in parts):
        raise ValueError("拆分输出端口标识无效或重复")
    names = [r["name"].strip() for r in parts]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("各输出数据集需要不同的非空名称")
    method = p["method"]
    if method == "condition":
        ops.partition_conditions(parts)
        return
    field = p["group_col"] if method == "group" else p["time_col"] if method in {"time", "oot"} else p.get("stratify")
    if (field or method != "random") and field not in columns:
        raise ValueError("请选择拆分所需的有效字段")
    if method == "oot":
        if len(parts) != 2 or not p["oot_start"]:
            raise ValueError("时间外验证需要两份结果和起始日期")
    elif method == "time" and p["time_mode"] == "cutoff":
        if len(p["cutoffs"]) != len(parts) - 1 or not all(p["cutoffs"]):
            raise ValueError("请为相邻分区配置时间边界")
    elif not math.isclose(sum(r["ratio"] or 0 for r in parts), 1, rel_tol=0, abs_tol=1e-8) or any(not r["ratio"] for r in parts):
        raise ValueError("各分区比例必须大于零且合计为 100%")


FRAME_METHODS = {"field_set", "label_definition", "derive_feature"}


def _topology(graph):
    """校验节点标识、连线引用和循环依赖。

    **参数**

    :param graph: 待执行的流程画布。

    **输出结果**

    节点标识的拓扑顺序和按目标节点索引的原始输入连线。

    **演示样例**

    .. code-block:: python

        order, parents = _topology(graph)
    """
    parents = {node.id: [] for node in graph.nodes}
    if len(parents) != len(graph.nodes):
        raise ValueError("节点标识重复")
    for edge in graph.edges:
        if edge.target not in parents or edge.source not in parents:
            raise ValueError("连线引用了不存在的节点")
        parents[edge.target].append(edge)
    try:
        order = list(TopologicalSorter({key: [e.source for e in edges] for key, edges in parents.items()}).static_order())
    except CycleError as exc:
        raise ValueError("流程存在循环连线") from exc
    return order, parents


def expand_frame_methods(graph, origins=None):
    """将多表运算展开为每个输入一条执行分支。

    **参数**

    :param origins: 可选字典，记录每条执行分支原始节点及输出端口。

    :param graph: 包含节点、端口连线和画布布局的 FlowGraph。

    **输出结果**

    独立的执行图，数据端口分别指向对应分支。

    **演示样例**

    .. code-block:: python

        expanded = expand_frame_methods(graph)
    """
    nodes, edges = [], []
    occupied = {node.id for node in graph.nodes}
    outputs, inputs = {}, {}
    _topology(graph)
    for index, node in enumerate(graph.nodes):
        links = incoming(graph, node) if node.op in FRAME_METHODS else []
        data = [e for e in links if e.target_port != "labels"]
        if not data:
            nodes.append(node)
            continue
        slots = [e.target_port for e in data]
        if len(set(slots)) != len(slots) or len({(e.source, e.source_port) for e in data}) != len(data) or any(slot != "in" and not re.fullmatch(r"in_(?:[2-9]|[1-9][0-9]+)", slot) for slot in slots):
            raise ValueError("数据集输入端口无效或重复")
        # 标签规则可同时作为配置接入模型，也可作用于任意数量的数据表。
        if node.op == "label_definition":
            nodes.append(node)
        for slot in sorted(slots, key=lambda s: int(s[3:]) if s != "in" else 1):
            branch = node.id
            output = ("data" if node.op == "label_definition" else "out") + slot[2:]
            if slot != "in" or node.op == "label_definition":
                branch = f"@frame-{index}-{slot}"
                while branch in occupied:
                    branch += "_"
                occupied.add(branch)
            number = slot[3:] or "1"
            title = f"{node.title or OPERATORS[node.op][0]} · 数据 {number}" if len(data) > 1 or slot != "in" else node.title
            nodes.append(node.copy(update={"id": branch, "title": title}))
            if origins is not None:
                origins[branch] = (node.id, output)
            outputs[node.id, output] = branch
            inputs.setdefault(node.id, {})[slot] = branch
    for edge in graph.edges:
        source = outputs.get((edge.source, edge.source_port))
        base = edge.copy(update={"source": source, "source_port": "out"}) if source else edge
        branches = inputs.get(edge.target, {})
        if edge.target_port == "labels" and branches:
            for branch in branches.values():
                edges.append(base.copy(update={"target": branch}))
        elif edge.target_port in branches:
            edges.append(base.copy(update={"target": branches[edge.target_port], "target_port": "in"}))
        else:
            edges.append(base)
    return graph.copy(update={"nodes": nodes, "edges": edges})


def plan_graph(graph, columns, binding=None, workspace=None, *, frame_fields=None, origins=None):
    """校验依赖、端口类型、字段及任务类型，按拓扑顺序绑定节点。

    **参数**

    :param graph: 包含节点、端口连线和画布布局的 FlowGraph。
    :param columns: 输入数据或推导模式中的可用列。
    :param binding: 任务绑定的 (数据集标识, 版本号)。
    :param workspace: 工作空间，负责按版本读取快照及定位资源。
    :param origins: 可选字典，记录展开前的节点标识和输出端口。
    :param frame_fields: 可选输出字典，原地记录各数据表变量的实际字段。

    **输出结果**

    按执行顺序排列的 (节点, 有效参数, 输入边, 步骤标识) 列表。

    **演示样例**

    .. code-block:: python

        steps = plan_graph(graph, set(data.columns), workspace=workspace)
    """
    from .server import MODEL_CATALOG, _validate_model_value

    graph = expand_frame_methods(graph, origins)
    nodes = {n.id: n for n in graph.nodes}
    sources = [n for n in graph.nodes if n.op in DATA_SOURCES or n.op == "custom_source" and (graph.version == 2 or n.params.get("dataset_id"))]
    for source in sources:
        if not source.params.get("dataset_id"):
            raise ValueError(f"{source.title or OPERATORS[source.op][0]}：请先在节点属性中配置数据来源")
    uses_bound_snapshot = any(n.op == "custom_source" and not n.params.get("dataset_id") for n in graph.nodes)
    if not sources and not uses_bound_snapshot and not any(n.op == "read_source" for n in graph.nodes):
        raise ValueError("流程需要数据集来源")
    if sources and not uses_bound_snapshot and binding and binding not in [(s.params.get("dataset_id"), s.params.get("revision", 1)) for s in sources]:
        raise ValueError("取数节点和任务绑定的数据版本不同，请重新绑定快照")
    order, parents = _topology(graph)
    children = set()
    for edge in graph.edges:
        if edge.input_order is not None and edge.target_port not in COLLECTION_INPUTS.get(nodes[edge.target].op, {}):
            raise ValueError("只可为集合输入端口指定接线顺序")
        children.add(edge.source)
    steps, splits, schemas, selected_types, contexts = [], {}, {}, {}, {}
    base_columns = set(columns)
    for i, key in enumerate(order, 1):
        node = nodes[key]
        if node.op == "label_definition" and key not in children and not parents[key]:
            continue
        if node.op not in OPERATORS:
            raise ValueError("不支持的算子：" + node.op)
        label, _, inputs, _, schema = OPERATORS[node.op]
        family = operator_family(node.op)
        if graph.version == 2 and node.op not in {"label_definition", "temporal_graph"} and (node.op in {"define_labels", "read_source", "pair_samples"} or node.params.get("target") or "positive_label" in node.params):
            raise ValueError(label + "：请在「标签定义」节点配置标签")
        edges = incoming(graph, node)
        dependencies = [e.source for e in edges]
        if inputs and not dependencies and node.op != "label_definition" and not (node.op == "read_source" and not sources and not uses_bound_snapshot):
            raise ValueError(label + "：请连接上游节点")
        slots = tuple(input_parameters(node.op)) if node.op in MODEL_PORTS or node.op in SPLITTERS or node.op == "field_set" else SLOTS.get(family)
        connected = tuple(e.target_port for e in edges)
        if slots:
            slots = tuple(p for p in slots if p not in {"labels", "tuning"} or p in connected)
        paired_regression = family == "train_regression" and any(e.target_port == "train" and output_type(nodes[e.source], e.source_port, selected_types) in {"regression_samples", "split_pair"} for e in edges)
        if paired_regression:
            if "test" in connected:
                raise ValueError(label + "：回归建模样本已包含独立评估集")
            slots = tuple(p for p in slots if p != "test")
        if family == "train_model":
            data_edge = next((e for e in edges if e.target_port in {"in", "samples"}), None)
            if data_edge and output_type(nodes[data_edge.source], data_edge.source_port, selected_types) != "frame":
                slots = tuple(p for p in slots if p != "test")
            elif data_edge and "labels" not in connected and not contexts[data_edge.source].get("labels"):
                raise ValueError(label + "：训练数据尚未绑定分类标签")
        contract = custom.CONTRACTS.get(node.op)
        if contract and connected != slots:
            required = "、".join(slots) or "无上游输入"
            raise ValueError(f"{label}：输入端口应为 {required}")
        optional_missing = (node.op in REFERENCE_INPUTS or node.op in {"define_labels", "exploration_report"}) and connected == ("in",)
        if slots and connected != slots and not optional_missing:
            if node.op in MODEL_PORTS:
                raise ValueError(label + "：请检查输入端口 " + "、".join(MODEL_PORTS[node.op][p]["label"] for p in slots))
            if node.op in SPLITTERS or node.op == "field_set":
                raise ValueError(label + "：请连接上游数据，标签定义只提供规则")
            raise ValueError(label + "：请分别连接两个输入端口")
        if node.op in COLLECTION_INPUTS:
            ports = COLLECTION_INPUTS[node.op]
            many = [p for p in connected if not (node.op in PREDICTION_REPORTS and p == "in")]
            if len(connected) != len(set(connected)) or any(not re.fullmatch(r"[a-z]+_[1-9][0-9]{0,9}", p) or p.split("_")[0] not in ports for p in many):
                raise ValueError(label + "：输入端口无效或重复，请依次连接不同的上游输出")
            if node.op in PREDICTION_REPORTS and "in" not in connected:
                raise ValueError(label + "：请连接一个评估制品")
            if node.op in REPORT_INPUTS and {p.split("_")[0] for p in many} != set(ports):
                raise ValueError(label + "：请连接" + "、".join(spec[0] for spec in ports.values()))
        elif not slots and any(e.target_port != "in" for e in edges):
            raise ValueError(label + "：输入端口不存在")
        if len(dependencies) > 1 and node.op not in COLLECTION_INPUTS and node.op != "combine_rules" and not slots:
            raise ValueError(label + "：只接受一个上游节点")
        if len({(e.source, e.source_port) for e in edges}) != len(edges) and node.op not in {"merge_frames", "concat_frames"}:
            raise ValueError(label + "：输入不能重复")
        for e in edges:
            kind = output_type(nodes[e.source], e.source_port, selected_types)
            if kind == "split_pair" and node.op in MODEL_PORTS and "labels" not in connected:
                raise ValueError("使用未绑定标签的建模样本时，请在模型或拆分节点连接标签定义")
            allowed = PORT_TYPES.get(e.target_port, inputs)
            if contract:
                allowed = next(p.types for p in contract.inputs if p.key == e.target_port)
            if node.op in MODEL_PORTS:
                allowed = MODEL_PORTS[node.op][e.target_port]["types"]
            elif node.op in SPLITTERS or node.op == "field_set":
                allowed = ("label_config",) if e.target_port == "labels" else tuple(t for t in inputs if t != "label_config")
            if node.op in COLLECTION_INPUTS:
                allowed = (inputs[0],) if e.target_port == "in" else COLLECTION_INPUTS[node.op][e.target_port.split("_")[0]][1]
                task = "regression" if node.op == "regression_report" else "classification"
                if kind == "frame" and kind in allowed and contexts[e.source].get("task_type") != task:
                    raise ValueError(label + "：请为每份报告样本连接匹配任务类型的标签定义")
            if kind not in allowed:
                raise ValueError(label + "：上游输出类型不匹配")
            if node.op in selection.SELECTORS and e.target_port == "in":
                selected_types[key] = kind
            if node.op == "field_set" and e.target_port == "in":
                selected_types[key] = kind
        try:
            parsed = schema(**node.params)
            params = parsed.recipe() if isinstance(parsed, LabelParams) else parsed.dict()
        except ValidationError as exc:
            problems = []
            for error in exc.errors():
                fields = ".".join(str(p) for p in error["loc"] if p != "__root__")
                problems.append("请检查参数 " + fields if fields else error["msg"])
            raise ValueError(label + "：" + "，".join(dict.fromkeys(problems))) from exc
        if node.op in ALGORITHMS:
            alg = ALGORITHMS[node.op]
            if alg.unavailable:
                raise ValueError(f"{label}：{alg.unavailable}")
            options = params.get("options", {})
            if options.keys() - alg.options.keys():
                raise ValueError(label + "：包含不属于该算子的构造参数")
            for name, value in options.items():
                if "choices" in alg.options[name] and value not in alg.options[name]["choices"]:
                    raise ValueError(f"{label}：参数 {name} 的取值无效")
            params.update(alg.fixed)
        if node.op in SPLITTERS:
            params["method"] = SPLITTERS[node.op][1]
        if node.op == "configure_search":
            ops.configure_search(**params)
        if node.op == "graph_search":
            ops.graph_search(**params)
        if node.op == "split_graph" and params["validation_ratio"] + params["test_ratio"] >= 1:
            raise ValueError("图训练目标比例须大于 0")
        if family == "train_graph":
            if params["learner"] not in GRAPH_LEARNERS:
                raise ValueError("请选择已登记的图学习器")
            sample_context = next((contexts[e.source] for e in edges if e.target_port == "in"), {})
            tuning = next((nodes[e.source].params for e in edges if e.target_port == "tuning"), {})
            if sample_context.get("temporal"):
                validate_temporal_model(params["learner"], params["params"], tuning)
            if tuning.get("metric", "auto") != "auto":
                from hscredit.core.models.graph._metrics import normalize_graph_metric

                normalize_graph_metric(tuning["metric"], objective=sample_context.get("objective", "classification"))
            if sample_context.get("graph_type") and params["learner"] not in graph_learners_for(sample_context["graph_type"], sample_context["graph_task"]):
                raise ValueError("请选择与图类型和分类任务匹配的学习器")
        if node.op == "mine_rules" and params["options"].keys() - mining_options().keys():
            raise ValueError(label + "：包含未登记的规则挖掘参数")
        if node.op == "mine_tree_rules" and any("draft" in row for row in params["tree_edits"]):
            raise ValueError(label + "：请完成手工分裂与剪枝配置")
        if node.op in COLLECTION_INPUTS and node.op in REPORTS:
            # 同名分支仍须可辨认；名称只用于展示，连线决定输入身份。
            names = []
            for edge in edges:
                if edge.target_port == "in":
                    continue
                prefix, number = edge.target_port.split("_")
                role = COLLECTION_INPUTS[node.op][prefix][0]
                source = nodes[edge.source]
                caption = source.title or OPERATORS[source.op][0]
                names.append(f"{role} {number} · {caption}")
                if node.op == "feature_batch_report":
                    upstream = schemas[edge.source]
                    required = [*params["features"], *([params["group_col"]] if params["group_col"] else [])]
                    if set(required) - upstream or set(params["features"]) & flow_fields.protected_fields(contexts[edge.source]):
                        raise ValueError(f"{label}：请检查{role} {number} 的客群及分析字段")
            if names:
                params["input_names"] = names
        if node.op in {"mine_rules", "evaluate_report", "feature_batch_report"}:
            from hscredit.core.binning import OptimalBinning

            OptimalBinning.validate_method(params["method"])
            if node.op == "feature_batch_report" and params["min_n_bins"] > params["bins"]:
                raise ValueError(f"{label}：最少分箱数不能超过最大分箱数")
        columns = schemas[dependencies[0]] if dependencies else base_columns
        meta = dict(contexts[dependencies[0]]) if dependencies else {}
        if node.op == "temporal_graph":
            if meta.get("labels") and not params["target"]:
                params.update(target=meta["labels"][0], objective=meta["task_type"])
            if not params["target"] or not params["features"]:
                raise ValueError("表格转时序图：请选择目标字段和节点特征")
            for field in ("cutoff", "cutoff_col", "user_col"):
                params[field] = params[field] or None
            temporal_builder(columns, meta, **params)
            meta = dict(temporal=True, graph_type="homogeneous", graph_task="graph" if params["user_col"] else "node", objective=params["objective"])
        if node.op == "split_graph" and meta.get("temporal") and params["mode"] == "inductive":
            raise ValueError("时序图按时间同图留出，请选择自动或直推模式")
        if node.op == "graph_report" and meta.get("objective") == "regression":
            if params["method"] != "quantile" or params["report_class"] is not None:
                raise ValueError("图回归报告请使用等频分箱，并将正类编号留空")
        if node.op == "label_definition":
            flow_fields.label_definition(**params)
            if dependencies:
                selected_types[key] = "frame"
                if set(source_columns(params, columns)) - columns:
                    raise ValueError(label + "：当前数据缺少标签定义引用的字段")
                names = flow_fields.label_names(params)
                meta.update(task_type=params["task_type"], definition=params, labels=names, sources=list(dict.fromkeys([*meta.get("labels", []), *meta.get("sources", []), *source_columns(params, columns)])))
                columns = columns | set(names)
        label_link = next((e for e in edges if e.target_port == "labels"), None)
        if label_link:
            recipe = LabelLogicParams(**nodes[label_link.source].params).recipe()
            names = flow_fields.label_names(recipe)
            for edge in edges:
                if edge.target_port in {"in", "train", "test", "samples"} and contexts[edge.source].get("definition") != recipe:
                    if set(source_columns(recipe, schemas[edge.source])) - schemas[edge.source]:
                        raise ValueError(label + "：当前数据缺少标签定义引用的字段")
            if family in {"train_model", "train_regression"} and (recipe["task_type"] == "regression") != (family == "train_regression"):
                raise ValueError(label + "：标签定义与模型任务类型不符")
            meta.update(task_type=recipe["task_type"], labels=names, definition=recipe, sources=list(dict.fromkeys([*meta.get("labels", []), *meta.get("sources", []), *source_columns(recipe, columns)])))
            columns = columns | set(names)
            if node.op == "field_set" and selected_types[key] != "frame":
                selected_types[key] = "regression_samples" if recipe["task_type"] == "regression" else "samples"
        if node.op in {"merge_frames", "concat_frames"}:
            meta = {}
        if node.op == "define_labels":
            if len(edges) == 2:
                columns = columns & schemas[dependencies[1]]
            names = flow_fields.label_names(params)
            sources_used = source_columns(params, columns)
            if set(sources_used) - columns:
                raise ValueError("标签定义：请选择各输入分区中存在的标签来源字段")
            columns = columns | set(names)
            meta.update(task_type=params["task_type"], labels=names, sources=list(dict.fromkeys([*meta.get("labels", []), *meta.get("sources", []), *sources_used])))
            selected_types[key] = ("regression_samples" if params["task_type"] == "regression" else "samples") if len(edges) == 2 else "frame"
        if node.op == "field_set":
            meta = flow_fields.field_context(meta, columns, **{k: params[k] for k in ("date", "group", "amount", "report_fields", "train_roles")})
            meta = flow_fields.selected_context(meta, params["fields"], params["mode"])
            protected = flow_fields.protected_fields(meta)
            selected = flow_fields.filter_columns(columns, params["fields"], params["mode"], protected)
            columns = set(selected) | (set(flow_fields.retained_columns(meta)) & columns)
        contexts[key] = meta
        if contract:
            try:
                custom.check_function(node.op, params["code"])
            except ValueError as exc:
                raise ValueError(f"{node.title or label}：{exc}") from exc
            fields = params.get("output_columns")
            if fields:
                if any(not field.strip() for field in fields) or len(set(fields)) != len(fields):
                    raise ValueError(label + "：输出字段名不能为空或重复")
                columns = set(fields)
        if (node.op in DATA_SOURCES or node.op == "custom_source" and params.get("dataset_id")) and workspace is not None:
            metadata = workspace.dataset_version(params["dataset_id"], params["revision"], include_examples=False)
            if (node.op == "graph_dataset") != (metadata.get("kind") == "graph"):
                raise ValueError("图数据集必须绑定图取数节点，表格数据集必须绑定表格取数节点")
            columns = set(params.get("output_columns") or [c["name"] for c in metadata["columns"]])
            if node.op == "graph_dataset":
                contexts[key].update(graph_type=metadata["graph"]["graph_type"], graph_task=metadata["graph"]["task"])
        if node.op == "concat_frames":
            columns = set(ops.concat_columns(columns, schemas[dependencies[1]], params["join"]))
            contexts[key] = flow_fields.combined_context(contexts[dependencies[0]], contexts[dependencies[1]], columns)
        if node.op == "merge_frames":
            merged, lhs, rhs = ops.merge_schema(columns, schemas[dependencies[1]], params["on"], params["left_on"], params["right_on"], params["suffixes"])
            columns = set(merged)
            contexts[key] = flow_fields.combined_context(contexts[dependencies[0]], contexts[dependencies[1]], columns, lhs, rhs)
        if family in {"pair_samples", "train_regression", "apply_selection"} and not paired_regression:
            columns = columns & (schemas[dependencies[1]] | (set(meta["labels"]) if label_link else set()))
        if node.op == "derive_feature":
            if not params["expression"].strip() or params["field_name"] in columns:
                raise ValueError(label + "：请填写表达式并使用新的字段名")
            columns = columns | {params["field_name"]}
        if node.op in selection.SELECTORS:
            target, features, options = params["target"], params["features"], params["options"]
            target = target or next(iter(meta.get("labels", [])), "")
            try:
                selection.build_selector(node.op, options, target or None)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{label}：{exc}") from exc
            if selected_types[key] == "frame":
                if set(features) & flow_fields.protected_fields(meta):
                    raise ValueError(label + "：候选特征不能包含标签来源或报告专用字段")
                if (target and target not in columns) or target in features or len(features) != len(set(features)) or set(features) - columns:
                    raise ValueError(label + "：请选择有效目标及不重复的候选字段")
                if not target and selection.uses_target(node.op, options):
                    raise ValueError(label + "：请连接已通过「标签定义」设置主标签的数据")
                if features:
                    columns = set(features) | ({target} if target else set()) | (set(flow_fields.context_columns(meta)) & columns)
        schemas[key] = columns
        if family == "split_dataset":
            validate_partition(params, columns)
            selected_types[key] = ("regression_samples" if meta.get("task_type") == "regression" else "samples") if meta.get("labels") else "split_pair"
        if graph.version == 2 and family in {"train_regression", "train_model"}:
            task = "regression" if family == "train_regression" else "classification"
            if not meta.get("labels") or meta.get("task_type") != task:
                raise ValueError(label + "：请通过「标签定义」节点提供匹配任务类型的标签")
            test_edge = next((e for e in edges if e.target_port == "test"), None)
            if test_edge and not label_link:
                other = contexts[test_edge.source]
                if other.get("task_type") != task or other.get("labels") != meta["labels"] or (meta.get("definition") and other.get("definition") and meta["definition"] != other["definition"]):
                    raise ValueError(label + "：请为训练集与评估集使用相同的标签定义")
        if family in {"read_source", "pair_samples", "train_regression"}:
            features, target = params["features"], params["target"]
            if family == "train_regression" and meta:
                if meta.get("task_type") == "regression" and meta.get("labels"):
                    inherited = meta["labels"][0]
                    if target and target != inherited:
                        raise ValueError(label + "：模型目标与上游回归标签不一致")
                    target = params["target"] = inherited
                    if not paired_regression and contexts[dependencies[1]].get("labels") and contexts[dependencies[1]].get("labels") != meta["labels"]:
                        raise ValueError(label + "：训练集和评估集的回归标签不一致")
                protected = flow_fields.protected_fields(meta)
                if protected.intersection(features):
                    raise ValueError("回归输入特征不能包含标签、标签来源或报告专用字段")
                features = features or list(columns - protected - {target})
            if params.get("all_features"):
                features = list(columns - {target})
            if not features or len(set(features)) != len(features) or target in features or not set([target, *features]) <= columns:
                raise ValueError("数据集：请选择有效目标和不重复的输入特征，特征须排除目标")
        if "positive_label" in params and not isinstance(params["positive_label"], (int, float, str, bool)):
            raise ValueError("正类取值须为标量")
        if node.op == "split_samples" and params["method"] == "oot" and (params["time_col"] not in columns or not params["cutoff"]):
            raise ValueError("时间外验证需要有效时间字段和起始日期")
        if node.op == "define_rule":
            from .serving import validated_rules

            validated_rules([params])
        if family in {"calibrate_model", "custom_calibration"}:
            origin = nodes.get(splits[dependencies[0]])
            calibration = edges[1]
            if origin is not None:
                sample_ports = {(e.source, e.source_port) for e in incoming(graph, origin)}
                if calibration.source == origin.id or (calibration.source, calibration.source_port) in sample_ports:
                    raise ValueError("请为概率校准连接独立于训练集和评估集的数据分区")
        if node.op in SEMI_INPUTS and family == "train_model":
            origin = nodes.get(splits[dependencies[0]])
            unlabeled = next(e for e in edges if e.target_port == "unlabeled")
            if origin is not None:
                held_out = {(e.source, e.source_port) for e in incoming(graph, origin) if e.target_port == "test"}
                if origin.op == "split_samples":
                    held_out.add((origin.id, "test"))
                elif origin.op in SPLITTERS:
                    parts = OPERATORS[origin.op][4](**origin.params).parts
                    held_out.add((origin.id, parts[1].id))
                if (unlabeled.source, unlabeled.source_port) in held_out:
                    raise ValueError(label + "：请将独立于评估集的数据接入无标签预训练端口")
        if family in {"train_model", "train_regression"}:
            model = params["model"]
            entry = regressor_catalog().get(model) if family == "train_regression" else None
            entry = entry or MODEL_CATALOG.get(model)
            if not entry or not entry["available"]:
                raise ValueError("请选择已安装的训练模型")
            if params["params"].keys() - (entry["params"].keys() | entry["extra_params"].keys()):
                raise ValueError("模型包含未登记的构造参数")
            for name, value in params["params"].items():
                _validate_model_value(model, name, value, entry)
            if params["fit_params"].keys() - entry.get("fit_params", {}).keys():
                raise ValueError(label + "：包含不属于该模型 fit 的参数")
            if node.op in SEMI_INPUTS and params["pretrain_params"].keys() - pretrain_options(model).keys():
                raise ValueError(label + "：包含不属于该网络 pretrain 的参数")
            links = {e.target_port: e.source for e in edges}
            if "tuning" in links and nodes[links["tuning"]].op == "configure_search":
                config = SearchParams(**nodes[links["tuning"]].params).dict()
                dims = ops.flow_training.search_dimensions(config)
                regression = family == "train_regression"
                from .flow_search import resolve_metric

                resolve_metric(config, regression)
                for name, dim in dims.items():
                    if name not in entry["params"] and name not in entry["extra_params"]:
                        raise ValueError(f"{label}：搜索参数 {name} 不在模型构造参数中")
                    # 正态分布和对数域分布的参数不是实际候选取值。
                    values = dim.get("choices", []) if dim["type"] not in {"int", "float"} else [dim["low"], dim["high"]]
                    for value in values:
                        _validate_model_value(model, name, value, entry)
            if node.op in SEMI_INPUTS and family == "train_regression" and set(params["features"]) - schemas[links["unlabeled"]]:
                raise ValueError(label + "：无标签预训练集缺少输入特征")
        roots = {splits[p] for p in dependencies}
        if node.op == "combine_rules" and len(roots) > 1:
            raise ValueError("规则组合须共用同一个样本划分节点")
        splits[key] = key if node.op in {"split_samples", "pair_samples", "define_labels", *SPLITTERS} else (splits[dependencies[0]] if dependencies else None)
        deployable = graph.version == 2 and OPERATORS[node.op][3] in {"artifact", "regression_artifact", "graph_model"}
        if key not in children and not deployable and node.op not in selection.SELECTORS and node.op not in REPORTS and node.op not in FRAME_TERMINALS and node.op not in {"custom_report", "label_definition"}:
            raise ValueError(label + "：请连接后续算子，流程应以报告评估结束")
        if graph.version == 2 and (node.op in selection.SELECTORS or family == "train_regression"):
            params.pop("target", None)
        if graph.version == 2 and family == "calibrate_model":
            calibration_meta = contexts[edges[1].source]
            if calibration_meta.get("labels"):
                if calibration_meta.get("labels") != meta.get("labels") or calibration_meta.get("task_type") != "classification" or (meta.get("definition") and calibration_meta.get("definition") and meta["definition"] != calibration_meta["definition"]):
                    raise ValueError(label + "：校准数据与模型的标签定义不一致")
            elif not meta.get("definition") or set(source_columns(meta["definition"], schemas[edges[1].source])) - schemas[edges[1].source]:
                raise ValueError(label + "：请为校准数据连接模型使用的标签定义")
            params.pop("positive_label", None)
        variable = f"n{i}"
        if frame_fields is not None:
            output = OPERATORS[node.op][3]
            if output == "selected" and selected_types.get(key) == "frame":
                frame_fields[variable + ".out"] = sorted(columns)
            elif (output == "frame" or node.op == "label_definition") and output_type(node, "out", selected_types) == "frame":
                frame_fields[variable] = sorted(columns)
        steps.append((node, params, edges, variable))
    from .execution import plan_inputs

    plan_inputs(steps, workspace, DATA_SOURCES)
    return steps


def draft_steps(graph):
    """为尚未接全的画布生成可显示的预览步骤。

    **参数**

    :param graph: 包含节点、端口连线和画布布局的 FlowGraph。

    **输出结果**

    逐项产出节点、草稿参数、输入边和步骤标识。

    **演示样例**

    .. code-block:: python

        steps = list(draft_steps(graph))
    """
    try:
        graph = expand_frame_methods(graph)
    except ValueError:
        pass
    used = {key for e in graph.edges for key in (e.source, e.target)}
    nodes = {n.id: n for n in graph.nodes if n.op in OPERATORS and (n.op != "label_definition" or n.id in used)}
    parents = {key: [] for key in nodes}
    for edge in graph.edges:
        if edge.source in nodes and edge.target in nodes:
            parents[edge.target].append(edge.source)
    try:
        order = list(TopologicalSorter(parents).static_order())
    except CycleError:
        order = list(nodes)
    for i, key in enumerate(order, 1):
        node = nodes[key]
        schema = OPERATORS[node.op][4]
        defaults = schema().dict()
        if issubclass(schema, LabelParams):
            defaults.pop("inferred_sources", None)
            defaults.pop("opaque_sources", None)
            if node.params.get("label_mode") != "python":
                defaults.pop("source_fields", None)
                defaults.pop("target_code", None)
        params = {k: node.params.get(k, v) for k, v in defaults.items()}
        if node.op in ALGORITHMS:
            params.update(ALGORITHMS[node.op].fixed)
        if node.op in SPLITTERS:
            params["method"] = SPLITTERS[node.op][1]
        if graph.version == 2 and node.op != "label_definition":
            params.pop("target", None)
            params.pop("positive_label", None)
        yield node, params, incoming(graph, node), f"n{i}"


# 变量按业务产物命名；任务制品及多来源环境变量仍使用原步骤编号。
_CODE_NAMES = {
    "read_source": "model_data",
    "label_definition": "label_rules",
    "define_labels": "labeled_data",
    "field_set": "model_data",
    "derive_feature": "derived_data",
    "temporal_graph": "temporal_data",
    "concat_frames": "stacked_data",
    "merge_frames": "joined_data",
    "split_dataset": "partitions",
    "pair_samples": "samples",
    "split_samples": "samples",
    "apply_selection": "filtered_data",
    "configure_search": "search_config",
    "train_model": "classifier",
    "train_regression": "regressor",
    "calibrate_model": "calibrated_model",
    "score_model": "scorecard",
    "mine_rules": "mined_rules",
    "define_rule": "business_rule",
    "combine_rules": "strategy",
    "evaluate_report": "evaluation",
    "regression_report": "evaluation",
    "bin_features": "binned_samples",
    "woe_encode": "encoded_samples",
    "encode_features": "encoded_samples",
    "iv_filter": "filtered_samples",
    "null_filter": "filtered_samples",
}


def code_variable_names(steps):
    """按产物与筛选方法命名变量并对重复名称编号。

    **参数**

    :param steps: 按拓扑顺序排列的执行步骤。

    **输出结果**

    {步骤标识: Python 变量名}，制品名沿用原步骤编号。

    **演示样例**

    .. code-block:: python

        names = code_variable_names(steps)
    """

    def base_name(node, parents):
        """按产物类型派生导出变量的初始名称。

        **参数**

        :param node: 当前节点。
        :param parents: 用于区分规则和已应用标签的输入边。

        **输出结果**

        未消除重名的 Python 标识符。

        **演示样例**

        .. code-block:: python

            name = base_name(node, parents)
        """
        if node.op in DATA_SOURCES:
            return "source_data"
        if node.op == "label_definition" and parents:
            return "labeled_data"
        if node.op in selection.SELECTORS:
            method = node.op.removesuffix("Selector").removesuffix("Selection")
            return re.sub(r"(?<=[a-z])(?=[A-Z])", "_", method).lower() + "_selection"
        return _CODE_NAMES.get(operator_family(node.op), node.op + "_result")

    names, counts = {}, {}
    for node, _, parents, step_id in steps:
        base = base_name(node, parents)
        counts[base] = counts.get(base, 0) + 1
        names[step_id] = base if counts[base] == 1 else f"{base}_{counts[base]}"
    return names


def _source_literal(source):
    r"""将多行用户代码编码为可无损回放的 Python 字符串。

    **参数**

    :param source: 上游来源或待解析的 Python 源文本。

    **输出结果**

    可直接嵌入脚本的字符串字面量。

    **演示样例**

    .. code-block:: python

        literal = _source_literal("def run(frame):\n    return frame")
    """
    if "\x00" not in source and "\r" not in source:
        for quote in ('"""', "'''"):
            if quote not in source and not source.endswith((quote[0], "\\")):
                return "r" + quote + source + quote
    return repr(source)


def code_argument(name, value):
    """格式化关键字参数，并对齐多行容器的续行。

    **参数**

    :param name: 结果名称或稳定的步骤标识。
    :param value: 需要转换或校验的值。

    **输出结果**

    形如 name=value 的源代码片段。

    **演示样例**

    .. code-block:: python

        code_argument("fields", ["年龄", "金额"])
    """
    rendered = pformat(value, width=max(36, 90 - len(name)), sort_dicts=False)
    return f"{name}=" + rendered.replace("\n", "\n" + " " * (5 + len(name)))


def _call_line(variable, function, args, *, outer=None):
    """将节点结果赋给业务变量，按宽度选择单行或多行写法。

    **参数**

    :param variable: 回放代码中承接结果的变量名。
    :param function: 要调用的 Python 函数表达式。
    :param args: 按调用顺序排列的位置参数。

    :param outer: 可选的外层调用，例如将构造好的变换器传给 samples.then。

    **输出结果**

    合法的 Python 赋值调用文本。

    **演示样例**

    .. code-block:: python

        _call_line("joined", "flow.concat_frames", ["left=train", "right=test"])
    """
    call = f"{outer}({function}" if outer else function
    prefix = f"{variable} = {call}("
    closing = "))" if outer else ")"
    compact = prefix + ", ".join(args) + closing
    if len(compact) <= 100 and "\n" not in compact:
        return compact
    rows = []
    row = ""
    for arg in args:
        if "\n" in arg:
            if row:
                rows.append(row)
                row = ""
            rows.append(arg)
        elif row and len(row) + len(arg) + 2 > 92:
            rows.append(row)
            row = arg
        else:
            row = f"{row}, {arg}" if row else arg
    if row:
        rows.append(row)
    return prefix + "\n" + "".join("    " + row + ",\n" for row in rows) + closing


def _step_caption(node, params, parents):
    """生成保留节点标题及业务操作的单行注释。

    **参数**

    :param node: 待处理的 FlowNode。
    :param params: 当前节点的有效参数。
    :param parents: 当前节点已排序的上游连线。

    **输出结果**

    可放在该步骤前的 Python 注释行。

    **演示样例**

    .. code-block:: python

        _step_caption(node, node.params, incoming(graph, node))
    """
    label, group = OPERATORS[node.op][:2]
    if operator_family(node.op) == "train_graph":
        group = "图模型"
    title = " ".join(node.title.split())
    caption = f"{title}（{label}）" if title and title != label else label
    if node.op == "field_set":
        action = "保留" if params.get("mode") == "keep" else "剔除"
        detail = f"{action}指定字段，沿用上游标签与报告维度"
    elif node.op in selection.SELECTORS:
        detail = "拟合筛选器，分别输出筛后数据和可复用的筛选器"
    elif node.op == "label_definition":
        detail = "在本路输入上计算标签" if parents else "定义供下游复用的标签口径"
    elif operator_family(node.op) == "split_dataset":
        parts = params.get("parts")
        detail = "分配样本到命名分区"
        if isinstance(parts, list) and parts:
            detail = "按端口输出" + "、".join(str(p.get("name") or p.get("id")) for p in parts if isinstance(p, dict))
    elif node.op in PREDICTION_REPORTS:
        detail = "评估训练与留出样本，导出工作簿和逐行预测"
    else:
        detail = {
            "train_model": "拟合分类器，保留评估样本",
            "train_regression": "拟合连续目标",
            "calibrate_model": "使用独立校准集修正概率",
            "score_model": "将概率映射到评分刻度",
            "bin_features": "将分箱步骤加入训练流水线",
            "encode_features": "将编码步骤加入训练流水线",
            "apply_selection": "在新数据上复用筛选结果",
        }.get(operator_family(node.op), "")
    return f"# {group} · {caption}" + (" — " + " ".join(detail.split()) if detail else "")


def _visible_params(op, fn, params):
    """对照目标函数签名筛除等价默认值，保留固定算法及实际覆盖项。

    **参数**

    :param op: 画布节点的注册算子标识。
    :param fn: 已解析的可调用对象，用其签名判断默认值。
    :param params: 当前节点的有效参数。

    **输出结果**

    逐项产出可回放的关键字参数文本。

    **演示样例**

    .. code-block:: python

        list(_visible_params("field_set", ops.field_set, {"fields": ["年龄"]}))
    """
    defaults = {k: v.default for k, v in inspect.signature(fn).parameters.items()}
    if op in {"label_definition", "define_labels"}:
        defaults.update(OPERATORS[op][4]().recipe())
    keep_fixed = ALGORITHMS[op].fixed if op in ALGORITHMS else {}
    for name, value in params.items():
        if op in {"label_definition", "define_labels"} and name == "label_mode" and value == "overdue" and params.get("overdue"):
            continue
        default = defaults.get(name, inspect.Parameter.empty)
        if name not in keep_fixed:
            if type(value) is type(default) and value == default:
                continue
            if isinstance(value, list) and isinstance(default, tuple) and tuple(value) == default:
                continue
            if default is None and value in ({}, []) and name in {"options", "params", "fit_params", "pretrain_params", "features", "cutoffs", "sampler_kwargs", "metric_params"}:
                continue
            if op == "field_set" and name == "group" and value == []:
                continue
        if name == "parts" and isinstance(value, list) and all(isinstance(p, dict) for p in value):
            value = [{k: v for k, v in p.items() if k != "condition" or v is not None} for p in value]
            if operator_family(op) == "split_dataset" and value == ops.default_flow_parts():
                continue
        yield code_argument(name, value)


def _port_expression(edge, variables, kinds):
    """把一条业务边翻译为上游变量、分区索引或结果属性。

    **参数**

    :param edge: 包含来源节点和具名输出端口的 FlowEdge。
    :param variables: 节点标识到已生成 Python 变量名的映射。
    :param kinds: 节点标识到注册算子名的映射。

    **输出结果**

    引用该端口的 Python 表达式。

    **演示样例**

    .. code-block:: python

        expr = _port_expression(edge, {"a": "partitions"}, {"a": "split_random"})
    """
    arg = variables.get(edge.source, "None")
    op = kinds.get(edge.source)
    if op in SPLITTERS and edge.source_port == "@samples":
        return arg + ".samples"
    if op == "mine_tree_rules" or op in PARTITION_OUTPUTS:
        return f"{arg}[{edge.source_port!r}]"
    if (op in selection.SELECTORS and edge.source_port in {"out", "fitted"}) or (op == "split_samples" and edge.source_port in {"train", "test"}):
        return arg + "." + edge.source_port
    return arg


def operator_call(op, has_inputs):
    """解析节点实际使用的执行函数、导出名和固定参数。

    **参数**

    :param op: 画布节点的注册算子标识。
    :param has_inputs: 是否连接了实际的上游输入。

    **输出结果**

    三元组 (callable, 脚本中的函数名, 附加参数)。

    **演示样例**

    .. code-block:: python

        fn, name, fixed = operator_call("IVSelector", True)
    """
    if op in custom.CONTRACTS:
        return custom.run_operator, "custom.run_operator", {"kind": op}
    if op in selection.SELECTORS:
        return selection.fit_selector, "selection.fit_selector", {"method": op}
    if op == "apply_selection":
        return selection.apply_selection, "selection.apply_selection", {}
    family = "select_fields" if op == "read_source" and has_inputs else operator_family(op)
    return getattr(ops, family), "flow." + family, {}


def bind_inputs(op, edges, resolve, sequence=list):
    """按已排序的端口将实际对象或代码表达式绑定到函数参数。

    **参数**

    :param op: 画布节点的注册算子标识。
    :param edges: 按端口顺序排列的输入边。
    :param resolve: 从一条边取得运行值或回放表达式的函数。
    :param sequence: 将已排序的多路输入打包为列表或等价的 Python 表达式。

    **输出结果**

    位置参数列表和具名参数字典；规则组保留顺序。

    **演示样例**

    .. code-block:: python

        args, kwargs = bind_inputs("concat_frames", edges, lambda e: values[e.source])
    """
    if op == "combine_rules" or op in REPORT_INPUTS:
        return [resolve(edge) for edge in edges], {}
    if op in PREDICTION_REPORTS:
        wired = {"artifact": resolve(e) for e in edges if e.target_port == "in"}
        frames = [resolve(e) for e in edges if e.target_port.startswith("sample_")]
        if frames:
            wired["datasets"] = sequence(frames)
        return [], wired
    bindings = input_parameters(op)
    kwargs = {bindings[edge.target_port]: resolve(edge) for edge in edges if edge.target_port in bindings}
    return [], kwargs


def execute_step(node, params, args, wired, workspace, dataset=None, revision=None, directory=None, step_id=None):
    """执行已校验的一个节点，使用绑定版本取数或调用注册实现。

    **参数**

    :param node: 待处理的 FlowNode。
    :param params: 当前节点的有效参数。
    :param args: 按调用顺序排列的位置参数。
    :param wired: 输入端口已经绑定好的关键字参数。
    :param workspace: 工作空间，负责按版本读取快照及定位资源。
    :param dataset: 当前任务绑定的默认数据集标识，用于历史取数节点。
    :param revision: 要读取的数据集版本号。
    :param directory: 当前任务的制品输出目录。
    :param step_id: 用于制品命名的稳定步骤标识。

    **输出结果**

    节点产物，可直接供下一条边读取。

    **演示样例**

    .. code-block:: python

        table = execute_step(node, node.params, [], {}, workspace)
    """
    if node.op == "graph_dataset":
        return workspace.read_graph_dataset(params["dataset_id"], params["revision"])
    if node.op in DATA_SOURCES:
        return workspace.read_flow_frame(params["dataset_id"], params["revision"], columns=params.get("projection") or None)
    fn, _, fixed = operator_call(node.op, bool(args or wired))
    params = {**fixed, **params}
    if node.op == "custom_source":
        source_id = params.pop("dataset_id", "")
        source_rev = params.pop("revision", 1)
        wired = {**wired, "frame": workspace.read_dataset(source_id or dataset, source_rev if source_id else revision)}
    elif node.op == "read_source" and not wired:
        args = [workspace, dataset, revision]
    elif node.op in REPORTS:
        wired = {**wired, "directory": directory, "name": step_id}
    return fn(*args, **wired, **params)


def _native_imports(steps):
    """收集当前有效计划中需要显式导入的 hscredit 原生类。

    **参数**

    :param steps: 按拓扑顺序排列的执行步骤。

    **输出结果**

    去重、排序后的 Python 导入语句列表。

    **演示样例**

    .. code-block:: python

        imports = _native_imports(steps)
    """
    imports = {}
    for node, _, _, _ in steps:
        op = node.op
        native_model = op in ALGORITHMS and "model" in ALGORITHMS[op].fixed and op not in regressor_catalog()
        if operator_family(op) in TRANSFORM_FAMILIES or op in selection.SELECTORS or native_model:
            module, name = implementation_api(op)[0].rsplit(".", 1)
            imports.setdefault(module, set()).add(name)
    return [f"from {module} import {', '.join(sorted(names))}" for module, names in sorted(imports.items())]


def _transform_line(variable, sample, op, params):
    """生成原生变换器构造及样本流水线串联代码。

    **参数**

    :param variable: 回放代码中承接结果的变量名。
    :param sample: 表示上游样本的 Python 表达式。
    :param op: 画布节点的注册算子标识。
    :param params: 当前节点的有效参数。

    **输出结果**

    保留实际构造参数和输入变量的赋值语句。

    **演示样例**

    .. code-block:: python

        _transform_line("binned", "samples", "QuantileBinning", {"method":"quantile"})
    """
    raw_fields = object()
    cls, settings = native_transform(operator_family(op), params, raw_fields)
    defaults = inspect.signature(cls).parameters
    arguments = []
    for name, value in settings.items():
        if name in defaults and defaults[name].default is None and value is None:
            continue
        argument = f"{name}={sample}.raw_features" if value is raw_fields else code_argument(name, value)
        arguments.append(argument)
    return _call_line(variable, cls.__name__, arguments, outer=f"{sample}.then")


def flow_code(steps, root, dataset_id, revision, error=None):
    """从执行计划生成可独立运行的脚本，与任务使用同一份端口映射和原生算法配置。

    **参数**

    :param steps: 按拓扑顺序排列的执行步骤。
    :param root: 本地工作空间的根目录。
    :param dataset_id: 已登记数据集的内部标识。
    :param revision: 要读取的数据集版本号。
    :param error: 草稿的校验原因，传入时生成带提示的预览脚本。

    **输出结果**

    Python 源码字符串，保留可复现的快照版本和制品文件名。

    **演示样例**

    .. code-block:: python

        script = flow_code(steps, workspace.root, asset["id"], asset["revision"])
    """
    steps = list(steps)
    names = code_variable_names(steps)
    kinds = {n.id: n.op for n, *_ in steps}
    used = {e.source for _, _, parents, _ in steps for e in parents}
    source_count = sum(op in DATA_SOURCES for op in kinds.values())
    variables = {}
    snippets = {}
    lines = ["from pathlib import Path", "from tempfile import mkdtemp", "", "from hscredit.web.storage import Workspace", "from hscredit.web import flow_operators as flow"]
    if not error:
        lines.extend(_native_imports(steps))
    if source_count:
        lines.append("from hscredit.web import flow_sources as sources")
    if any(op in selection.SELECTORS or op == "apply_selection" for op in kinds.values()):
        lines.append("from hscredit.web import flow_selectors as selection")
    if any(op in custom.CONTRACTS for op in kinds.values()):
        lines.append("from hscredit.web import custom_operators as custom")
    lines.extend(["", f"workspace = Workspace({str(root)!r})", "output = Path(mkdtemp(prefix='hscredit-flow-'))"])
    if error:
        lines.insert(0, f"raise ValueError({error!r})  # 画布尚未通过校验")
    for node, params, parents, step_id in steps:
        op = node.op
        lines.extend(["", _step_caption(node, params, parents)])
        variable = names[step_id]
        if op in DATA_SOURCES:
            config = params.get("acquisition") or {}
            config = {k: v for k, v in config.items() if v != Acquisition().dict().get(k)} if isinstance(config, dict) else {}
            args = ["workspace", repr(params["dataset_id"]), repr(params["revision"])]
            if params.get("projection"):
                args.append(code_argument("columns", params["projection"]))
            if op != "pandas_frame":
                args.append(f"source={op!r}")
            if config:
                args.append(code_argument("acquisition", config))
            if source_count > 1:
                args.append(f"suffix={'_'+step_id.upper()!r}")
            if op == "pandas_frame" and not config.get("filename"):
                frame = "df_" + step_id if source_count > 1 else "df"
                args.append(f"frame=globals().get({frame!r})")
            lines.append(_call_line(variable, "sources.read_snapshot", args))
        else:
            args, wired = bind_inputs(op, parents, lambda edge: _port_expression(edge, variables, kinds), sequence=lambda frames: "[" + ", ".join(frames) + "]")
            if not error and operator_family(op) in TRANSFORM_FAMILIES:
                lines.append(_transform_line(variable, wired["samples"], op, params))
                variables[node.id] = variable
                continue
            fn, function, fixed = operator_call(op, bool(parents))
            params = {**fixed, **params}
            if not args and not wired and OPERATORS[op][2] and op not in {"read_source", "label_definition"}:
                args.append("None")
            if op == "custom_source":
                source_id = params.pop("dataset_id", "")
                source_rev = params.pop("revision", 1)
                wired["frame"] = f"workspace.read_dataset({(source_id or dataset_id)!r}, {(source_rev if source_id else revision)!r})"
            elif op == "read_source" and not parents:
                args = ["workspace", repr(dataset_id), repr(revision)]
            if not error and op in selection.SELECTORS:
                wired["method"] = params.pop("method")
            if not error and op in ALGORITHMS and "model" in ALGORITHMS[op].fixed and op not in regressor_catalog():
                params.pop("model")
                wired["model"] = ALGORITHMS[op].class_name
            if op in REPORTS:
                wired.update(directory="output", name=repr(step_id))
            # 单一主输入按位置传递；合并、校准、训练/评估等多端口保留角色名称。
            first = next(iter(inspect.signature(fn).parameters.values()), None)
            if len(parents) == 1 and not args and first and first.name in wired and first.kind in (first.POSITIONAL_ONLY, first.POSITIONAL_OR_KEYWORD):
                args.append(wired.pop(first.name))
            args.extend(f"{k}={v}" for k, v in wired.items())
            params = dict(params)
            for key in ("code", "metric_code", "target_code"):
                snippet = params.get(key)
                if not isinstance(snippet, str) or "\n" not in snippet:
                    continue
                if key == "metric_code" and params.get("metric") != "custom" and snippet == ops.DEFAULT_METRIC_CODE:
                    args.append("metric_code=flow.DEFAULT_METRIC_CODE")
                    del params[key]
                    continue
                ref = snippets.get((key, snippet))
                if ref is None:
                    ref = snippets[key, snippet] = f"{variable}_{key}"
                    lines.append(f"{ref} = {_source_literal(snippet)}")
                args.append(f"{key}={ref}")
                del params[key]
            args.extend(_visible_params(op, fn, params))
            lines.append(_call_line(variable, function, args))
        if OPERATORS[op][3] == "graph_model":
            lines.append(f"{variable}.model.save(output / 'graph_{step_id}.pkl')")
        if OPERATORS[op][3] in {"artifact", "regression_artifact"}:
            lines.append(f"flow.save_artifact({variable}, output, {step_id!r})")
        if op in selection.SELECTORS:
            terminal = ", terminal=True" if node.id not in used else ""
            lines.append(f"selection.save_selection({variable}, output, {step_id!r}{terminal})")
        if op == "custom_report":
            lines.append(f"custom.save_report({variable}, output, {step_id!r})")
        if node.id not in used and (op in FRAME_TERMINALS or op == "label_definition" and parents):
            lines.append(f"flow.save_frames({variable}, output, {step_id!r})")
        variables[node.id] = variable
    return "\n".join([*lines, "", "print(output)", ""])


def port_value(value, op, port):
    """从上一步的复合产物中取得连线指定的实际对象。

    **参数**

    :param value: 需要转换或校验的值。
    :param op: 画布节点的注册算子标识。
    :param port: 输入或输出端口的稳定标识。

    **输出结果**

    对应的数据表、样本对、已拟合筛选器或完整上游值。

    **演示样例**

    .. code-block:: python

        train = port_value(partitions, "split_random", "train")
    """
    if port == "@samples" and op in SPLITTERS:
        return value.samples
    if op == "mine_tree_rules" or op in PARTITION_OUTPUTS:
        return value[port]
    if op in selection.SELECTORS or op == "split_samples" and port in {"train", "test"}:
        return getattr(value, port)
    return value


def _node_summary(op, value):
    """仅取已执行节点的规模和类型，不复制原始行、配置代码或拟合对象。

    **参数**

    :param op: 已注册的算子标识。
    :param value: 该执行步骤交给下游的真实对象。

    **输出结果**

    适合在画布直接展示的中文摘要。

    **演示样例**

    .. code-block:: python

        summary = _node_summary("LogisticRegression", artifact)
    """
    kind = OPERATORS[op][3]
    if kind == "report":
        return {"结果表数": len(value)}
    if kind == "graph_data":
        if op == "temporal_graph":
            return {**value.graph.temporal_summary, "预测任务": "回归" if value.objective == "regression" else "分类"}
        return {"图类型": "异构图" if value.heterogeneous else "同构图", "目标数": len(value.labels)}
    if kind in {"graph_split", "graph_model"}:
        split = value.split if kind == "graph_model" else value
        summary = {key + "目标数": len(ids) for key, ids in split.positions.items()}
        if kind == "graph_model":
            summary["试验数"] = len(value.trials)
        return summary
    if kind == "graph_search":
        return {"搜索维度": len(value["candidates"]), "搜索方式": "网格搜索" if value["search_method"] == "grid" else "Optuna"}
    if kind == "tuning":
        return {"搜索维度": len(value["search_space"]), "验证方式": "单次留出" if value["cv"] is None else "交叉验证"}
    if kind == "selected":
        selector = value.fitted.selector if isinstance(value.fitted, selection.PipelineSelection) else value.fitted
        selected = {"选中特征数": len(selector.selected_features_)}
        count = getattr(selector, "n_features_in_", None)
        return {"输入特征数": int(count), **selected} if count is not None else selected
    if op == "mine_tree_rules":
        return {"有效规则数": len(value["out"].items), "全部叶规则数": len(value["all"].items)}
    if kind == "rules":
        return {"候选规则数": len(value.items)}
    if isinstance(value, (ops.Artifact, ops.Samples)):
        artifact = isinstance(value, ops.Artifact)
        samples = value.samples if artifact else value
        summary = {"训练样本数": len(samples.train), "评估样本数": len(samples.test)}
        if artifact and value.rules:
            summary["规则数"] = len(value.rules)
        else:
            summary["输入特征数"] = len(samples.features)
        if artifact and value.tuning is not None:
            summary["试验数"] = len(value.tuning["试验"])
        if not artifact and value.steps:
            summary["待拟合步骤数"] = len(value.steps)
        return summary
    if op == "label_definition" and isinstance(value, dict):
        return {"任务类型": "回归" if value.get("task_type") == "regression" else "分类", "标签数": len(flow_fields.label_names(value))}
    if isinstance(value, dict):
        return {"分区数": len(value), "合计行数": sum(len(frame) for frame in value.values())}
    frame = value.frame if isinstance(value, ops.Source) else value
    return {"行数": len(frame), "字段数": len(frame.columns)}


def _run_steps(steps, run_node, execution, origins=None):
    """手动画布与任务画布共用连线取值、分支完成判定和中间结果释放。

    **参数**

    :param steps: 已校验并按拓扑排序的步骤。
    :param run_node: 接收步骤序号、计划、原始节点与端口、取值函数和末节点标志的执行函数。
    :param execution: 可选的运行进度字典，失败时保留出错节点。
    :param origins: 多表运算展开后的步骤到原节点及端口的映射。

    **输出结果**

    最后一步的输出。手动画布的多路结果由执行函数另行登记。

    **演示样例**

    .. code-block:: python

        result = _run_steps(steps, run_node, execution={})
    """
    origins = origins or {}
    kinds = {n.id: n.op for n, *_ in steps}
    consumers = Counter(e.source for _, _, edges, _ in steps for e in edges)
    branches = [origins.get(node.id, (node.id, "out")) for node, *_ in steps]
    remaining = Counter(original for original, _ in branches)
    values, completed = {}, []
    if execution is not None:
        execution.update(current=None, completed=completed)

    def resolve(edge):
        """按上游算子的端口约定取得产物。

        **参数**

        :param edge: 当前节点的一条输入连线。

        **输出结果**

        指定输出端口上的实际对象。

        **演示样例**

        .. code-block:: python

            frame = resolve(parents[0])
        """
        return port_value(values[edge.source], kinds[edge.source], edge.source_port)

    result = None
    for i, step in enumerate(steps):
        node, _, parents, _ = step
        original, _ = branches[i]
        if execution is not None:
            execution["current"] = original
        value = run_node(i, step, branches[i], resolve, not consumers[node.id])
        if consumers[node.id]:
            values[node.id] = value
        elif i == len(steps) - 1:
            result = value
        del value
        # 同一输出可以接到多个节点或同一节点的多个端口，逐条连线释放引用。
        for edge in parents:
            consumers[edge.source] -= 1
            if not consumers[edge.source]:
                del values[edge.source]
        remaining[original] -= 1
        if remaining[original] == 0:
            completed.append(original)
    if execution is not None:
        execution["current"] = None
    return result


def run_flow(workspace, config, directory, progress, *, execution=None):
    """执行整个有向图，登记节点结果并写出工作簿、预测明细、模型和回放脚本。

    **参数**

    :param workspace: 工作空间，负责按版本读取快照及定位资源。
    :param config: 本次调用的标签、搜索或任务配置。
    :param directory: 当前任务的制品输出目录。
    :param progress: 接收进度百分比和节点说明的回调。
    :param execution: 可选字典，在进度回调前更新当前及已完成的原始画布节点。

    **输出结果**

    手动画布返回节点产物索引和结果表，业务画布返回对应页面的报告节点输出。

    **演示样例**

    .. code-block:: python

        result = run_flow(workspace, config, output, lambda percent, message: print(message))
    """
    graph = FlowGraph(**config["flow_graph"])
    directory = Path(directory)
    if config.get("kind", "flow") != "flow":
        from .task_flow import run_task_graph

        return run_task_graph(graph, workspace, config, directory, progress, execution)
    dataset, revision = config["dataset_id"], config["dataset_revision"]
    metadata = workspace.dataset_version(dataset, revision, include_examples=False)
    origins = {}
    steps = plan_graph(graph, {c["name"] for c in metadata["columns"]}, (dataset, revision), workspace, origins=origins)
    (directory / "flow.py").write_text(flow_code(steps, workspace.root, dataset, revision), encoding="utf-8")
    artifacts, all_tables, model_features = ["flow.py"], {}, {}
    node_outputs = {}

    def run_node(i, planned, origin, resolve, terminal):
        """执行手动画布中的一步，并将表格、文件、各输出端口登记到原节点。

        **参数**

        :param i: 从零开始的步骤序号。
        :param planned: 节点、参数、输入连线与代码变量名。
        :param origin: 画布节点标识及展开前的输出端口。
        :param resolve: 从上游产物读取指定端口的函数。
        :param terminal: 当前节点是否没有后继节点。

        **输出结果**

        供下游取值的算子产物。

        **演示样例**

        .. code-block:: python

            value = run_node(0, steps[0], ("source", "out"), resolve, False)
        """
        node, params, parents, variable = planned
        original, branch = origin
        first_file = len(artifacts)
        tables = {}
        label = node.title or OPERATORS[node.op][0]
        progress(int(95 * i / len(steps)), f"{variable} · {label}")
        try:
            args, wire_args = bind_inputs(node.op, parents, resolve)
            value = execute_step(node, params, args, wire_args, workspace, dataset, revision, directory, variable)
            if node.op in selection.SELECTORS:
                summary, details, files = selection.save_selection(value, directory, variable, terminal=terminal)
                tables[f"{variable} / {label}汇总"] = ops.display_table(summary)
                tables[f"{variable} / {label}明细"] = ops.display_table(details)
                artifacts.extend(files)
                del summary, details
            if OPERATORS[node.op][3] in {"artifact", "regression_artifact"}:
                ops.save_artifact(value, directory, variable)
                artifacts.append(f"model_{variable}.joblib")
                model_features[f"model_{variable}.joblib"] = value.samples.features
                if value.tuning is not None:
                    artifacts.append(f"tuning_{variable}.json")
                    tables[f"{variable} / 最佳参数"] = [{k: v for k, v in value.tuning.items() if k != "试验"}]
                    tables[f"{variable} / 搜索试验"] = value.tuning["试验"]
                if value.rules:
                    artifacts.append(f"rules_{variable}.json")
            elif OPERATORS[node.op][3] == "graph_model":
                filename = f"graph_{variable}.pkl"
                value.model.save(directory / filename)
                artifacts.append(filename)
                tables[f"{variable} / 验证搜索"] = value.trials
            elif node.op == "custom_report":
                tables.update({f"{variable} / {k}": rows for k, rows in value.items()})
                artifacts.append(custom.save_report(value, directory, variable).name)
            elif node.op in REPORTS:
                tables.update({f"{variable} / {k}": v for k, v in value.items()})
                artifacts.append(f"report_{variable}.xlsx")
                if node.op == "graph_report" and params["with_plots"]:
                    artifacts.extend(row["文件"] for row in value["交互图"])
                if node.op == "evaluate_report":
                    artifacts.extend(row["工作簿"] for row in value.get("报告目录", [])[1:] if "工作簿" in row)
                if node.op in PREDICTION_REPORTS or (node.op == "graph_report" and "预测明细" in value):
                    artifacts.append(f"predictions_{variable}.csv")
            elif node.op in FRAME_TERMINALS or node.op == "label_definition" and parents:
                frames = ops.output_frames(value)
                names = {p["id"]: p["name"] for p in params.get("parts", [])}
                if node.op in custom.CONTRACTS:
                    names = {p.key: p.label for p in custom.CONTRACTS[node.op].outputs}
                default_name = node.title or {"apply_selection": "筛选结果", "derive_feature": "衍生结果", "define_labels": "标签数据", "label_definition": "标签数据", "field_set": "字段集"}.get(node.op, "合并结果")
                tables[f"{variable} / {label}"] = [{"数据集": names.get(port, default_name), "端口": branch if port == "out" else port, "行数": len(df), "字段数": len(df.columns)} for port, df in frames.items()]
                if terminal:
                    artifacts.extend(ops.save_frames(value, directory, variable))
                del frames
        except Exception as exc:
            raise ValueError(f"{variable} · {label}：{exc}") from exc
        try:
            summary = _node_summary(node.op, value)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            # 自定义对象或可选算法可能没有统计属性，摘要缺失不能影响结果发布。
            summary = {}
        # 表只保存一份，节点及其各个分支引用同一组真实表名。没有落盘文件的中间节点也能查看结果。
        all_tables.update(tables)
        if execution is not None and tables:
            title = next(reversed(tables))
            preview_table(title, tables[title])
        files = artifacts[first_file:]
        output = node_outputs.setdefault(original, {"files": [], "tables": [], "ports": {}})
        output["files"].extend(files)
        output["tables"].extend(tables)
        step = {"step": variable, "label": label, "files": files, "tables": list(tables), "summary": summary}
        if node.op in PARTITION_OUTPUTS:
            # 拆分的全部端口共用一步和一张分区对照表，落盘顺序与 output_frames 一致。
            for index, row in enumerate(tables[f"{variable} / {label}"]):
                output["ports"][row["端口"]] = {**step, "label": row["数据集"], "files": files[index : index + 1], "summary": {"行数": row["行数"], "字段数": row["字段数"]}}
            if files:
                output["ports"].setdefault("out", {**step, "aggregate": True})
            output["summary"] = summary
        else:
            output["ports"][branch] = step
            output["summary"] = summary if len(output["ports"]) == 1 else {"输出端口数": len(output["ports"])}
        return value

    _run_steps(steps, run_node, execution, origins)
    if execution is not None:
        progress(95, "节点运行完成，正在整理结果")
    return {"node_outputs": node_outputs, "tables": all_tables, "artifacts": artifacts, "model_features": model_features, "note": "按画布连接的数据集端口执行。"}
