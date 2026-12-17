"""图画布算子。用同一次留出进行搜索，保留独立测试目标。"""

from dataclasses import dataclass
from math import prod
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from hscredit.core.models.graph.data import GraphData, HeteroGraphData
from .graph_datasets import GraphDataset

GRAPH_LEARNERS = ("GCN", "GraphSAGE", "GAT", "GATv2", "GIN", "GINE", "PNA", "SGC", "GravNet", "GraphTransformer", "GPS", "SGFormer", "DUALFormer", "KAAGAT", "WLKS", "Polynormer", "HGT", "HAN", "RelGNN")
GRAPH_TASKS = ("node", "edge", "subgraph", "graph")
GRAPH_LEARNER_INPUTS = {
    name: {
        "graph_type": "heterogeneous" if name in {"HGT", "HAN", "RelGNN"} else "homogeneous",
        "tasks": ("subgraph", "graph") if name == "WLKS" else GRAPH_TASKS,
    }
    for name in GRAPH_LEARNERS
}


def graph_learners_for(graph_type, task):
    """列出与当前拓扑和监督目标匹配的学习器。

    **参数**

    :param graph_type: homogeneous 或 heterogeneous。
    :param task: node、edge、subgraph 或 graph。

    **输出结果**

    :return: 按画布顺序排列的学习器名称列表。

    **参考引用**

    :mod:`hscredit.core.models.graph`。

    **演示样例**

    .. code-block:: python

        learners = graph_learners_for("heterogeneous", "node")
    """
    return [name for name, inputs in GRAPH_LEARNER_INPUTS.items() if inputs["graph_type"] == graph_type and task in inputs["tasks"]]


@dataclass
class GraphSplit:
    """保存固定划分及目标位置。

    **参数**

    :param data: 注册时解析的图数据集。
    :param graphs: 按训练、验证、测试保存的图。
    :param positions: 各分区在原始监督目标中的位置。
    :param masks: 与各分区推理输出等长的选择掩码。
    :param seed: 划分种子。
    :param mode: 实际使用的 inductive 或 transductive 划分方式。

    **输出结果**

    GraphSplit 实例。

    **参考引用**

    :func:`~hscredit.web.flow_graph_learning.split_graph`。

    **演示样例**

    .. code-block:: python

        partition = split_graph(asset)
    """

    data: GraphDataset
    graphs: dict
    positions: dict
    masks: dict
    seed: int
    mode: str = "transductive"


def _induced_graph(asset, positions):
    """提取所选整图或子图的节点、内部边和标签，并重排索引。

    **参数**

    :param asset: 带连续分组编号的图数据集。
    :param positions: 选中的目标位置。

    **输出结果**

    GraphData 或 HeteroGraphData。

    **参考引用**

    :func:`~hscredit.web.flow_graph_learning.split_graph`。

    **演示样例**

    .. code-block:: python

        test_graph = _induced_graph(asset, test_ids)
    """
    graph = asset.graph
    hetero = asset.heterogeneous
    xs = graph.x_dict if hetero else {"节点": graph.x}
    parents, groups = _node_groups(asset)
    partition = _target_groups(asset, parents, groups)
    selected_groups = np.unique(partition[positions])
    local_target = np.full(len(asset.labels), -1, dtype=np.int64)
    local_target[positions] = np.arange(len(positions))
    structural = getattr(graph, "subgraph_index", None) if asset.task == "subgraph" else None
    features, indices, batch, subgraph = {}, {}, {}, {}
    for kind, x in xs.items():
        membership = parents[kind] if parents else groups[kind]
        keep = np.isin(membership, selected_groups)
        if asset.task == "node" and kind == (asset.target_type if hetero else "节点"):
            keep &= local_target >= 0
        if asset.task == "subgraph" and structural is None:
            keep &= local_target[groups[kind]] >= 0
            subgraph[kind] = local_target[groups[kind][keep]]
        features[kind] = np.asarray(x)[keep]
        indices[kind] = np.full(len(x), -1, dtype=np.int64)
        indices[kind][keep] = np.arange(keep.sum())
        if parents:
            batch[kind] = np.searchsorted(selected_groups, membership[keep])
    default = ("节点", "连接", "节点")
    relations = graph.edge_index_dict if hetero else {default: graph.edge_index}
    attrs = graph.edge_attr_dict if hetero else {default: graph.edge_attr}
    edges, edge_attrs = {}, {}
    for key, index in relations.items():
        src, _, dst = key
        local = np.stack((indices[src][index[0]], indices[dst][index[1]]))
        keep = (local >= 0).all(axis=0)
        edges[key] = local[:, keep]
        if attrs.get(key) is not None:
            edge_attrs[key] = np.asarray(attrs[key])[keep]
    y = asset.labels[positions]
    if asset.task == "edge":
        key = asset.target_edge_type if hetero else default
        targets = (graph.edge_label_index_dict or {}).get(key, relations[key]) if hetero else graph.target_index
        query = np.stack((indices[key[0]][targets[0, positions]], indices[key[2]][targets[1, positions]]))
        if hetero:
            return HeteroGraphData(features, edges, edge_attrs, batch_dict=batch, edge_label_index_dict={key: query}, edge_y_dict={key: y})
        return GraphData(features["节点"], edges[default], edge_attr=edge_attrs.get(default), batch=batch.get("节点"), edge_label_index=query, edge_y=y)
    if hetero:
        labels = {"y_dict": {asset.target_type: y}} if asset.task == "node" else {"y": y}
        return HeteroGraphData(features, edges, edge_attrs, batch_dict=batch or None, subgraph_batch_dict=subgraph or None, **labels)
    member_index = None
    if structural is not None:
        members, targets = structural
        keep = local_target[targets] >= 0
        member_index = np.stack((indices["节点"][members[keep]], local_target[targets[keep]]))
    return GraphData(features["节点"], edges[default], edge_attr=edge_attrs.get(default), y=y, batch=batch.get("节点"), subgraph_batch=subgraph.get("节点"), subgraph_index=member_index)


def _node_groups(asset):
    """取每类节点的父图及子图编号，供归纳划分保持同一实体的归属。

    **参数**

    :param asset: 含拓扑和任务类型的图数据资产。

    **输出结果**

    两个按节点类型索引的分组字典。

    **演示样例**

    .. code-block:: python

        parents, subgraphs = _node_groups(asset)
    """
    graph = asset.graph
    parents = graph.batch_dict if asset.heterogeneous else ({"节点": graph.batch} if graph.batch is not None else None)
    sub = graph.subgraph_batch_dict if asset.heterogeneous else ({"节点": graph.subgraph_batch} if graph.subgraph_batch is not None else None)
    if not parents and not sub and asset.task == "node" and not asset.heterogeneous:
        sub = {"节点": np.arange(graph.num_nodes)}
    return ({k: np.asarray(v) for k, v in (parents or {}).items()}, {k: np.asarray(v) for k, v in (sub or {}).items()})


def _target_groups(asset, parents, sub):
    """确定监督目标所属的独立组，跨父图的边或子图不能用于归纳留出。

    **参数**

    :param asset: 带节点、边、子图或整图监督目标的数据资产。
    :param parents: 各类节点的父图编号。
    :param sub: 各类节点的子图编号。

    **输出结果**

    一维整数组编号，逐个对应监督目标。

    **演示样例**

    .. code-block:: python

        groups = _target_groups(asset, *_node_groups(asset))
    """
    graph = asset.graph
    if asset.task == "subgraph" and getattr(graph, "subgraph_index", None) is not None:
        if not parents:
            raise ValueError("共享成员的子图按父图归纳留出时需提供 batch；同一母图可选择 transductive")
        nodes, targets = graph.subgraph_index
        pairs = np.unique(np.stack((targets, parents["节点"][nodes]), axis=1), axis=0)
        if len(pairs) != len(asset.labels):
            raise ValueError("每个子图只能属于一个父图")
        return pairs[:, 1]
    if asset.task == "graph" or (asset.task == "subgraph" and not parents):
        return np.arange(len(asset.labels))
    kind = asset.target_type if asset.heterogeneous else "节点"
    if asset.task == "node" and (parents or sub):
        return (parents or sub)[kind]
    if not parents:
        raise ValueError("归纳划分需要用 batch 或 batch_dict 标记独立图，或对同构图按节点留出")
    if asset.task == "subgraph":
        pairs = np.unique(np.concatenate([np.column_stack((sg, parents[k])) for k, sg in sub.items()]), axis=0)
        if len(pairs) != len(asset.labels):
            raise ValueError("每个子图只能属于一个父图")
        return pairs[:, 1]
    key = asset.target_edge_type if asset.heterogeneous else ("节点", "连接", "节点")
    q = (graph.edge_label_index_dict or {}).get(key, graph.edge_index_dict[key]) if asset.heterogeneous else graph.target_index
    source, target = parents[key[0]][q[0]], parents[key[2]][q[1]]
    if np.any(source != target):
        raise ValueError("归纳边分类的候选边两端必须属于同一个独立图")
    return source


def _fixed_positions(asset, groups, proportions, seed):
    """保留已有掩码，并按组为缺少掩码的分区分配监督目标。

    **参数**

    :param asset: 带标签及可选预设分区的图数据资产。
    :param groups: 每个目标的组编号，同组不跨分区。
    :param proportions: 训练、验证、测试三份数据的目标比例。
    :param seed: 拆分未指定分区时使用的随机种子。

    **输出结果**

    训练、验证和测试各自对应的目标行位置。

    **演示样例**

    .. code-block:: python

        positions = _fixed_positions(asset, groups, (0.6, 0.2, 0.2), 42)
    """
    from hscredit.core.models.graph import GraphModel

    schema = GraphModel(**asset.settings)
    masks = [schema._mask(asset.graph, k, len(asset.labels)) for k in ("train", "val", "test")]
    known = [mask for mask in masks if mask is not None]
    if known and any(not mask.any() for mask in known):
        raise ValueError("预设划分中每份掩码至少需要一个目标")
    if known and (np.stack(known).sum(axis=0) > 1).any():
        raise ValueError("数据集训练、验证和测试掩码必须互斥")
    all_groups = np.unique(groups)
    status = [None if mask is None else np.flatnonzero(mask) for mask in masks]
    reserved = [np.unique(groups[ids]) for ids in status if ids is not None]
    if reserved and len(np.unique(np.concatenate(reserved))) != sum(map(len, reserved)):
        raise ValueError("同一独立图在不同预设分区中出现")
    available = np.setdiff1d(all_groups, np.concatenate(reserved)) if reserved else all_groups
    missing = [i for i, ids in enumerate(status) if ids is None]
    # 纯类别分组按类别分层；多类别父图作为整组随机留出。
    ordered = np.argsort(groups, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(groups[ordered])) + 1]
    pure = np.array_equal(np.minimum.reduceat(asset.labels[ordered], starts), np.maximum.reduceat(asset.labels[ordered], starts))
    group_labels = asset.labels[ordered][starts] if pure else None
    for i in reversed(missing[1:]):
        labels = group_labels[np.searchsorted(all_groups, available)] if pure else None
        ratio = proportions[i] / sum(proportions[j] for j in missing if j <= i)
        available, chosen = train_test_split(available, test_size=ratio, stratify=labels, random_state=seed)
        status[i] = np.flatnonzero(np.isin(groups, chosen))
    if missing:
        status[missing[0]] = np.flatnonzero(np.isin(groups, available))
    if any(len(ids) == 0 for ids in status):
        raise ValueError("训练、验证和测试分区均须含监督目标")
    return dict(zip(("训练", "验证", "测试"), status))


def split_graph(asset, *, validation_ratio=0.2, test_ratio=0.2, seed=42, mode="auto"):
    """按监督目标固定划分训练、验证和测试集。

    **参数**

    :param asset: 图快照解析出的 GraphDataset。
    :param mode: auto 对节点、边使用同图掩码，对子图、整图使用独立诱导图；也可显式指定 inductive 或 transductive。
    :param validation_ratio: 验证目标比例，默认 0.2。
    :param test_ratio: 测试目标比例，默认 0.2。
    :param seed: 随机种子，默认 42。

    **输出结果**

    GraphSplit，包含图、原始位置与报告掩码。

    **参考引用**

    :class:`~hscredit.web.flow_graph_learning.GraphSplit`。

    **演示样例**

    .. code-block:: python

        parts = split_graph(asset, validation_ratio=0.2, test_ratio=0.2)
    """
    if not (0 < validation_ratio < 1 and 0 < test_ratio < 1 and validation_ratio + test_ratio < 1):
        raise ValueError("验证和测试比例须大于 0，合计须小于 1")
    if mode == "auto":
        shared = getattr(asset.graph, "subgraph_index", None) is not None and asset.graph.batch is None
        mode = "inductive" if asset.task in {"graph", "subgraph"} and not shared else "transductive"
    if mode not in {"inductive", "transductive"}:
        raise ValueError("图划分模式可选 auto、inductive 或 transductive")
    y = asset.labels
    groups = _target_groups(asset, *_node_groups(asset)) if mode == "inductive" else np.arange(len(y))
    try:
        positions = _fixed_positions(asset, groups, (1 - validation_ratio - test_ratio, validation_ratio, test_ratio), seed)
    except ValueError as exc:
        raise ValueError(f"图划分失败，请检查类别数量、掩码和分组比例。{exc}") from exc
    graphs, masks = {}, {}
    for key, ids in positions.items():
        if mode == "inductive":
            graphs[key] = _induced_graph(asset, ids)
            masks[key] = np.ones(len(ids), dtype=bool)
        else:
            graphs[key] = asset.graph
            masks[key] = np.isin(np.arange(len(y)), ids)
    return GraphSplit(asset, graphs, positions, masks, seed, mode)


def graph_search(*, candidates=None, metric="log_loss", search_method="grid", n_trials=None):
    """定义在固定验证集上运行的网格搜索或 Optuna 搜索。

    **参数**

    :param candidates: 各参数的候选列表。Optuna 也接受含 type、low、high 的 int 或 float 区间，
        可选 log 或 step。
    :param metric: log_loss、brier 取最小值，accuracy、f1、macro_f1、auc、ks 取最大值。
        auc 和 ks 仅用于二分类。
    :param search_method: grid 穷举最多 64 组组合，optuna 在给定空间采样。
    :param n_trials: Optuna 试验次数，默认 20，最多 64。

    **输出结果**

    由 train_graph 执行的搜索配置。

    **参考引用**

    :func:`~hscredit.web.flow_graph_learning.train_graph`。

    **演示样例**

    .. code-block:: python

        search = graph_search(candidates={'learning_rate': [0.003, 0.01]})
    """
    from hscredit.core.models.graph._metrics import normalize_graph_metric
    from hscredit.core.models.graph._search import default_graph_search_space, validate_graph_search

    candidates = default_graph_search_space(search_method) if candidates is None else candidates
    if not candidates:
        raise ValueError("图搜索需要至少一个搜索参数")
    metric = normalize_graph_metric(metric)
    validate_graph_search(candidates, search_method, n_trials)
    if search_method == "grid" and prod(len(v) for v in candidates.values()) > 64:
        raise ValueError("一次图搜索最多支持 64 组候选")
    if search_method == "optuna":
        n_trials = 20 if n_trials is None else n_trials
        if n_trials > 64:
            raise ValueError("一次图搜索最多支持 64 次 Optuna 试验")
    return {"candidates": candidates, "metric": metric, "search_method": search_method, "n_trials": n_trials}


@dataclass
class TrainedGraph:
    """保存当前最佳模型和验证搜索记录。

    **参数**

    :param model: 验证集指标最优的已拟合模型。
    :param split: 此次使用的固定分区。
    :param trials: 每个候选点的验证指标。
    :param best: 选中的搜索参数。

    **输出结果**

    可交给 graph_report 的模型制品。

    **参考引用**

    :func:`~hscredit.web.flow_graph_learning.train_graph`。

    **演示样例**

    .. code-block:: python

        trained = train_graph(parts, tuning=search)
    """

    model: object
    split: GraphSplit
    trials: list
    best: dict


def train_graph(samples, *, learner="GraphSAGE", params=None, tuning=None):
    """逐候选拟合并保留验证集表现最好的模型。

    **参数**

    :param samples: split_graph 产生的三份分区。
    :param learner: 已注册的图学习器，异构图可选 HGT、HAN 或 RelGNN。
    :param params: 模型构造参数字典，可指定 loss、归一化和训练轮数。
    :param tuning: graph_search 的输出，None 表示采用给定参数训练一次。

    **输出结果**

    TrainedGraph，含已训练模型、原划分与搜索明细。

    **参考引用**

    :func:`~hscredit.web.flow_graph_learning.graph_search`。

    **演示样例**

    .. code-block:: python

        trained = train_graph(parts, learner='GraphSAGE', tuning=search)
    """
    from hscredit.core.models import graph as models

    if learner not in GRAPH_LEARNERS:
        raise ValueError("未知图学习器")
    asset = samples.data
    kind = "heterogeneous" if asset.heterogeneous else "homogeneous"
    if learner not in graph_learners_for(kind, asset.task):
        raise ValueError("请选择与图类型和分类任务匹配的学习器")
    settings = dict(asset.settings, mode=samples.mode, validation_fraction=0, random_state=samples.seed)
    options = {"max_epochs": 12, "early_stopping_rounds": None, "hidden_dim": 32, "device": "cpu", **(params or {})}
    search = graph_search(**tuning) if tuning is not None else {"candidates": {}}
    choices = search.pop("candidates")
    controlled = set(settings) | {"architecture", "graph_type"}
    if controlled.intersection(options) or controlled.intersection(choices):
        raise ValueError("数据集与划分节点决定图任务、划分及随机种子")
    model = getattr(models, learner)(**options, **settings)
    training = samples.graphs["训练"]
    validation = samples.graphs["验证"]
    split_args = {"val_mask": samples.masks["验证"]} if validation is training else {"eval_set": validation, "eval_mask": samples.masks["验证"]}
    best = model.tune(training, train_mask=samples.masks["训练"], search_space=choices, **search, **split_args)
    return TrainedGraph(best, samples, best.search_results_.to_dict("records"), best.best_params_)


def graph_report(trained, *, directory, name, with_plots=True, bins=10, method="quantile", report_class=None, include_sample_records=True, feature_view="auto", features=None, amount=None, date=None, group=None, weight_col=None):
    """在三个分区上生成模型性能表、工作簿及可选交互图。

    **参数**

    :param trained: train_graph 的返回值。
    :param directory: 流程运行输出目录。
    :param name: 当前运行中唯一的步骤标识。
    :param with_plots: 在标准工作簿嵌入评估图，并导出各分区的交互 HTML。
    :param bins: 评分及变量分箱数上限。
    :param method: 与表格报告相同的分箱方法。
    :param report_class: 标准章节的正类编号；多分类默认 0。
    :param include_sample_records: 是否输出部署样例和难样本。各分区的漏判、误报分别按错误方向的概率取前 5 个。
    :param feature_view: auto 使用任务默认的变量，embedding 使用分类头的输入。
    :param features: 可选的变量分析字段列表，默认分析该视图的全部变量。
    :param amount: 金额口径的目标级字段。
    :param date: 分月表现使用的目标级日期字段。
    :param group: 分群表现使用的目标级分组字段。
    :param weight_col: 可选的目标级权重字段，提供时并列展示加权性能。

    **输出结果**

    以表名为键的统计记录字典；目录中生成报告文件。

    **参考引用**

    :func:`~hscredit.report.auto_model_report`。

    **演示样例**

    .. code-block:: python

        tables = graph_report(trained, directory=output, name='test')
    """
    from hscredit.report import auto_model_report
    from .flow_operators import display_table

    directory = Path(directory)
    model = trained.model
    split = trained.split
    metadata = split.data.target_frame
    if metadata is None:
        metadata = pd.DataFrame(index=range(len(split.data.labels)))
    metadata = metadata.assign(源数据目标编号=np.arange(len(metadata)))
    identifiers = {key: metadata.iloc[split.positions[key]].reset_index(drop=True) if split.mode == "inductive" else metadata for key in split.graphs}
    report = auto_model_report(model, datasets=split.graphs, target_masks=split.masks, target_frames=identifiers, report_class=report_class, feature_view=feature_view, features=features, sample_weight=weight_col or None, show_weighted_metrics=bool(weight_col), metrics=["accuracy", "f1", "logloss"], verbose=False, n_jobs=1)
    book = directory / f"report_{name}.xlsx"
    result = report.to_excel(book, mode="strict", with_plots=with_plots, max_n_bins=bins, method=method, include_sample_records=include_sample_records, loc_cols=["源数据目标编号", "目标位置"], return_result=True, amount=amount or None, date=date or None, group=group or None)
    process = report.get_training_process()
    return {
        "模型性能": display_table(report.get_metrics()),
        "图任务整体效果": display_table(report.get_graph_metrics()),
        "逐类效果": display_table(report.get_class_metrics()),
        "预测结果汇总": display_table(report.get_prediction_summary()),
        **({"难样本": display_table(report.get_hard_samples(loc_cols=["源数据目标编号", "目标位置"]))} if include_sample_records else {}),
        "评分分箱": display_table(pd.concat([report.get_bin_table(key, max_n_bins=bins, method=method).assign(数据集=key) for key in split.graphs], ignore_index=True)),
        "验证搜索": trained.trials,
        "最佳参数": [trained.best] if trained.best else [],
        "训练过程": display_table(process.get("训练曲线", pd.DataFrame())),
        "交互图": [{"数据集": a["数据集"], "图表": a["类型"], "文件": Path(a["路径"]).name} for a in result.artifacts if a["类型"].endswith("HTML")],
    }
