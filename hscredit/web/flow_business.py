"""画布业务算子。各输入独立保留样本和标签口径，报告共用平台原生工作簿。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import flow_fields
from .dictionary_labels import feature_map, report_dictionary
from .job_reports import _report_sheet, write_result_workbook
from .storage import records


def mine_tree_rules(data, *, mode="binary", max_depth=3, min_samples_leaf=20, min_lift=1.0, top_n=5, tree_edits=(), seed=42):
    """按顺序应用手工分裂与剪枝。

    **参数**

    :param data: 带分类标签的训练表或已划分样本。
    :param mode: binary 二叉树或 multiway 多叉树。
    :param max_depth: 自动生长深度。
    :param min_samples_leaf: 叶节点最少样本数及有效规则最小覆盖。
    :param min_lift: 有效规则最低训练提升度。
    :param top_n: 按训练提升度最多保留的叶规则数。
    :param tree_edits: 按顺序执行的手工分裂和剪枝。
    :param seed: 二叉树随机种子。

    **输出结果**

    all 为完整叶规则，out 为有效规则。

    **演示样例**

    .. code-block:: python

        rules = mine_tree_rules(labeled_data, min_lift=1.2)
    """
    from .flow_operators import Rules, Samples
    from .workflows import fit_tree

    if isinstance(data, pd.DataFrame):
        labels = _labels(data)
        target = labels[0]
        frame = data.loc[data[target].notna()]
        samples = Samples(frame, frame.iloc[:0], flow_fields.candidate_fields(data), target)
    else:
        samples = data
    features, target = samples.features, samples.target
    frame = samples.train[[*features, target]]
    if frame[target].nunique() != 2:
        raise ValueError("训练树需要同时包含好样本和坏样本")
    tree = fit_tree(frame, features, target, mode=mode, depth=max_depth, minimum=min_samples_leaf, seed=seed, edits=tree_edits)
    leaves = tree.get_rules()
    baseline = frame[target].mean()
    ranked = []
    for rule in leaves:
        hit = np.asarray(rule.predict(frame), dtype=bool)
        count = int(hit.sum())
        lift = frame.loc[hit, target].mean() / baseline if count else 0
        if count >= min_samples_leaf and lift >= min_lift:
            ranked.append((lift, count, rule))
    ranked.sort(key=lambda row: (-row[0], -row[1]))
    return {"all": Rules(samples, leaves, tree), "out": Rules(samples, [row[2] for row in ranked[:top_n]])}


def _labels(frame):
    """读取当前端口的分类标签。

    **参数**

    :param frame: 标签定义节点的输出。

    **输出结果**

    主标签及额外标签的列名。

    **演示样例**

    .. code-block:: python

        labels = _labels(test)
    """
    meta = frame.attrs.get(flow_fields.META, {})
    if not meta.get("labels") or meta.get("task_type") != "classification":
        raise ValueError("请为每份数据连接分类标签定义")
    return meta["labels"]


def _input_names(values, input_names):
    """为变长输入生成不重复的报告标题。

    **参数**

    :param values: 按端口序号排列的输入。
    :param input_names: 执行计划记录的端口名称。

    **输出结果**

    与实际输入一一对应的名称。

    **演示样例**

    .. code-block:: python

        names = _input_names([train, test], [])
    """
    if not input_names:
        return [f"输入 {i}" for i in range(1, len(values) + 1)]
    if len(input_names) != len(values) or len(set(input_names)) != len(values):
        raise ValueError("每个输入端口须有独立的名称")
    return input_names


def feature_batch_report(
    *frames,
    directory,
    name,
    input_names=(),
    group_col="",
    features=(),
    bins=5,
    min_n_bins=1,
    min_bin_size=1,
    method="quantile",
    corr=False,
    pictures=("bin", "ks"),
    freq="M",
    margins=False,
    long_format=False,
    dropna=False,
):
    """每份输入、每个客群独立分箱，分别写入同一份原生 Excel。

    **参数**

    :param frames: 各自具有分类标签的数据表。
    :param directory: 工作簿输出目录。
    :param name: 执行步骤标识。
    :param input_names: 每路数据的展示名称。
    :param group_col: 可选客群列名。
    :param features: 分析字段，留空使用当前候选字段。
    :param bins: 每个字段的最大箱数。
    :param min_n_bins: 每个字段的最少箱数。
    :param min_bin_size: 每箱最少样本，低于 1 时按比例计算。
    :param method: 分箱算法。
    :param corr: 是否计算相关性。
    :param pictures: 分箱、KS 或分布图选项。
    :param freq: 日期统计频率。
    :param margins: 是否添加合计行。
    :param long_format: 是否输出长表。
    :param dropna: 是否剔除特征缺失样本。

    **输出结果**

    报告目录，完整章节在对应工作表。

    **演示样例**

    .. code-block:: python

        index = feature_batch_report(train, test, directory=output, name='batch')
    """
    from hscredit.excel import ExcelWriter
    from .execution import feature_report

    summary = []
    with TemporaryDirectory(dir=directory) as figures, ExcelWriter().set_filename(str(Path(directory) / f"report_{name}.xlsx")) as writer:
        for source, frame in zip(_input_names(frames, input_names), frames):
            labels = _labels(frame)
            fields = list(features or [c for c in flow_fields.candidate_fields(frame) if c != group_col])
            if not fields or set(fields) - set(flow_fields.candidate_fields(frame)):
                raise ValueError(f"{source}：请配置存在且可用于分析的特征")
            if group_col and group_col not in frame:
                raise ValueError(f"{source}：缺少客群字段 {group_col}")
            groups = frame.groupby(group_col, observed=True, sort=False, dropna=False) if group_col else [(None, frame)]
            roles = frame.attrs[flow_fields.META].get("roles", {})
            for group, subset in groups:
                title = f"{source} · {group if pd.notna(group) else '缺失'}" if group_col else source
                sheet = _report_sheet(writer, title)
                target = {label: subset[label] for label in labels}
                config = dict(date=roles.get("date"), amount=roles.get("amount"), corr=corr, pictures=pictures, margins=margins, dropna=dropna, long_format=long_format, freq=freq, method=method, max_n_bins=bins, min_n_bins=min_n_bins, min_bin_size=min_bin_size)
                feature_report(subset, features=fields, config=config, labels={"target": target}, save=writer, sheet=sheet, output_dir=Path(figures) / str(len(summary)))
                summary.append(
                    {
                        "输入样本": source,
                        "客群": None if pd.isna(group) else str(group),
                        "工作表": sheet.title,
                        "样本数": len(subset),
                    }
                )
        if not summary:
            raise ValueError("没有可分析的样本")
    return {"报告目录": summary}


def comparison_report(*inputs, directory, name, input_names=()):
    """逐样本逐标签评估上游已拟合的模型、规则。

    **参数**

    :param inputs: 模型、候选规则或带分类标签的表。
    :param directory: 报告输出目录。
    :param name: 执行步骤标识。
    :param input_names: 具名输入端口的名称。

    **输出结果**

    模型指标、命中与增量明细，完整表格写入工作簿。

    **演示样例**

    .. code-block:: python

        metrics = comparison_report(classifier, test, directory=output, name='test')
    """
    from hscredit.core.metrics.classification import auc, ks
    from hscredit.core.models._contracts import positive_probability
    from hscredit.report.mining.base import format_feature_context
    from .flow_operators import Rules

    named = list(zip(_input_names(inputs, input_names), inputs))
    frames = [(key, value) for key, value in named if isinstance(value, pd.DataFrame)]
    artifacts = [(key, value) for key, value in named if not isinstance(value, pd.DataFrame)]
    if not frames or not artifacts:
        raise ValueError("请至少连接一份评估数据和一个模型或规则")
    metrics, effects, combined_rows = [], [], []
    for sample, frame in frames:
        labels = _labels(frame)
        for title, artifact in artifacts:
            rules = artifact.items if isinstance(artifact, Rules) else artifact.rules
            if rules:
                source = report_dictionary(frame, artifact.samples.train, overrides=artifact.feature_map)
                meanings = feature_map(source, artifact.samples.features)
            if not isinstance(artifact, Rules):
                X = artifact.prediction_frame(frame)
                probability = np.asarray(positive_probability(artifact.model.predict_proba(X), getattr(artifact.model, "classes_", None), positive_class=1))
            masks = [(rule, np.asarray(rule.predict(frame), dtype=bool)) for rule in rules]
            for label in labels:
                valid = frame[label].notna().to_numpy()
                y = frame.loc[valid, label].to_numpy(dtype=int)
                base = {
                    "评估样本": sample,
                    "评估对象": title,
                    "标签": label,
                    "样本总数": len(frame),
                    "有效样本数": len(y),
                    "坏样本数": int(y.sum()),
                }
                if not isinstance(artifact, Rules):
                    score = probability[valid]
                    both = len(np.unique(y)) == 2
                    metrics.append(
                        {
                            **base,
                            "AUC": float(auc(y, score)) if both else None,
                            "KS": float(ks(y, score)) if both else None,
                        }
                    )
                accumulated = np.zeros(len(y), dtype=bool)
                if masks and not isinstance(artifact, Rules):
                    combine = np.logical_and if artifact.logic == "and" else np.logical_or
                    hits = combine.reduce([hit[valid] for _, hit in masks])
                    combined_rows.append(
                        {
                            **base,
                            "组合逻辑": artifact.logic,
                            "命中样本数": int(hits.sum()),
                            "命中坏样本数": int(y[hits].sum()),
                            "命中率": float(hits.mean()) if len(y) else None,
                            "命中坏率": float(y[hits].mean()) if hits.any() else None,
                        }
                    )
                for rule, hit in masks:
                    incremental = hit[valid] & ~accumulated
                    accumulated |= hit[valid]
                    selected = y[hit[valid]]
                    rate = float(selected.mean()) if len(selected) else None
                    effects.append(
                        {
                            **base,
                            "规则名称": rule.name,
                            "执行表达式": rule.expr,
                            **({"字段含义": format_feature_context(rule.feature_names_in_, meanings)[1]} if meanings else {}),
                            "命中样本数": len(selected),
                            "顺序新增命中数": int(incremental.sum()),
                            "顺序累计命中数": int(accumulated.sum()),
                            "命中率": len(selected) / len(y) if len(y) else None,
                            "命中坏样本数": int(selected.sum()),
                            "命中坏率": rate,
                            "LIFT": rate / float(y.mean()) if rate is not None and y.sum() else None,
                        }
                    )
    tables = {key: rows for key, rows in [("模型与策略对比", metrics), ("逐规则评估", effects), ("规则组合效果", combined_rows)] if rows}
    # 页面从首行读取表头，只有后续样本有字典时也需保留含义列。
    if any("字段含义" in row for row in effects):
        for row in effects:
            row.setdefault("字段含义", "")
    tree_rows = []
    for title, obj in artifacts:
        if isinstance(obj, Rules) and obj.tree is not None:
            groups = {}
            for sample, frame in frames:
                source = report_dictionary(frame, obj.samples.train)
                meanings = feature_map(source, obj.samples.features)
                groups.setdefault((tuple(_labels(frame)), tuple(meanings.items())), {})[sample] = frame
            has_dictionary = any(meanings for _, meanings in groups)
            for (labels, meanings), named_frames in groups.items():
                targets = {label: (lambda df, col=label: df[col]) for label in labels}
                reports = obj.tree.report(named_frames, target=targets, long_format=True, apply_rule_filter=False, feature_map=dict(meanings) if has_dictionary else None)
                for sample, table in reports.items():
                    tree_rows.extend({**row, "评估对象": title, "评估样本": sample} for row in records(table))
    if tree_rows:
        tables["树节点评估"] = tree_rows
    if not tables:
        raise ValueError("没有满足训练筛选条件的有效规则")
    write_result_workbook(Path(directory), {"tables": tables}, f"report_{name}.xlsx")
    return {key: rows[:2000] for key, rows in tables.items()}


def exploration_report(frame, reference=None, *, directory, name, features=(), group_col="", bins=10, freq="M"):
    """为上游字段生成分布、两两交叉和探索概况。

    **参数**

    :param frame: 待探索数据表。
    :param reference: 可选独立 PSI 对照表。
    :param group_col: 用于分布图分组的列名。
    :param directory: 报告输出目录。
    :param name: 执行步骤标识。
    :param features: 探索字段，最多三项。
    :param bins: 统计区间数。
    :param freq: 日期统计频率。

    **输出结果**

    探索结果表和完整 Excel 工作簿。

    **演示样例**

    .. code-block:: python

        summary = exploration_report(train, directory=output, name='explore')
    """
    from .analysis import explore_summary
    from .interactions import interactions
    from .job_reports import result_tables
    from .storage import column_kind

    fields = list(features or flow_fields.candidate_fields(frame)[:3])
    if not 1 <= len(fields) <= 3 or set(fields) - set(flow_fields.candidate_fields(frame)):
        raise ValueError("请选择一至三个可用于探索的字段")
    labels = frame.attrs.get(flow_fields.META, {}).get("labels", [])
    summary = explore_summary(frame[[*fields, *labels]], targets=labels, val_df=reference)
    interaction = interactions(frame, fields, group_col or None, bins, freq, {c: column_kind(c, frame[c]) for c in fields})
    result = {"exploration": summary, "interaction": interaction, "tables": {"字段概况": summary["summary"]}}
    write_result_workbook(Path(directory), result, f"report_{name}.xlsx")
    return {title: rows[:2000] for title, rows in result_tables(result)}
