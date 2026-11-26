"""画布业务算子。各输入独立保留样本和标签口径，报告共用平台原生工作簿。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import flow_fields
from .analysis import display_table
from .job_reports import _report_sheet, write_result_workbook
from .storage import records


def mine_tree_rules(data, *, mode="binary", max_depth=3, min_samples_leaf=20, min_lift=1.0, top_n=5, tree_edits=(), seed=42):
    """按顺序应用手工分裂与剪枝。两个输出分别提供完整叶规则和按训练 LIFT 选出的有效规则。"""
    from hscredit.report.mining import ManualTreeExtractor, MultiwayTreeExtractor
    from .flow_operators import Rules, Samples
    from .workflows import apply_tree_edits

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
    options = dict(target=target, features=features, max_depth=max_depth, min_samples_leaf=min_samples_leaf, n_jobs=1)
    tree = ManualTreeExtractor(**options, random_state=seed) if mode == "binary" else MultiwayTreeExtractor(**options)
    tree.fit(frame)
    apply_tree_edits(tree, frame, mode, tree_edits)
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
    return {"all": Rules(samples, leaves), "out": Rules(samples, [row[2] for row in ranked[:top_n]])}


def _labels(frame):
    meta = frame.attrs.get(flow_fields.META, {})
    if not meta.get("labels") or meta.get("task_type") != "classification":
        raise ValueError("请为每份数据连接分类标签定义")
    return meta["labels"]


def _input_names(values, input_names):
    if not input_names:
        return [f"输入 {i}" for i in range(1, len(values) + 1)]
    if len(input_names) != len(values) or len(set(input_names)) != len(values):
        raise ValueError("每个输入端口须有独立的名称")
    return input_names


def feature_batch_report(*frames, directory, name, input_names=(), group_col="", features=(), bins=5, method="quantile",
                         corr=False, pictures=("bin",), freq="M", margins=False, long_format=False, dropna=False):
    """每份输入、每个客群独立分箱分析，按工作表写入同一份原生 Excel。"""
    from hscredit.excel import ExcelWriter
    from hscredit.report import auto_feature_analysis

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
                result = auto_feature_analysis(subset, features=fields, target=target, save=writer, sheet=sheet,
                    date=roles.get("date"), amount=roles.get("amount"), corr=corr, pictures=list(pictures),
                    margins=margins, dropna=dropna, long_format=long_format, freq=freq,
                    bin_params=dict(method=method, max_n_bins=bins, min_n_bins=1, min_bin_size=1),
                    output_dir=str(Path(figures) / str(len(summary))), n_jobs=1, show_progress=False, mode="strict", return_result=True)
                result.ensure_publishable()
                summary.append({"输入样本":source, "客群":None if pd.isna(group) else str(group), "工作表":sheet.title, "样本数":len(subset)})
        if not summary:
            raise ValueError("没有可分析的样本")
    return {"报告目录":summary}


def comparison_report(*inputs, directory, name, input_names=()):
    """对已拟合模型、规则逐样本逐标签评估。阈值和规则均沿用上游训练结果。"""
    from hscredit.core.metrics.classification import auc, ks
    from hscredit.core.models._contracts import positive_probability
    from .flow_operators import Rules

    named = list(zip(_input_names(inputs, input_names), inputs))
    frames = [(key, value) for key, value in named if isinstance(value, pd.DataFrame)]
    artifacts = [(key, value) for key, value in named if not isinstance(value, pd.DataFrame)]
    if not frames or not artifacts:
        raise ValueError("请至少连接一份评估数据和一个模型或规则")
    metrics, effects = [], []
    for sample, frame in frames:
        labels = _labels(frame)
        for title, artifact in artifacts:
            rules = artifact.items if isinstance(artifact, Rules) else artifact.rules
            if not isinstance(artifact, Rules):
                X = frame[artifact.samples.features] if not rules else frame
                probability = np.asarray(positive_probability(artifact.model.predict_proba(X), getattr(artifact.model, "classes_", None), positive_class=1))
            masks = [(rule, np.asarray(rule.predict(frame), dtype=bool)) for rule in rules]
            for label in labels:
                valid = frame[label].notna().to_numpy()
                y = frame.loc[valid, label].to_numpy(dtype=int)
                base = {"评估样本":sample, "评估对象":title, "标签":label, "样本总数":len(frame), "有效样本数":len(y), "坏样本数":int(y.sum())}
                if not isinstance(artifact, Rules):
                    score = probability[valid]
                    both = len(np.unique(y)) == 2
                    metrics.append({**base, "AUC":float(auc(y, score)) if both else None, "KS":float(ks(y, score)) if both else None})
                for rule, hit in masks:
                    selected = y[hit[valid]]
                    rate = float(selected.mean()) if len(selected) else None
                    effects.append({**base, "规则名称":rule.name, "执行表达式":rule.expr, "命中样本数":len(selected),
                                   "命中率":len(selected)/len(y) if len(y) else None, "命中坏样本数":int(selected.sum()), "命中坏率":rate,
                                   "LIFT":rate / float(y.mean()) if rate is not None and y.sum() else None})
    tables = {key:rows for key,rows in [("模型与策略对比",metrics),("逐规则评估",effects)] if rows}
    if not tables:
        raise ValueError("没有满足训练筛选条件的有效规则")
    write_result_workbook(Path(directory), {"tables":tables}, f"report_{name}.xlsx")
    return {key: rows[:2000] for key, rows in tables.items()}


def exploration_report(frame, *, directory, name, features=(), bins=10, freq="M"):
    """复用页面统计与交互计算，为上游字段生成分布、两两交叉和探索概况。"""
    from .analysis import explore_summary
    from .interactions import interactions
    from .job_reports import result_tables

    fields = list(features or flow_fields.candidate_fields(frame)[:3])
    if not 1 <= len(fields) <= 3 or set(fields) - set(flow_fields.candidate_fields(frame)):
        raise ValueError("请选择一至三个可用于探索的字段")
    labels = frame.attrs.get(flow_fields.META, {}).get("labels", [])
    summary = explore_summary(frame[[*fields, *labels]], targets=labels)
    interaction = interactions(frame, fields, None, bins, freq, {})
    result = {"exploration":summary, "interaction":interaction, "tables":{"字段概况":summary["summary"]}}
    write_result_workbook(Path(directory), result, f"report_{name}.xlsx")
    return {title:rows[:2000] for title,rows in result_tables(result)}
