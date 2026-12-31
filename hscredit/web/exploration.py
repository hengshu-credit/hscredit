"""按数据版本与标签配置持久化字段概况，供接口和独立任务进程复用。"""

import hashlib
import json
import os
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from uuid import uuid4

import pandas as pd

from .parameters import validate_library_params
from .analysis import explore_charts, explore_summary, numeric_correlation
from .dictionary_labels import apply_summary_labels, feature_map
from .explore_time import exploration_offset
from .interactions import exploration_group_labels, interaction_axes, interactions
from .exploration_binning import build_exploration_binning
from .job_output import preview_table
from .targets import iter_labels, label_map, overdue_options, preview_counts, source_columns, validate_columns


def bind_psi_dataset(workspace, source, binding, excluded):
    """锁定对照表版本，仅投影两个样本共有的分析字段。"""
    if binding["id"] == source["id"]:
        raise ValueError("请选择与分析样本不同的 PSI 对照样本")
    comparison = workspace.dataset_version(binding["id"], binding.get("revision"), include_examples=False)
    features = {c["name"] for c in source["columns"]}.difference(excluded)
    shared = [c["name"] for c in comparison["columns"] if c["name"] in features]
    if not shared:
        raise ValueError(f"PSI 对照样本「{workspace.subsets.display_path(comparison)}」与分析样本没有可比较的同名特征")
    return {"id": comparison["id"], "revision": comparison.get("revision", 1)}, shared


def explore_dataset(workspace, identifier, feature=None, other=None, bins=20, targets=None, positive_labels=None, *, revision=None, freq="M", label_mode="target", target=None, target_order=None, tag=None, operator=None, dpd=None, overdue=None, dpds=None, overdue_operator=">", del_grey=False, handle_missing_target="drop", psi_dataset=None, summary_only=False, include_target_fields=False, axes=None, group=None, group_time=None, library_params=None, axis_options=None, progress=None):
    """同步预览复用画布各阶段的计算，仅读取概况时无需启动图表与分箱。"""
    if any(value is not None for value in (tag, operator, dpd)):
        label_mode = "overdue"
        overdue = [tag] if isinstance(tag, str) else list(tag or [])
        dpds = [dpd] if isinstance(dpd, (int, float, str)) and not isinstance(dpd, bool) else list(dpd or [])
        overdue_operator = operator or ">"
    labels = dict(targets=targets, positive_labels=positive_labels, label_mode=label_mode, target=target, target_order=target_order, overdue=overdue, dpds=dpds, overdue_operator=overdue_operator, del_grey=del_grey, handle_missing_target=handle_missing_target)
    sample = read_exploration(workspace, identifier, revision=revision, freq=freq, psi_dataset=psi_dataset, summary_only=summary_only, include_target_fields=include_target_fields, axes=axes, group=group, library_params=library_params, **labels)
    summarize_exploration(workspace, sample, summary_only=summary_only, progress=progress)
    if summary_only:
        return sample.summary
    if not axes:
        return single_charts(sample, feature, other, bins, freq)
    explore_axes(sample, bins, freq, group_time, axis_options)
    if sample.groups is not None:
        summarize_groups(workspace, sample, progress)
    return binned_charts(sample, other, freq, group_time, library_params, progress)


@dataclass
class ExplorationSample:
    """同一次探索的版本快照、缓存与中间统计，数据帧仅在工作进程内传递。"""

    metadata: dict
    data: Optional[pd.DataFrame]
    config: dict
    options: dict
    axes: Optional[list]
    group: Optional[str]
    shared: list
    path: Path
    summary: Optional[dict]
    columns: Optional[list] = None
    groups: Optional[pd.Series] = None
    charts: Optional[dict] = None


def read_exploration(workspace, identifier, *, revision=None, freq="M", targets=None, positive_labels=None, label_mode="target", target=None, target_order=None, overdue=None, dpds=None, overdue_operator=">", del_grey=False, handle_missing_target="drop", psi_dataset=None, summary_only=False, include_target_fields=False, axes=None, group=None, library_params=None):
    """按版本和标签读取概况缓存，命中后仅投影图表、分组和趋势所需字段。"""
    exploration_offset(freq)
    metadata = workspace.dataset_version(identifier, revision, include_examples=False)
    version = metadata.get("revision", 1)
    config = {"format": 2, "revision": version, "targets": targets or [], "positive_labels": positive_labels or {}}
    options = {} if handle_missing_target == "drop" else {"handle_missing_target": handle_missing_target}
    if label_mode == "overdue":
        options.update(label_mode=label_mode, overdue=overdue or [], dpds=dpds or [], overdue_operator=overdue_operator, del_grey=del_grey)
        config.update(targets=[], positive_labels={})
    elif isinstance(target, dict):
        options.update(target=target, target_order=target_order or list(target), del_grey=del_grey)
    if library_params:
        validate_library_params({"kind": "explore", "library_params": library_params})
        options["summary_params"] = library_params.get("summary", {})
    config.update(options)
    if include_target_fields:
        # 管理页保留所有字段，与仅含预测变量的探索摘要分开缓存。
        config["include_target_fields"] = True
    shared = []
    if psi_dataset:
        excluded = source_columns(dict(kind="explore", **config))
        config["psi_dataset"], shared = bind_psi_dataset(workspace, metadata, psi_dataset, excluded)
    key = hashlib.sha256(json.dumps(config, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
    if metadata.get("storage") == "indices":
        directory = workspace.subsets.directory(metadata["root_id"], metadata["generation"]) / "summary-cache" / identifier
    else:
        directory = workspace.path("datasets", identifier) / "summary-cache"
    # Windows 下子集的版本目录可能使完整缓存路径超过 MAX_PATH，临时文件和最终文件共用长路径。
    if os.name == "nt":
        absolute = os.path.abspath(directory)
        if len(absolute) + len(key) + 6 >= 260 and not absolute.startswith("\\\\?\\"):
            directory = Path("\\\\?\\UNC\\" + absolute[2:] if absolute.startswith("\\\\") else "\\\\?\\" + absolute)
    path = directory / f"{key}.json"
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, PermissionError, json.JSONDecodeError):
        summary = None
    data = None
    config["kind"] = "explore"
    if summary is None or not summary_only:
        fields = None
        if summary is not None and axes:
            fields = list(dict.fromkeys(c for c in [*axes, group, *_trend_fields(library_params), *source_columns(config)] if c))
        data = workspace.read_snapshot_columns(metadata, fields)
    return ExplorationSample(metadata, data, config, options, axes, group, shared, path, summary)


def summarize_exploration(workspace, sample, *, summary_only=False, progress=None):
    """计算并缓存全样本概况；字典、分组及图表只影响当前结果。"""
    metadata, data, config = sample.metadata, sample.data, sample.config
    summary = sample.summary
    reused = summary is not None
    if not reused:
        options, path = sample.options, sample.path
        directory = path.parent
        if progress:
            progress(15, f"已读取 {len(data):,} 行、{len(data.columns)} 列，正在计算字段概况")
        if config.get("psi_dataset"):
            bound = config["psi_dataset"]
            options["val_df"] = workspace.read_dataset(bound["id"], bound["revision"], columns=sample.shared)
        # 只缓存统计结果。编辑字典不会改变数据版本，也无需重算整张宽表。
        if metadata.get("dictionary"):
            options["include_dictionary"] = False
        if config.get("include_target_fields"):
            summary = _all_field_summary(data, config, options, metadata.get("duplicates"))
        else:
            summary = explore_summary(data, config["targets"], config["positive_labels"], duplicates=metadata.get("duplicates"), **options)
        directory.mkdir(parents=True, exist_ok=True)
        # 每次写入使用独立临时文件，完成后才发布，停止任务不会留下半份缓存。
        temporary = directory / f"{uuid4().hex}.tmp"
        try:
            temporary.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            # Windows 可能拒绝替换其他进程正在读取的缓存，本次任务仍使用已算出的摘要。
            with suppress(PermissionError):
                temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if not summary_only and sample.axes and sample.group:
        sources = source_columns(config)
        _add_label_fields(summary, data, [name for name in sample.axes if name in sources], config.get("summary_params", {}))
        # 仅分组统计需要字典注解前的列结构，旧版单字段摘要可以没有列元数据。
        sample.columns = summary["summary_columns"]
    sample.summary = apply_summary_labels(summary, metadata)
    if summary_only:
        return
    if metadata.get("dictionary_revision"):
        # 记录实际取用的字典版本，页面恢复历史任务时据此判断概况和报告能否复用。
        sample.summary["dictionary_revision"] = metadata["dictionary_revision"]
    if progress:
        preview_table("字段概况", sample.summary["summary"])
        action = "已复用" if reused else "已计算"
        progress(55, f"{action} {summary['rows']:,} 行样本的字段概况，正在计算分布与关联统计")


def explore_axes(sample, bins, freq, group_time, axis_options):
    """按分析轴计算交互分布，分组标签在整份样本上只确定一次。"""
    kinds = {c["name"]: c["kind"] for c in sample.metadata["columns"]}
    sample.groups = exploration_group_labels(sample.data, sample.group, group_time, kinds)
    sample.charts = interactions(sample.data, sample.axes, sample.group, bins, freq, kinds, axis_options=axis_options, group_labels=sample.groups)
    sample.charts["target_counts"] = list(preview_counts(sample.data, sample.config))


def summarize_groups(workspace, sample, progress):
    """按当前分组重算所选字段统计，概况缓存命中时补读 PSI 对照列。"""
    if progress:
        progress(65, "正在按分组计算所选字段统计")
    reference = sample.options.get("val_df")
    bound = sample.config.get("psi_dataset")
    if bound and reference is None:
        common = [name for name in sample.axes if name in sample.shared]
        if common:
            reference = workspace.read_dataset(bound["id"], bound["revision"], columns=common)
    _add_group_summaries(sample.summary, sample.columns, sample.data, sample.axes, sample.config, sample.groups, reference)


def binned_charts(sample, other, freq, group_time, library_params, progress):
    """生成趋势、标签与二维分箱统计，合并对应的交互分布。"""
    if progress:
        progress(75, "正在生成分箱统计")
    binning = build_exploration_binning(
        sample.data,
        sample.axes,
        sample.config,
        group=sample.group,
        group_labels=sample.groups if group_time is not None else None,
        freq=freq,
        library_params=library_params,
    )
    return {**sample.summary, "other": other, **sample.charts["distributions"][0], "interaction": sample.charts, "binning": binning}


def single_charts(sample, feature, other, bins, freq):
    """单字段模式保留散点图、数值相关矩阵与字典列名。"""
    data = sample.data
    kind = next((c["kind"] for c in sample.metadata["columns"] if c["name"] == feature), None)
    names = feature_map(data, [feature, other])
    return {**sample.summary, **explore_charts(data, feature, other, bins, freq=freq, feature_kind=kind), "correlation": numeric_correlation(data), **({"feature_map": names} if names else {})}


def selected_field_summary(workspace, identifier, revision, features, labels, psi_dataset=None, library_params=None, group=None, group_time=None):
    """按所选字段投影版本快照，复用任务的标签、坏样本及 PSI 口径计算预览统计。"""
    source = workspace.dataset_version(identifier, revision, include_examples=False)
    sources = source_columns(dict(labels, kind="explore"))
    validate_library_params({"kind": "explore", "library_params": library_params or {}})
    params = (library_params or {}).get("summary", {})
    dimensions = [params[k] for k in ("date", "group") if isinstance(params.get(k), str) and params[k]]
    if group in features:
        raise ValueError("分组标签不能同时作为探索字段")
    columns = list(dict.fromkeys([*features, *sources, *dimensions, *([group] if group else [])]))
    kinds = {c["name"]: c["kind"] for c in source["columns"]}
    if len(set(features)) != len(features) or set(columns) - set(kinds):
        raise ValueError("请选择数据集中存在且不重复的分析字段")
    data = workspace.read_dataset(identifier, revision, columns=columns)
    groups = exploration_group_labels(data, group, group_time, kinds)
    predictors = [f for f in features if f not in sources]
    reference = None
    if psi_dataset and predictors:
        bound, shared = bind_psi_dataset(workspace, source, psi_dataset, sources)
        common = [f for f in predictors if f in shared]
        if common:
            reference = workspace.read_dataset(bound["id"], bound["revision"], columns=common)
        else:
            raise ValueError("PSI 对照样本缺少所选分析字段")
    result = explore_summary(data, **labels, val_df=reference, summary_params=params, features=predictors, include_dictionary=False) if predictors else None
    target_axes = [f for f in features if f in sources]
    result = _add_label_fields(result, data, target_axes, params)
    columns = result["summary_columns"]
    result = apply_summary_labels({"summary": result["summary"], "summary_columns": columns}, source)
    if groups is not None:
        _add_group_summaries(result, columns, data, features, dict(labels, kind="explore", summary_params=params), groups, reference)
    return result


def _all_field_summary(data, config, options, duplicates):
    """按当前数据集的有效目标计算非来源字段，保留所有原始列及其顺序。"""
    sources = source_columns(dict(config, kind="explore"))
    validate_columns(data, sources)
    predictors = [name for name in data if name not in sources]
    if not predictors:
        return explore_summary(data, duplicates=duplicates, include_dictionary=False)
    summary = explore_summary(data, config["targets"], config["positive_labels"], features=predictors, duplicates=duplicates, evaluation=True, **options)
    _add_label_fields(summary, data, sources, config.get("summary_params", {}), keep_psi=True)
    field = _summary_keys(summary["summary_columns"])[0]
    order = {name: index for index, name in enumerate(data)}
    summary["summary"].sort(key=lambda row: order[row[field]])
    return summary


def _add_label_fields(result, data, target_axes, params, *, keep_psi=False):
    """标签源也可以放在分析轴上。只为这些字段补基础统计，监督效果列保持空值。"""
    if target_axes:
        distribution = {key: params[key] for key in ("percentiles", "percentile_share") if key in params}
        basic = explore_summary(data[target_axes], summary_params=distribution, include_dictionary=False)
        if result is None:
            result = basic
        else:
            mapping = {}
            for col in result["summary_columns"]:
                if "children" not in col:
                    mapping[col["label"]] = col["key"]
                elif col["label"] in {"统计详情", "分布详情"}:
                    mapping.update({c["label"]: c["key"] for c in col["children"]})
            excluded = {"IV", "KS", "AUC", "趋势"}
            if not keep_psi:
                excluded.add("PSI")
            result["summary"].extend({key: row.get(metric) for metric, key in mapping.items() if metric not in excluded and not metric.endswith("重要性")} for row in basic["summary"])
    return result


def _summary_keys(columns):
    return [child["key"] for col in columns for child in col.get("children", [col])]


def _add_group_summaries(result, raw_columns, data, features, config, groups, reference):
    """只投影所选字段，按组重算分布和标签指标；同一对照样本始终使用固定版本。"""
    params = config.get("summary_params", {})
    sources = source_columns(config)
    predictors = [name for name in features if name not in sources]
    target_axes = [name for name in features if name in sources]
    dimensions = [params[key] for key in ("group", "date") if isinstance(params.get(key), str) and params[key]]
    data = data[list(dict.fromkeys([*features, *sources, *dimensions]))]
    # 既有标签只在全集确定坏样本取值和缺失口径，组内允许单类及全缺失。外部向量按行位置同步切片。
    overdue = config.get("label_mode") == "overdue"
    labels = {} if overdue or not predictors else label_map(data, config)
    options = dict(label_mode="overdue", **overdue_options(data, config)) if overdue else {}
    # 仅复用同一数据版本的字典列。小样本缺失的指标（如不足 100 行时的随机 PSI）按总表列顺序补空。
    keys = _summary_keys(result["summary_columns"])
    dictionary_keys = set(keys).difference(_summary_keys(raw_columns))
    dictionary = {row[keys[0]]: {key: row[key] for key in dictionary_keys} for row in result["summary"] if row[keys[0]] in features}
    if config.get("psi_dataset") and (reference is None or not any(name in reference for name in predictors)):
        # 完整任务可能只有非分析轴字段存在于对照样本，不能用随机拆分 PSI 替代。
        reference = None
        params = dict(params, psi_method="group", group=None)
    rows = []
    for name, positions in groups.groupby(groups, observed=True).indices.items():
        sample = data.iloc[positions]
        if labels:
            options = {"target": {key: values.iloc[positions] for key, values in labels.items()}}
        if predictors:
            subset = explore_summary(sample, **options, val_df=reference, summary_params=params, features=predictors, include_dictionary=False)
        else:
            subset = {"summary": [], "summary_columns": raw_columns}
        _add_label_fields(subset, sample, target_axes, params)
        aligned = []
        for row in subset["summary"]:
            row.update(dictionary[row[keys[0]]])
            aligned.append({key: row.get(key) for key in keys})
        rows.append({"name": str(name), "summary": aligned})
    result["grouped_summary"] = rows


def _trend_fields(library_params):
    """首次读取、命中缓存和切换历史标签都投影同一组趋势辅助列。"""
    options = library_params or {}
    summary = options.get("summary", {})
    return [name for name in (summary.get("date"), summary.get("group"), options.get("trend_plot", {}).get("sort_by")) if name]


def preview_exploration(workspace, identifier, revision, features, group, bins, freq, labels, target=None, population="valid", pivot=None, axis_options=None, library_params=None, group_time=None):
    """仅从指定版本读取当前预览所需的列。"""
    from .pivot import frame_pivot, pivot_fields

    exploration_offset(freq)
    validate_library_params({"kind": "explore", "library_params": library_params or {}})
    metadata = workspace.dataset_version(identifier, revision, include_examples=False)
    kinds = {item["name"]: item["kind"] for item in metadata["columns"]}
    validate_columns(kinds, features + ([group] if group else []))
    fields = list(dict.fromkeys([*features, *([group] if group else []), *_trend_fields(library_params), *source_columns(labels)]))
    validate_columns(kinds, fields)
    data = workspace.read_dataset(identifier, revision, columns=fields)
    label_source = data
    axes = interaction_axes(data, features, kinds, axis_options)
    group_labels = exploration_group_labels(data, group, group_time, kinds)
    if pivot is not None:
        target, population = pivot.target, pivot.population
    outcomes = None
    if target is not None:
        outcomes = target_outcomes(data, labels, target, population)
        data = data.loc[outcomes.index]
    if pivot is not None:
        interaction = {"axes": axes, "target": group}
        pivot_fields(interaction, pivot)
        return frame_pivot(data, interaction, bins, pivot, group_labels=group_labels)
    chart = interactions(data, features, group, bins, freq, axis_definitions=axes, outcomes=outcomes, group_labels=group_labels)
    binning = build_exploration_binning(
        data,
        features,
        labels,
        group=group,
        group_labels=group_labels if group_time is not None else None,
        freq=freq,
        library_params=library_params,
        only_label=target,
        label_source=label_source,
    )
    if target is None:
        chart["target_counts"] = list(preview_counts(data, labels))
    chart["binning"] = binning
    return chart


def target_outcomes(data, config, name, population):
    """按已运行任务的目标口径筛选，保留该标签自己的有效样本。"""
    label = next(iter_labels(data, config, name), None)
    if label is None:
        raise ValueError("请选择本次分析已配置的目标标签")
    _, values = label
    mask = values.notna() if population == "valid" else values.eq({"good": 0, "bad": 1}[population])
    return values.loc[mask]


def target_sample(data, config, name, population):
    return data.loc[target_outcomes(data, config, name, population).index]


def explore_target_view(workspace, job, name=None, population="valid"):
    """历史任务也从绑定的数据版本读取，切换标签无需重新提交任务。"""
    config = job["config"]
    chart = (job.get("result") or {}).get("interaction")
    if config.get("kind") != "explore" or not chart:
        raise ValueError("请选择已完成的数据探索任务")
    fields = list(source_columns(config))
    axes = [axis["name"] for axis in chart["axes"]]
    group = chart.get("target")
    fields.extend(_trend_fields(config.get("library_params")))
    if name is None and "target_counts" in chart:
        return chart["target_counts"]
    # 保留一个分析轴也能为只由标签向量定义的旧任务恢复原样本索引。
    if name is not None:
        fields.extend(axes)
        if group:
            fields.append(group)
    data = workspace.read_dataset(job["dataset_id"], job["dataset_revision"], columns=list(dict.fromkeys(fields)) or axes[:1])
    if name is None:
        return list(preview_counts(data, config))
    outcomes = target_outcomes(data, config, name, population)
    group_labels = exploration_group_labels(data, group, config.get("group_time"))
    label_source = data
    filtered = data.loc[outcomes.index]
    result = interactions(filtered, axes, group, config["bins"], config.get("freq", "M"), axis_definitions=chart["axes"], outcomes=outcomes, group_labels=group_labels)
    result["binning"] = build_exploration_binning(
        filtered,
        axes,
        dict(config, kind="explore"),
        group=group,
        group_labels=group_labels if config.get("group_time") is not None else None,
        freq=config.get("freq", "M"),
        library_params=config.get("library_params"),
        only_label=name,
        label_source=label_source,
    )
    return result
