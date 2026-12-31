"""将探索任务的快照、概况、交互分布和分箱配置编排为计算节点。"""

from . import exploration
from .execution import selected_columns
from .interactions import interactions
from .job_output import preview_table
from .task_flow import LABELS, pick


def build(add, config):
    """仅选择分析轴时计算交互分布与分箱，普通单字段探索保留相关矩阵。"""
    source = pick(config, "dataset_id", "dataset_revision")
    if config["kind"] == "interaction":
        add("interaction_source", "读取交互分析字段", source)
        add("interaction_statistics", "交互分布与关联统计", pick(config, "features", "target", "bins", "freq"))
        return

    add("explore_snapshot", "读取探索样本与概况缓存", {**source, **pick(config, "psi_dataset")})
    add("explore_summary", "字段概况", pick(config, *LABELS, scopes=("summary",)))
    if not config.get("workflow") or not config.get("features"):
        add("explore_charts", "字段分布与数值相关矩阵", pick(config, "feature", "other", "bins", "freq"))
        return

    add("explore_interaction", "分析轴分布与关联统计", pick(config, "features", "axis_options", "bins", "freq"))
    if config.get("group"):
        add("explore_group_summary", "分组字段概况", pick(config, "group", "group_time"))
    add("explore_binning", "分箱统计与趋势", pick(config, "other", scopes=("trend_plot", "pair_binning")))


def _snapshot(ctx, value, params):
    ctx.progress(10, "正在计算数据探索结果")
    config = ctx.config
    # 缓存键取决于标签和概况设置，缓存命中后的投影还取决于后续分组、分析轴和趋势设置。
    labels = pick(config, "targets", "positive_labels", "label_mode", "target", "target_order", "overdue", "dpds", "overdue_operator", "del_grey", "handle_missing_target")
    return exploration.read_exploration(
        ctx.workspace,
        params["dataset_id"],
        revision=params.get("dataset_revision"),
        psi_dataset=params.get("psi_dataset"),
        axes=config.get("features") if config.get("workflow") else None,
        group=config.get("group"),
        freq=config.get("freq", "M"),
        library_params=config.get("library_params"),
        **labels,
    )


def _summary(ctx, sample, params):
    exploration.summarize_exploration(ctx.workspace, sample, progress=ctx.progress)
    return sample


def _axes(ctx, sample, params):
    exploration.explore_axes(sample, params.get("bins", 20), params.get("freq", "M"), ctx.config.get("group_time"), params.get("axis_options"))
    return sample


def _groups(ctx, sample, params):
    exploration.summarize_groups(ctx.workspace, sample, ctx.progress)
    return sample


def _result(eda):
    combined = eda.pop("interaction", None)
    result = {"artifacts": [], "tables": {"字段概况": eda["summary"]}, "exploration": eda}
    if combined is not None:
        result["interaction"] = combined
    return result


def _binning(ctx, sample, params):
    config = ctx.config
    return _result(exploration.binned_charts(sample, params.get("other"), config.get("freq", "M"), config.get("group_time"), config.get("library_params"), ctx.progress))


def _charts(ctx, sample, params):
    return _result(exploration.single_charts(sample, params.get("feature"), params.get("other"), params.get("bins", 20), params.get("freq", "M")))


def _interaction_source(ctx, value, params):
    ctx.progress(10, "正在读取交互分析字段")
    dataset, revision = params["dataset_id"], params["dataset_revision"]
    data = ctx.workspace.read_dataset(dataset, revision, columns=selected_columns(ctx.config) or None)
    metadata = ctx.workspace.dataset_version(dataset, revision, include_examples=False)
    return data, {c["name"]: c["kind"] for c in metadata["columns"]}


def _interaction_statistics(ctx, value, params):
    data, kinds = value
    ctx.progress(35, f"已读取 {len(data):,} 行，正在计算 {len(params['features'])} 个字段的分布与交互统计")
    charts = interactions(data, params["features"], params["target"], params["bins"], params["freq"], kinds)
    first = charts["distributions"][0]
    preview_table(f"{first['feature']} / 分布", first["distribution"])
    return {"artifacts": [], "interaction": charts}


OPERATORS = {
    "explore_snapshot": _snapshot,
    "explore_summary": _summary,
    "explore_charts": _charts,
    "explore_interaction": _axes,
    "explore_group_summary": _groups,
    "explore_binning": _binning,
    "interaction_source": _interaction_source,
    "interaction_statistics": _interaction_statistics,
}
