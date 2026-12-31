"""将策略挖掘与规则集任务编排为按训练样本拟合、跨样本评估的画布。"""

from . import analysis, workflows
from .execution import selected_columns
from .form_catalog import BINNING, DIMENSIONS
from .task_flow import LABELS, pick


def build(add, config):
    """按策略模式选用不同的候选规则节点，保留旧版批量分箱入口。"""
    source = pick(config, "dataset_id", "dataset_revision", "test_dataset", "evaluation_datasets", "features", "sample_key")
    if config["kind"] == "ruleset":
        add("strategy_samples", "读取规则集评估样本", source)
        add("ruleset_combine", "按顺序组合规则", pick(config, "selected_rules", "rule_logic"))
        add("ruleset_report", "评估单规则、组合与增量效果", pick(config, *LABELS, *BINNING, *DIMENSIONS, scopes=("binning", "rule_report", "ruleset_analysis", "swap_report")))
        add("ruleset_export", "导出规则集和预测模型", pick(config, "rule_name"))
        return

    labels = pick(config, *LABELS)
    bins = pick(config, *BINNING, scopes=("binning",))
    if not config.get("workflow"):
        add("strategy_snapshot", "读取分析样本", source)
        add("strategy_sample", "绑定训练标签", labels)
        add("strategy_bin_report", "生成分箱报告", bins)
        if config["mining"]:
            add("strategy_mine", "筛选规则并评估规则集", pick(config, "mining", "min_lift", "min_samples", "top_n"))
        add("strategy_images", "登记报告图片", {})
        return

    add("strategy_samples", "读取训练与评估样本", source)
    add("strategy_labels", "绑定主标签与评估标签", labels)
    add("strategy_bins", "在训练集拟合分箱", bins)
    mode = config["strategy_mode"]
    if mode == "single":
        add("strategy_single", "从单变量分箱提取规则", pick(config, "strategy_mode"))
    elif mode == "pair":
        add("strategy_pair", "拟合二维分箱并提取区域规则", pick(config, "strategy_mode", scopes=("pair_binning",)))
        add("strategy_pair_report", "评估二维分箱与网格分布", pick(config, scopes=("pair_plot",)))
    else:
        name = {"binary": "二叉树", "multiway": "多叉树"}[mode]
        tree = pick(config, "strategy_mode", "tree_depth", "tree_min_samples", "tree_edits", "tree_node_order", "random_state", scopes=(f"{mode}_tree",))
        add(f"strategy_{mode}", f"拟合{name}并回放手工调整", tree)
        add("strategy_tree_report", "评估树规则与叶节点分箱", pick(config, scopes=("tree_report", "tree_plot")))
    add("strategy_features", "评估分箱、标签与稳定性", pick(config, *DIMENSIONS, scopes=("bin_table", "bin_plot", "target_plot", "trend_plot")))
    add("strategy_candidates", "评估候选规则并导出结果", {})


def _samples(ctx, value, params):
    return workflows.bound_frames(ctx.workspace, ctx.config)


def _snapshot(ctx, value, params):
    return ctx.workspace.read_dataset(params["dataset_id"], params.get("dataset_revision"), columns=selected_columns(ctx.config) or None)


def _sample(ctx, data, params):
    return analysis._strategy_sample(data, ctx.config)


def _bin_report(ctx, sample, params):
    return sample, analysis._strategy_bin_report(sample, params, ctx.directory, ctx.progress)


def _mine(ctx, value, params):
    sample, report = value
    analysis._mine_strategy_rules(sample, report, ctx.config, ctx.directory, ctx.progress)
    return value


def _images(ctx, value, params):
    _, report = value
    return analysis._strategy_result(report, ctx.directory)


OPERATORS = {
    "strategy_samples": _samples,
    "strategy_labels": workflows._strategy_labels,
    "strategy_bins": workflows._strategy_bins,
    "strategy_single": workflows._single_rules,
    "strategy_pair": workflows._pair_rules,
    "strategy_pair_report": workflows._pair_report,
    "strategy_binary": workflows._tree_rules,
    "strategy_multiway": workflows._tree_rules,
    "strategy_tree_report": workflows._tree_report,
    "strategy_features": workflows._feature_sections,
    "strategy_candidates": workflows._evaluate_candidates,
    "ruleset_combine": workflows._combine_rules,
    "ruleset_report": workflows._evaluate_ruleset,
    "ruleset_export": workflows._export_ruleset,
    "strategy_snapshot": _snapshot,
    "strategy_sample": _sample,
    "strategy_bin_report": _bin_report,
    "strategy_mine": _mine,
    "strategy_images": _images,
}
