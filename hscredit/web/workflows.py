"""策略工作流：训练集拟合、跨样本评估和可部署规则制品。"""

import json
from dataclasses import dataclass, field, replace
from functools import reduce
from itertools import islice

import joblib
import numpy as np
import pandas as pd

from .deployment import export_model, rules_document
from .dictionary_labels import bin_options, report_dictionary, rule_options, swap_options, with_feature_map
from .execution import selected_columns, reject_shared_vectors, rule_fields
from .analysis import display_table, labeled_data
from .exploration_binning import BIN_METRICS, pair_distributions
from .parameters import binning_params, library_options
from .targets import label_map
from .storage import records, write_json
from .strategy_bins import PAIR_GRID_KEYS, strategy_bin_tables
from .tree_preview import tree_preview
from .job_output import preview_table


def bound_frames(workspace, config):
    """读取提交时锁定的数据版本，名称使用角色和标识避免覆盖同名样本。"""
    primary_role = "主评估样本" if config.get("kind") == "ruleset" else "训练集"
    bindings = [(primary_role, {"id": config["dataset_id"], "revision": config["dataset_revision"]})]
    if config.get("test_dataset"):
        bindings.append(("测试集", config["test_dataset"]))
    bindings.extend((f"评估集{i + 1}", item) for i, item in enumerate(config.get("evaluation_datasets", [])))
    reject_shared_vectors(config, len(bindings) > 1)
    frames = {}
    for i, (role, item) in enumerate(bindings):
        meta = workspace.dataset_version(item["id"], item["revision"], include_examples=False)
        fields = selected_columns(config, training=i == 0)
        frames[f"{role} · {meta['name']}"] = workspace.read_dataset(item["id"], item["revision"], columns=fields or None)
    return frames


class ReportBundle:
    """登记公共报告计算产生的表格与图片。"""

    def __init__(self, directory, prefix=""):
        self.prefix = prefix
        self.directory, self.tables, self.images, self.artifacts = directory, {}, [], []
        self.table_headers = {}

    def table(self, title, value):
        if isinstance(value, dict):
            for name, table in value.items():
                self.table(f"{title} / {name}", table)
        elif isinstance(value, pd.DataFrame):
            headers = {}
            self.tables[title] = display_table(value, headers=headers)
            if headers:
                self.table_headers[title] = headers
            preview_table(title, self.tables[title])

    def plot(self, title, draw, *, dpi=110):
        from matplotlib import pyplot as plt

        value = draw()
        fig = value if hasattr(value, "savefig") else value.figure if hasattr(value, "figure") else plt.gcf()
        filename = f"{self.prefix}figure_{len(self.images)}.png"
        fig.savefig(self.directory / filename, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        self.images.append({"title": title, "file": filename})
        self.artifacts.append(filename)

    def configured_plot(self, caption, config, scope, draw, *args, **defaults):
        """图形函数负责构图，导出时沿用同一组参数的分辨率。"""
        options = {**defaults, **library_options(config, scope)}
        self.plot(caption, lambda: draw(*args, **options), dpi=options.get("dpi", 110))

    def workbook(self, filename):
        """预览实际 Excel 工作表，包括原报告内嵌图片，保持报告章节顺序。"""
        from openpyxl import load_workbook
        from contextlib import closing
        from .job_reports import sheet_images

        with closing(load_workbook(self.directory / filename, read_only=True, data_only=True)) as book:
            for sheet in book:
                # 大表和大批内嵌图片由工作簿阅读器分页读取，避免复制数百万个空单元格和整套 PNG。
                if (sheet.max_column or 0) * min(sheet.max_row or 0, 2000) > 100000:
                    continue
                images = sheet_images(book, sheet)
                if len(images) > 200:
                    continue
                rows = list(islice(sheet.values, 2000))
                self.tables[f"报告预览 / {filename} / {sheet.title}"] = display_table(pd.DataFrame(rows).dropna(axis=1, how="all").rename(columns=lambda c: f"列{c + 1}"))
                for image, _ in images:
                    name = f"{self.prefix}report_image_{len(self.images)}.png"
                    (self.directory / name).write_bytes(book._archive.read(image))
                    self.images.append({"title": f"报告预览 / {filename} / {sheet.title}", "file": name})
                    self.artifacts.append(name)
        self.artifacts.append(filename)

    def result(self, **extra):
        return {"tables": self.tables, "table_headers": self.table_headers, "images": self.images, "artifacts": self.artifacts, **extra}


def rule_payload(rule):
    return {"name": rule.name or "新规则", "expression": rule.expr}


def single_sections(bundle, frames, labels_by_dataset, config, binner, feature):
    from hscredit.report import feature_bin_stats
    from hscredit.core.viz import bin_plot, bin_trend_plot, bin_overdues_plot
    from hscredit.utils.dates import date_groups

    rules = binner.export_rules()
    for name, frame in frames.items():
        prefix = f"{name} / {feature}"
        targets = labels_by_dataset[name]
        options = bin_options(library_options(config, "bin_table"), frame, [feature])
        desc = options.get("desc")
        table = feature_bin_stats(frame, feature=feature, target=targets, binner=binner, n_jobs=1, **options)
        bundle.table(f"{prefix} / 单变量分箱表", table)
        if config.get("amount"):
            bundle.table(f"{prefix} / 金额口径分箱表", feature_bin_stats(frame, feature=feature, target=targets, binner=binner, amount=config["amount"], n_jobs=1, **options))
        single_table = feature_bin_stats(frame, feature=feature, target=next(iter(targets.values())), binner=binner, n_jobs=1, **options)
        bundle.configured_plot(f"{prefix} / 分箱图", config, "bin_plot", bin_plot, single_table, desc=desc or "")
        if len(targets) > 1:
            bundle.configured_plot(f"{prefix} / 多标签分箱图", config, "target_plot", bin_overdues_plot, bin_table=table, n_jobs=1, title=f"{desc} 多标签分箱" if desc else None)
        for key, label in [("date", "时间趋势"), ("group", "分组趋势")]:
            if config.get(key):
                # 每个标签独立计算；完整多标签时间/分组图放在同一字段面板下。
                for target, values in targets.items():
                    plotted = frame.copy()
                    plot_target = target
                    while plot_target in {feature, config[key]}:
                        plot_target = "_" + plot_target
                    plotted[plot_target] = values
                    bundle.configured_plot(f"{prefix} / {label}分箱图 / {target}", config, "trend_plot", bin_trend_plot, plotted, feature, plot_target, **{key: config[key]}, freq=config["freq"], rules=rules, n_jobs=1, bin_params={"min_bin_size": 1}, title=f"{desc} {label} · {target}" if desc else None)

                if len(targets) > 1:
                    dimension = frame[config[key]]
                    if key == "date":
                        dimension = date_groups(pd.to_datetime(dimension, errors="coerce", utc=True).dt.tz_localize(None), config["freq"])
                    for group_name, subset in frame.groupby(dimension, sort=True, observed=True, dropna=False):
                        title = "多标签时间趋势分箱图" if key == "date" else "分组多标签分箱图"
                        group_table = feature_bin_stats(subset, feature=feature, target={n: y.loc[subset.index] for n, y in targets.items()}, binner=binner, n_jobs=1, **options)
                        bundle.configured_plot(f"{prefix} / {title} / {group_name}", config, "target_plot", bin_overdues_plot, bin_table=group_table, n_jobs=1, title=f"{desc or feature} · {group_name}")


def _split_multiway_missing(tree, training, node, feature, grow):
    """用当前节点的非缺失值构造一个普通组，独立缺失分支始终在右侧。"""
    from hscredit.core.binning._categorical import unique_non_missing_typed

    if type(grow) is not bool:
        raise ValueError("继续生长必须为布尔值")
    if feature not in tree.features_:
        raise ValueError("请从当前分析字段中选择分裂字段")
    if node not in tree.nodes_:
        raise ValueError(f"节点 {node} 不存在")
    values = training[feature].iloc[tree._positions(node)]
    if not 0 < values.count() < len(values):
        raise ValueError("当前节点的分裂字段需同时有缺失值和非缺失值，请选择其他分裂方式")
    # 不向普通组传递其他节点的类别或缺失分支位置。交给原有分裂器处理未知类别和后续生长。
    groups = {"thresholds": []} if tree._numeric[feature] else {"category_groups": [unique_non_missing_typed(values)]}
    tree.manual_split(training, node=node, feature=feature, missing_separate=True, grow=grow, **groups)


def _split_tree_node(tree, training, mode, node, edit):
    """显式选择自动方式后才省略字段或切点，旧配置继续按手填方式解释。"""
    choice = edit.get("split_mode", "manual")
    if choice == "missing" and mode in ("binary", "multiway"):
        if not edit.get("feature"):
            raise ValueError("请选择分裂字段")
        if any(key in edit for key in ("threshold", "thresholds", "category_groups", "missing_left", "missing_branch", "missing_separate")) or (mode == "binary" and "grow" in edit):
            raise ValueError("仅按缺失与非缺失分裂时只需指定字段，请移除阈值和其他分裂配置")
        if mode == "multiway":
            _split_multiway_missing(tree, training, node, edit["feature"], edit.get("grow", False))
        else:
            tree.manual_split(training, feature=edit["feature"], node=node, missing_separate=True)
        return
    if choice not in ("manual", "feature", "auto", "thresholds", "grow"):
        raise ValueError("请选择有效的分裂方式")
    if choice in ("auto", "feature", "grow") and any(edit.get(key) is not None for key in ("threshold", "thresholds", "category_groups")):
        raise ValueError("自动分裂不能同时指定切点或类别组")
    if choice in ("manual", "feature") and not edit.get("feature"):
        raise ValueError("请选择分裂字段")
    feature = edit.get("feature") if choice in ("manual", "feature") else None
    if mode == "binary":
        if choice not in ("manual", "feature", "auto") or any(key in edit for key in ("grow", "missing_branch", "missing_separate", "category_groups", "thresholds")):
            raise ValueError("二叉树支持手填阈值、仅按缺失与非缺失分裂、指定字段自动选点和全字段自动择优")
        threshold = edit["threshold"] if choice == "manual" else None
        if threshold is not None and (type(threshold) not in (float, int) or not np.isfinite(threshold)):
            raise ValueError("分裂阈值必须为有限数值")
        tree.manual_split(training, feature=feature, threshold=threshold, node=node, missing_left=edit.get("missing_left"))
        return
    if choice == "grow":
        tree.grow(node)
        return
    options = {key: edit[key] for key in ("grow", "missing_branch", "missing_separate") if key in edit}
    if "grow" in options and type(options["grow"]) is not bool:
        raise ValueError("继续生长必须为布尔值")
    if options.get("missing_separate") is not None and type(options["missing_separate"]) is not bool:
        raise ValueError("missing_separate 必须是布尔值")
    thresholds = edit.get("thresholds")
    if isinstance(thresholds, list):
        # Web 的末尾标记代表独立缺失分支，[] 和 [null] 均只区分缺失与非缺失。
        # 前置、中间标记和历史请求的显式分支仍按原规则合并，不改变 Python 分箱接口。
        cuts, marker = tree._parse_thresholds(feature or "分裂字段", thresholds)
        if cuts.size == 0 and options.get("missing_branch") is not None:
            raise ValueError("仅区分缺失与非缺失时不能指定合并分支")
        if options.get("missing_branch") is None and (cuts.size == 0 or marker == cuts.size):
            thresholds = cuts.tolist()
            options["missing_separate"] = True
    if choice == "thresholds":
        tree.set_thresholds(node, thresholds, **options)
    else:
        tree.manual_split(training, feature=feature, thresholds=thresholds, category_groups=edit.get("category_groups"), node=node, **options)


def _level_order(tree):
    """以当前分支顺序逐层列出原生节点编号，含没有训练样本的空分支。"""
    order = [0]
    for key in order:
        order.extend(tree.nodes_[key].children)
    return order


def _number_web_tree(tree, targets):
    """回放结束后统一树图、规则和导出模型的编号。分支位置和缺失路由不变。"""
    numbers = {key: index for index, key in enumerate(_level_order(tree))}
    nodes = {}
    for key, number in numbers.items():
        node = tree.nodes_[key]
        parent = None if node.parent is None else numbers[node.parent]
        nodes[number] = replace(node, node_id=number, parent=parent, children=[numbers[child] for child in node.children])
    tree.nodes_ = nodes
    tree._next_id = len(nodes)
    # 历史记录保留每一步执行时的编号。当前图中已被删除的节点不能指向同号的新节点。
    for record, (_, step) in zip(tree.edit_history_[-len(targets) :], targets):
        record["节点编号"] = step
    return [{"step": step, "current": numbers.get(key)} for key, step in targets]


def apply_tree_edits(tree, training, mode, edits, *, node_order="native"):
    """按页面行序调整当前树；旧任务未记录操作类型时按分裂处理。"""
    numbered = mode == "multiway" and node_order == "level"
    targets = []
    for index, edit in enumerate(edits, start=1):
        try:
            node = edit.get("node")
            if type(node) is not int or node < 0:
                raise ValueError("节点编号必须为非负整数")
            if numbered:
                # 前面的重分裂可能删除或移动整个子树，必须用本步执行前的结构解析。
                order = _level_order(tree)
                numbering = edit.get("node_order", "level")
                if numbering == "native":
                    if node not in tree.nodes_:
                        raise ValueError(f"原调整的节点 {node} 不存在，请重新指定节点编号")
                    targets.append((node, order.index(node)))
                elif numbering == "level":
                    if node >= len(order):
                        raise ValueError(f"节点 {node} 不存在")
                    targets.append((order[node], node))
                    node = order[node]
                else:
                    raise ValueError("不支持此节点编号方式")
            action = edit.get("action", "split")
            if "missing_left" in edit and (mode != "binary" or action != "split" or type(edit["missing_left"]) is not bool):
                raise ValueError("missing_left 仅支持二叉树手工分裂的布尔值")
            if action == "prune":
                tree.delete_node(node)
            elif action != "split":
                raise ValueError("操作类型必须为分裂或剪枝")
            else:
                _split_tree_node(tree, training, mode, node, edit)
        except IndexError as exc:
            raise ValueError(f"第 {index} 行手工调整失败：节点 {edit.get('node')} 不存在") from exc
        except KeyError as exc:
            raise ValueError(f"第 {index} 行手工调整缺少字段：{exc}") from exc
        except (TypeError, ValueError) as exc:
            raise ValueError(f"第 {index} 行手工调整失败：{exc}") from exc
    if numbered:
        return _number_web_tree(tree, targets)


def _fit_pair(training, features, target, config):
    from hscredit.core.binning import OptimalBinning2D

    # Web 参数统一按 float 读取。二维分箱用整数表示样本数、小数表示比例。
    size = config["min_bin_size"]
    if size >= 1 and int(size) == size:
        size = int(size)
    pair = OptimalBinning2D(method=config["method"], max_n_bins=config["max_n_bins"], min_bin_size=size, **{"n_jobs": 1, **library_options(config, "pair_binning")})
    return pair.fit(training[features], training[target])


def _pair_candidates(pair, frame):
    """候选规则只来自已拟合区域，并与二维分箱器逐行核对。"""
    from hscredit.core.rules import Rule
    from hscredit.core.binning._contracts import SPECIAL_BIN

    assigned = pair.transform(frame, metric="indices").iloc[:, 0].to_numpy()
    candidates = []
    for region, expression in pair.region_expressions().items():
        name = "二维分箱 特殊值" if region == SPECIAL_BIN else f"二维分箱 {region}"
        rule = Rule(expression, name=name)
        if not np.array_equal(rule.predict(frame).to_numpy(), assigned == region):
            raise ValueError(f"{name} 的规则命中与分箱结果不一致，请检查字段类型和切分点")
        candidates.append(rule_payload(rule))
    return candidates


_PREVIEW_METRICS = BIN_METRICS
_TREE_METRICS = {
    "样本总数": "n_samples",
    "样本占比": "sample_pct",
    "好样本数": "good_count",
    "坏样本数": "bad_count",
    "坏样本率": "bad_rate",
    "LIFT值": "lift",
    "坏账改善": "bad_improve",
    "风险拒绝比": "risk_reject_ratio",
}


def _pair_grid(pair):
    """保留完整笛卡尔积，空格的坏率没有定义。"""
    grid = pair.get_cross_table()[PAIR_GRID_KEYS + _PREVIEW_METRICS + ["坏账改善", "风险拒绝比"]]
    grid.loc[grid["样本总数"] == 0, ["坏样本率", "LIFT值", "分档WOE值", "分档IV值", "分档KS值"]] = np.nan
    return grid


def fit_tree(training, features, target, *, mode, depth, minimum, seed, edits, options=None, node_order="native", edit_nodes=None):
    """预览、正式挖掘及画布使用同一拟合和手工编辑顺序。"""
    from hscredit.report.mining import ManualTreeExtractor, MultiwayTreeExtractor

    settings = dict(target=target, features=features, max_depth=depth, min_samples_leaf=minimum, n_jobs=1, **with_feature_map(options or {}, training, features))
    tree = ManualTreeExtractor(**settings, random_state=seed) if mode == "binary" else MultiwayTreeExtractor(**settings)
    tree.fit(training)
    numbers = apply_tree_edits(tree, training, mode, edits, node_order=node_order)
    if numbers is not None and edit_nodes is not None:
        edit_nodes.extend(numbers)
    return tree


def _fit_tree(training, features, target, config, *, edit_nodes=None):
    mode = config["strategy_mode"]
    options = library_options(config, "binary_tree") if mode == "binary" else {"max_n_bins": config["max_n_bins"], **library_options(config, "multiway_tree")}
    return fit_tree(training, features, target, mode=mode, depth=config["tree_depth"], minimum=config["tree_min_samples"], seed=config["random_state"], edits=config.get("tree_edits", []), options=options, node_order=config.get("tree_node_order", "native"), edit_nodes=edit_nodes)


def _additional_tree_statistics(tree, data, labels, node_ids, leaf_only, amount):
    """固定主标签训练筛选所得的节点，用各附加标签的有效样本分别统计。"""
    views = [{"label": name, "nodes": [], **({"amount_nodes": []} if amount else {})} for name in labels]
    if not views or not node_ids:
        return views
    for key, weight in (("nodes", None), ("amount_nodes", amount)):
        if key == "amount_nodes" and not weight:
            continue
        # 多标签按口径批量计算；只有一个标签时原生规则表不带“目标标签”列。
        table = tree.get_rule_table(data, target=labels, amount=weight, leaf_only=leaf_only, apply_rule_filter=False, long_format=True, round_digits=False)
        for view in views:
            part = table.loc[table["目标标签"].eq(view["label"])] if len(views) > 1 else table
            aligned = part.set_index("节点编号", drop=False).loc[node_ids, ["节点编号", *_TREE_METRICS]]
            aligned.loc[aligned.index == 0, "风险拒绝比"] = np.nan
            view[key] = records(aligned)
    return views


def strategy_preview(data, config):
    """仅计算拟合样本主标签的分箱或树节点统计，不写任务、模型和报告文件。"""
    from hscredit.core.binning import OptimalBinning

    labels = label_map(data, config, evaluation=True)
    training, features, target, excluded = labeled_data(data, config, labels)
    mode = config["strategy_mode"]
    extra = {}
    if mode == "single":
        binner = OptimalBinning(**{"n_jobs": 1, **binning_params(config)}).fit(training[features], training[target])
        table = binner.get_bin_table(features[0])
    elif mode == "pair":
        pair = _fit_pair(training, features, target, config)
        table = pair.get_bin_table()
        extra["grid"] = records(_pair_grid(pair))
        extra["marginals"] = pair_distributions(pair, training, training[target])
    else:
        if mode == "multiway" and config.get("tree_node_order") == "level":
            extra["edit_nodes"] = []
        tree = _fit_tree(training, features, target, config, edit_nodes=extra.get("edit_nodes"))
        amount = config.get("amount") or None
        extra["tree"] = tree_preview(tree, mode, amount=amount)
        report = library_options(config, "tree_report")
        leaf_only = report.get("leaf_only", False)
        table = tree.get_rule_table(training, target=target, leaf_only=leaf_only, apply_rule_filter=report.get("apply_rule_filter", True), round_digits=False)
        node_ids = table["节点编号"].tolist()
        if amount:
            # 金额已按树图的真实命中行计算，按节点编号匹配过滤后的订单表，避免再次遍历整棵树。
            weights = {node["node_id"]: node["amount"] for node in extra["tree"]["nodes"]}
            extra["amount_nodes"] = records(pd.DataFrame([{"节点编号": key, **{name: weights[key][metric] for name, metric in _TREE_METRICS.items()}} for key in node_ids]))
        extra["node_primary_label"] = next(iter(labels))
        if len(labels) > 1:
            other = {name: values for name, values in labels.items() if name != extra["node_primary_label"]}
            extra["node_labels"] = _additional_tree_statistics(tree, data, other, node_ids, leaf_only, amount)
    if mode in {"single", "pair"}:
        extra["bin_tables"] = strategy_bin_tables(data, config, labels, pair if mode == "pair" else binner)
        columns = ["分箱", "分箱标签"]
        desc = bin_options(library_options(config, "bin_table"), data, features).get("desc")
        if desc:
            table = table.assign(指标含义=desc)
            columns.append("指标含义")
        columns += _PREVIEW_METRICS
    else:
        columns = ["节点编号", "是否叶子", "是否调整", "指标含义", "入参字段", "字段含义", *_TREE_METRICS, *(key for key in _PREVIEW_METRICS if key not in _TREE_METRICS)]
    rows = records(table[[key for key in columns if key in table]])
    if mode in ("binary", "multiway"):
        # 父子路径相互重叠。保留 rows 的互斥叶节点统计，展示和编辑以 nodes 为准。
        extra["nodes"] = rows
        rows = [row for row in rows if row["是否叶子"] == "是"]
    return {
        **extra,
        "total": len(training),
        "excluded": excluded,
        "bad": int(training[target].sum()),
        "rows": rows,
    }


def strategy_workflow(workspace, config, directory, progress):
    """直接调用也按策略任务的节点顺序执行，保留原有报告接口。"""
    from .task_flow import run_direct
    from .task_strategy import OPERATORS, build

    return run_direct(build, OPERATORS, workspace, dict(config, kind="strategy", workflow=True), directory, progress)


@dataclass
class _StrategyRun:
    """同一任务的中间结果，评估样本复用训练集分箱及规则。"""

    frames: dict
    labels: dict
    training: pd.DataFrame
    features: list
    target: str
    bundle: ReportBundle
    binner: object = None
    fitted: object = None
    candidates: list = field(default_factory=list)
    branches: list = field(default_factory=list)
    pair_views: dict = field(default_factory=dict)

    @property
    def primary_name(self):
        training_labels = next(iter(self.labels.values()))
        return next(iter(training_labels))


def _strategy_labels(ctx, frames, params):
    labels = {name: label_map(frame, params, evaluation=True) for name, frame in frames.items()}
    training, features, target, _ = labeled_data(next(iter(frames.values())), ctx.config, next(iter(labels.values())))
    return _StrategyRun(frames, labels, training, features, target, ReportBundle(ctx.directory))


def _strategy_bins(ctx, run, params):
    from hscredit.core.binning import OptimalBinning

    ctx.progress(10, "在训练集拟合分箱与策略")
    run.binner = OptimalBinning(**{"n_jobs": 1, **binning_params(params)}).fit(run.training[run.features], run.training[run.target])
    return run


def _single_rules(ctx, run, params):
    from hscredit.core.binning.spec import BinSpec
    from hscredit.core.rules import Rule

    feature = run.features[0]
    run.fitted = run.binner
    for spec in BinSpec.from_binner(run.fitted, feature).values():
        run.candidates.append(rule_payload(Rule(spec.to_expression(), name=f"{feature} · {spec.label()}")))
    return run


def _pair_rules(ctx, run, params):
    run.fitted = _fit_pair(run.training, run.features, run.target, ctx.config)
    run.candidates = _pair_candidates(run.fitted, run.training[run.features])
    return run


def _pair_report(ctx, run, params):
    from hscredit.report import feature_bin_stats_2d
    from hscredit.core.viz import bin_2d_plot

    config, directory = ctx.config, ctx.directory
    pair, features = run.fitted, run.features
    bundle, frames, labels_by_dataset, primary_name = run.bundle, run.frames, run.labels, run.primary_name
    for index, (name, frame) in enumerate(frames.items()):
        options = bin_options(library_options(config, "bin_table"), frame, features)
        table = feature_bin_stats_2d(frame, features=features, target=labels_by_dataset[name], binner=pair, n_jobs=1, **options)
        bundle.table(f"{name} / 2D分箱表", table)
        primary = labels_by_dataset[name][primary_name].dropna()
        if primary.empty:
            continue
        view = pair if index == 0 else pair.evaluate_grid(frame.loc[primary.index, features], primary)
        # display_table 会截取前 2000 行，二维网格必须保留全部组合。
        bundle.tables[f"{name} / 2D分箱明细表"] = records(_pair_grid(view))
        run.pair_views[name] = pair_distributions(view, frame.loc[primary.index, features], primary)
        desc = options.get("desc")
        bundle.configured_plot(f"{name} / 2D分箱图", params, "pair_plot", bin_2d_plot, view, title=f"{desc} 二维交叉分箱分析" if desc else None)
    joblib.dump(pair, directory / "binner.joblib")
    bundle.artifacts.append("binner.joblib")
    return run


def _tree_rules(ctx, run, params):
    run.fitted = _fit_tree(run.training, run.features, run.target, ctx.config)
    run.candidates = [rule_payload(rule) for rule in run.fitted.get_rules()]
    return run


def _tree_report(ctx, run, params):
    from hscredit.core.binning import OptimalBinning
    from hscredit.report import feature_bin_stats
    from hscredit.core.viz import bin_plot

    config, directory = ctx.config, ctx.directory
    training, features, target = run.training, run.features, run.target
    bundle, frames, labels_by_dataset = run.bundle, run.frames, run.labels
    training_labels = next(iter(labels_by_dataset.values()))
    tree = run.fitted
    leaves = {r["name"] for r in run.candidates}
    if not library_options(params, "tree_report").get("leaf_only", False):
        run.branches = [rule_payload(r) for r in tree.get_rules(leaf_only=False) if r.name not in leaves]
    preview_table("树模型候选规则", [*run.candidates, *run.branches])
    bundle.configured_plot("树图", params, "tree_plot", tree.plot, backend="matplotlib")
    # 训练标签映射后，其他评估标签保留各自缺失值。
    mapped = {}
    leaf_rules = tree.get_rules()
    node_training = pd.Series(0, index=training.index)
    for index, rule in enumerate(leaf_rules):
        node_training.loc[rule.predict(training).astype(bool)] = index + 1
    node_binner = OptimalBinning(user_splits={"树叶节点": [i + 0.5 for i in range(len(leaf_rules))]}, min_n_bins=1, min_bin_size=1, n_jobs=1).fit(node_training.to_frame("树叶节点"), training[target])
    columns = set().union(*(frame.columns for frame in frames.values()))
    bindings = {}
    for label in training_labels:
        column = label
        while column in columns:
            column = "_" + column
        bindings[label] = column
        columns.add(column)
    for name, frame in frames.items():
        values = labels_by_dataset[name]
        mapped[name] = frame.assign(**{column: values[label] for label, column in bindings.items()})
    labels = {label: (lambda frame, c=column: frame[c]) for label, column in bindings.items()}
    source = report_dictionary(*frames.values(), overrides=tree.feature_map)
    options = with_feature_map(library_options(params, "tree_report"), source, features)
    bundle.table("树规则表", tree.report(mapped, target=labels, save=str(directory / "tree_report.xlsx"), date=config.get("date"), group=config.get("group"), amount=config.get("amount"), freq=config["freq"], methods=[config["method"]], bin_params=binning_params(config), **options))
    bundle.workbook("tree_report.xlsx")
    for name, frame in frames.items():
        # 叶节点作为固定类别分箱，复用 feature_bin_stats 与 bin_plot。
        node_values = pd.Series(0, index=frame.index)
        for index, rule in enumerate(leaf_rules):
            node_values.loc[rule.predict(frame).astype(bool)] = index + 1
        plotted = frame.assign(树叶节点=node_values)
        table = feature_bin_stats(plotted, feature="树叶节点", target=labels_by_dataset[name], binner=node_binner, n_jobs=1, **library_options(config, "bin_table"))
        bundle.table(f"{name} / 多变量分箱表", table)
        primary = feature_bin_stats(plotted, feature="树叶节点", target=next(iter(labels_by_dataset[name].values())), binner=node_binner, n_jobs=1, **library_options(config, "bin_table"))
        bundle.configured_plot(f"{name} / 多变量分箱图", config, "bin_plot", bin_plot, primary)
    joblib.dump(tree, directory / "tree.joblib")
    bundle.artifacts.append("tree.joblib")
    return run


def _feature_sections(ctx, run, params):
    for index, feature in enumerate(run.features):
        ctx.progress(35 + int(55 * index / len(run.features)), f"评估 {feature} 的分箱、标签与稳定性")
        single_sections(run.bundle, run.frames, run.labels, params, run.binner, feature)
    return run


def _evaluate_candidates(ctx, run, params):
    from hscredit.core.rules import Rule

    config, directory, progress = ctx.config, ctx.directory, ctx.progress
    bundle, frames, labels_by_dataset, primary_name = run.bundle, run.frames, run.labels, run.primary_name
    features, mode = run.features, config["strategy_mode"]
    candidates, branches = run.candidates, run.branches
    # 候选规则在全部绑定数据上评估，页面选择时同时显示其命中报告。
    progress(90, f"正在评估 {len(candidates) + len(branches)} 条候选规则")
    rule_fields = {}
    for index, item in enumerate([*candidates, *branches]):
        item["id"] = str(index)
        rule = Rule(item["expression"], name=item["name"])
        rule_fields[item["id"]] = list(rule.feature_names_in_)
        item["metrics"] = {}
        for name, frame in frames.items():
            effect = rule.report(frame, target=labels_by_dataset[name], long_format=True, **rule_options({}, frame, rule))
            bundle.table(f"候选规则 / {index + 1} / {name}", effect)
            primary = effect.loc[(effect["分箱"] == "命中") & (effect["逾期标签"] == primary_name), ["样本总数", "样本占比", "坏样本率", "LIFT值"]]
            if not primary.empty:
                item["metrics"][name] = display_table(primary.reset_index(drop=True))[0]
    write_json(directory / "rules.json", candidates)
    bundle.artifacts.append("rules.json")
    result = bundle.result(candidates=candidates, branches=branches, rule_fields=rule_fields, datasets=list(frames), features=features, strategy_mode=mode, note="所有分箱与树仅在训练集拟合；评估样本使用同一规则。未配置日期、分组或多标签时不生成相应图表。")
    if run.pair_views:
        result["pair_distributions"] = run.pair_views
    if mode in {"single", "pair"}:
        result["bin_tables"] = {name: strategy_bin_tables(frame, config, labels_by_dataset[name], run.fitted) for name, frame in frames.items()}
    return result


def ruleset_workflow(workspace, config, directory, progress):
    """沿用规则集任务的组合、跨样本评估和导出节点。"""
    from .task_flow import run_direct
    from .task_strategy import OPERATORS, build

    return run_direct(build, OPERATORS, workspace, dict(config, kind="ruleset", workflow=True), directory, progress)


def _combine_rules(ctx, frames, params):
    from hscredit.core.rules import Rule

    rules = [Rule(r["expression"], name=r["name"]) for r in params["selected_rules"]]
    combined = reduce((lambda a, b: a & b) if params["rule_logic"] == "and" else (lambda a, b: a | b), rules)
    # 单条规则的 reduce 会返回原对象，不要覆盖用户命名。
    combined = Rule(combined.expr, name="组合规则")
    features = rule_fields(params["selected_rules"])
    return frames, rules, combined, features


def _evaluate_ruleset(ctx, value, params):
    from hscredit.report import ruleset_analysis, swap_out_report

    frames, rules, combined, features = value
    config, directory, progress = ctx.config, ctx.directory, ctx.progress
    bundle = ReportBundle(directory)
    workbooks = {}
    for index, (name, frame) in enumerate(frames.items()):
        progress(10 + int(70 * index / len(frames)), f"正在评估 {name} 的规则集")
        target = label_map(frame, config, evaluation=True)
        for rule in rules:
            bundle.table(f"{name} / 单规则 / {rule.name}", rule.report(frame, target=target, **rule_options(library_options(config, "rule_report"), frame, rule)))
        bundle.table(f"{name} / 多规则组合效果", combined.report(frame, target=target, **rule_options(library_options(config, "rule_report"), frame, combined)))
        bundle.table(f"{name} / 顺序累积与增量效果", ruleset_analysis(frame, rules, target=target, n_jobs=1, amount=config.get("amount"), **library_options(config, "ruleset_analysis")))
        filename = f"swap_out_report_{index + 1}.xlsx"
        workbooks[name] = filename
        bin_params = {key: value for key, value in binning_params(config).items() if key != "method"}
        options = swap_options({"bin_params": bin_params, **library_options(config, "swap_report")}, frame, features, targets=target)
        swap_out_report(frame, rules if config["rule_logic"] == "or" else combined, target=target, save=str(directory / filename), date=config.get("date"), group=config.get("group"), amount=config.get("amount"), freq=config["freq"], methods=config["method"], n_jobs=1, **options)
        bundle.workbook(filename)
    return frames, rules, features, bundle, workbooks


def _export_ruleset(ctx, value, params):
    from .execution import rules_predictor

    frames, rules, features, bundle, workbooks = value
    config, directory = ctx.config, ctx.directory
    model = rules_predictor(rules, config["rule_logic"], config.get("rule_name") or "规则集")
    export_model(model, directory / "model.joblib", next(iter(frames.values())), features=features)
    write_json(directory / "rules.json", rules_document(config["selected_rules"], config["rule_logic"], config.get("rule_name") or "规则集", frame=next(iter(frames.values()))))
    bundle.artifacts += ["model.joblib", "rules.json"]
    return bundle.result(datasets=list(frames), workbooks=workbooks, note="规则顺序影响 ruleset_analysis 的累积和增量结果；组合逻辑独立控制最终命中。")
