"""自动画布的节点结果索引。运行时只保存汇总与受限预览，正式表和制品由任务统一发布。"""

import json
import logging
from itertools import islice
from math import isfinite
from pathlib import Path

import pandas as pd

from .storage import write_json

OUTPUTS_FILE = "task-outputs.json"
PREVIEW_ROWS = 24


def _scalar(value):
    """不展开容器、模型、原始列向量或其他非标量。"""
    if isinstance(value, str):
        return value if len(value) <= 120 else value[:120] + "…"
    if isinstance(value, (int, float)) and isfinite(value):
        return value
    return None


def _exploration_tables(result):
    """只引用已发布图表的聚合行，排除散点采样和底层数据。"""
    detail = {}

    def add(op, title, rows):
        if rows:
            detail.setdefault(op, {})[title] = rows

    eda = result.get("exploration") or {}
    charts = result.get("interaction") or {}
    interaction = "explore_interaction" if eda else "interaction_statistics"
    if not charts:
        add("explore_charts", "字段分布", eda.get("distribution"))
    for item in charts.get("distributions", []):
        add(interaction, f"分布 / {item['feature']}", item.get("distribution"))
    for index, pair in enumerate(charts.get("pairs", []), 1):
        add(interaction, f"交叉分布 / {index}", pair.get("density"))
    for index, group in enumerate(eda.get("grouped_summary", []), 1):
        add("explore_group_summary", f"分组 {index} / {group['name']}", group.get("summary"))
    bins = eda.get("binning") or {}
    for item in bins.get("two_d", []):
        add("explore_binning", f"二维分箱 / {item['name']}", item.get("rows"))
    for item in bins.get("multi_label", {}).get("items", []):
        for label in item["labels"]:
            add("explore_binning", f"分箱 / {item['feature']} / {label['name']}", label.get("rows"))
    for item in bins.get("trend", {}).get("items", []):
        for label in item["labels"]:
            for panel in label.get("panels", []):
                add("explore_binning", f"趋势 / {item['feature']} / {label['name']} / {panel['name']}", panel.get("rows"))
    return detail


class _Output:
    """每个步骤独立收集，避免后续节点修改同一个报告容器时串入新结果。"""

    def __init__(self):
        self.summary = {}
        self.previews = {}
        self.tables = []
        self.files = []

    def preview(self, title, rows):
        # 仅接收下方按列明确构造的聚合统计，禁止对任意 DataFrame 直接预览。
        sample = [{k: _scalar(v) for k, v in row.items()} for row in islice(rows, PREVIEW_ROWS)]
        if sample:
            self.previews[title + "（预览）"] = sample

    def frame(self, data):
        self.summary.update(行数=len(data), 字段数=len(data.columns))
        self.preview("读取字段", ({"字段名": str(name), "类型": str(dtype)} for name, dtype in data.iloc[:0, :PREVIEW_ROWS].dtypes.items()))

    def frames(self, frames):
        self.summary.update(样本集数=len(frames), 合计行数=sum(len(frame) for frame in frames.values()))
        self.preview("样本规模", ({"样本集": name, "行数": len(frame), "字段数": len(frame.columns)} for name, frame in frames.items()))

    def report(self, tables, files):
        self.tables = list(tables)
        self.files = list(files)

    def metrics(self, scores, best):
        if best:
            self.summary["最优模型"] = best
        if best in scores:
            self.summary["最优验证得分"] = scores[best]

    def charts(self, charts):
        distributions = charts.get("distributions", [])
        self.summary.update(分析字段数=len(distributions), 交互组合数=len(charts.get("pairs", [])), 有效样本数=charts.get("valid"))
        self.preview("分布统计", ({"字段名": item["feature"], "有效数": item["valid"], "缺失数": item["missing"], "分布区间数": len(item["distribution"])} for item in distributions))
        self.preview("标签统计", ({"标签": row.get("标签"), "有效样本": row.get("有效样本"), "坏样本": row.get("坏样本")} for row in charts.get("target_counts", [])))

    def explore(self, op, eda):
        if op == "explore_summary":
            self.summary.update(样本数=eda.get("rows"), 重复行数=eda.get("duplicates"), 统计字段数=len(eda["summary"]))
            self.tables = ["字段概况"]
        elif op == "explore_group_summary":
            groups = eda["grouped_summary"]
            self.summary.update(分组数=len(groups), 分组统计行数=sum(len(group["summary"]) for group in groups))
            self.preview("分组统计", ({"分组序号": index, "统计字段数": len(group["summary"])} for index, group in enumerate(groups, 1)))
        elif op == "explore_charts":
            self.summary.update(相关矩阵字段数=len(eda["correlation"]["columns"]), 分布区间数=len(eda.get("distribution", [])), 散点有效样本数=eda.get("scatter_total"))
        elif op == "explore_binning":
            bins = eda["binning"]
            labels, pairs = bins["multi_label"]["items"], bins["two_d"]
            self.summary.update(趋势字段数=len(bins["trend"]["items"]), 多标签字段数=len(labels), 二维分析数=len(pairs), 分布区间数=len(eda.get("distribution", [])))
            self.preview("多标签分箱", ({"字段名": item["feature"], "标签": label["name"], "分箱行数": len(label["rows"])} for item in labels for label in item["labels"]))
            self.preview("二维分箱", ({"标签": item["name"], "网格数": len(item["rows"]), "分箱数": item.get("stats", {}).get("n_bins"), "IV": item.get("stats", {}).get("iv")} for item in pairs))
        if op in {"explore_charts", "explore_binning"}:
            self.preview("分布区间", ({"区间序号": index, "样本数": row["样本数"]} for index, row in enumerate(eda.get("distribution", []), 1)))

    def candidates(self, rules):
        self.summary["候选规则数"] = len(rules)
        self.preview("候选规则", ({"序号": index, "规则名称": item["name"], "规则表达式": item.get("expression")} for index, item in enumerate(rules, 1)))


def _capture(op, value):
    """只读取节点的真实输出，不运行算子、不重新加载样本或模型。"""
    out = _Output()
    summary = out.summary
    if op in {"strategy_snapshot", "third_party_source", "interaction_source"}:
        out.frame(value[0] if op == "interaction_source" else value)
    elif op == "explore_snapshot":
        out.frame(value.data)
        summary.update(数据版本=value.config["revision"], 复用概况="是" if value.summary is not None else "否", 可比字段数=len(value.shared))
    elif op in {"explore_summary", "explore_group_summary"}:
        out.explore(op, value.summary)
    elif op in {"explore_interaction", "interaction_statistics"}:
        out.charts(value.charts if op == "explore_interaction" else value["interaction"])
    elif op in {"explore_charts", "explore_binning"}:
        out.explore(op, value["exploration"])
    elif op == "strategy_samples":
        out.frames(value)
    elif op == "strategy_labels":
        labels = next(iter(value.labels.values()))
        summary.update(主标签=value.primary_name, 训练样本数=len(value.training), 标签数=len(labels), 特征数=len(value.features))
        out.preview("训练标签", ({"标签": name, "有效样本数": int(series.count()), "坏样本数": int(series.sum())} for name, series in labels.items()))
    elif op == "strategy_bins":
        counts = value.binner.n_bins_
        summary.update(分箱字段数=len(counts), 合计分箱数=int(sum(counts.values())))
        out.preview("分箱规模", ({"字段名": name, "分箱数": int(n)} for name, n in counts.items()))
    elif op in {"strategy_single", "strategy_pair", "strategy_binary", "strategy_multiway"}:
        out.candidates(value.candidates)
        if op in {"strategy_binary", "strategy_multiway"}:
            tree = value.fitted
            summary.update(树节点数=len(tree._tree_info.children_left) if op == "strategy_binary" else len(tree.nodes_), 手工调整次数=len(tree.edit_history_))
    elif op in {"strategy_pair_report", "strategy_tree_report", "strategy_features"}:
        out.report(value.bundle.tables, value.bundle.artifacts)
        summary.update(样本集数=len(value.frames), 特征数=len(value.features))
        if op == "strategy_tree_report":
            summary["分支规则数"] = len(value.branches)
    elif op == "strategy_sample":
        data, features, label, dropped, _ = value
        summary.update(训练样本数=len(data), 特征数=len(features), 训练标签=label, 剔除样本数=dropped)
    elif op in {"strategy_bin_report", "strategy_mine"}:
        report = value[1]
        out.report(report["tables"], report["artifacts"])
        if op == "strategy_mine":
            summary["规则数"] = len(report["tables"]["规则明细"])
    elif op == "ruleset_combine":
        _, rules, _, features = value
        summary.update(规则数=len(rules), 引用字段数=len(features))
        out.preview("组合顺序", ({"序号": index, "规则名称": rule.name} for index, rule in enumerate(rules, 1)))
    elif op == "ruleset_report":
        frames, rules, _, bundle, workbooks = value
        summary.update(评估样本集数=len(frames), 规则数=len(rules), 工作簿数=len(workbooks))
        out.report(bundle.tables, bundle.artifacts)
    elif op == "model_screen":
        summary.update(输入特征数=len(value), 入选特征数=int(value["入选"].sum()))
        out.preview("分批筛选", ({"特征名": name, "IV": score, "入选": "是" if chosen else "否"} for name, score, chosen in zip(value["特征名"], value["IV"], value["入选"])))
        out.tables = ["训练集分批 IV 预筛"]
    elif op == "model_source":
        out.frame(value.data)
        out.frames({"训练集": value.data, **(value.extra_frames or {})})
    elif op == "model_samples":
        summary.update(训练样本数=len(value.X_train), 评估样本数=len(value.X_test), 评估口径=value.population, 剔除样本数=value.dropped, 基准分箱字段数=len(value.reference_rules))
        out.preview("样本划分", ({"样本集": name, "样本数": len(frame), "标签数": len(value.report_labels[name])} for name, frame in value.report_frames.items()))
    elif op == "model_candidates":
        summary.update(候选模型数=len(value.fitted), 试验数=len(value.trials))
        out.metrics(value.scores, value.best_key)
        out.preview("候选模型", ({"模型": key, "预测行数": len(values), "验证得分": value.scores.get(key)} for key, values in value.probabilities.items()))
        out.files = [f"predictions_{key}.csv" for key in value.fitted]
        if value.validation_label:
            out.tables = [value.validation_label + "与搜索"]
    elif op in {"model_evaluation", "model_comparison"}:
        summary["模型数"] = len(value.visuals)
        out.report(value.tables, value.artifacts)
    elif op == "explanation_source":
        model, background, data = value
        summary.update(模型类型=type(model).__name__, 背景样本数=len(background), 可解释样本数=len(data), 特征数=len(data.columns))
    elif op in {"third_party_target", "third_party_overdue"}:
        data, labels, dropped = value
        summary.update(样本数=len(data), 剔除样本数=dropped)
        if "target" in labels:
            target = labels["target"]
            summary["标签数"] = len(target) if isinstance(target, dict) else 1
            series = target if isinstance(target, dict) else {target: data[target]}
            out.preview("测试标签", ({"标签": key, "有效样本数": int(y.count()), "坏样本数": int(y.sum())} for key, y in series.items()))
        else:
            summary.update(逾期字段数=len(labels["overdue"]), 阈值数=len(labels["dpds"]))
    elif op == "third_party_report":
        report, dropped = value
        summary.update(剔除样本数=dropped, 报告完整="是" if report.complete else "否")
        out.report((key for key, table in report.items() if isinstance(table, pd.DataFrame)), ["report.xlsx"])
    elif isinstance(value, dict):
        # 各模块的最终报告及公共工作簿节点使用相同的页面结果结构。
        out.report(value.get("tables", {}), value.get("artifacts", []))
        if op == "task_result":
            summary.update(结果表数=len(out.tables), 产物数=len(out.files))
        elif op == "model_result":
            out.metrics(value["validation_scores"], value["best_model"])
        elif op == "strategy_candidates":
            summary.update(候选规则数=len(value["candidates"]), 评估样本集数=len(value["datasets"]))
        elif "images" in value:
            summary["图表数"] = len(value["images"])
    return out


class TaskOutputs:
    """逐节点保存新增表名和文件名，不持有更新中的报告容器或复制正式报告。"""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.outputs = {}
        self.previews = {}
        self.tables = set()
        self.files = set()

    def _add(self, key, out):
        tables = [title for title in out.tables if title not in self.tables]
        files = [name for name in out.files if name not in self.files]
        self.tables.update(tables)
        self.files.update(files)
        if tables:
            out.summary.setdefault("结果表数", len(tables))
        if files:
            out.summary.setdefault("产物数", len(files))
        self.previews.update(out.previews)
        summary = {k: _scalar(v) for k, v in out.summary.items() if v is not None}
        self.outputs[key] = {"summary": summary, "files": files, "tables": [*out.previews, *tables], "ports": {}}

    def record(self, node, value):
        """仅在步骤正常返回后登记，后续失败或被停止也可回看已完成的步骤。"""
        try:
            self._add(node.id, _capture(node.op, value))
            if node.op == "task_result":
                # 末节点只保存完整目录。打开画布和切换到摘要时无需加载大报告。
                self.outputs[node.id].update(tables=list(value.get("tables", {})), files=value.get("artifacts", []))
                for key, detail in _exploration_tables(value).items():
                    if key in self.outputs:
                        self.outputs[key]["tables"].extend(detail)
            write_json(self.directory / OUTPUTS_FILE, {"node_outputs": self.outputs, "tables": self.previews}, compact=True)
        except (OSError, AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
            # 运行摘要是辅助索引。可选算法缺失统计属性、Windows 文件占用均不能导致报告任务失败。
            logging.getLogger(__name__).warning("无法登记画布节点 %s 的运行摘要（%s）", node.op, type(exc).__name__)


def _legacy_output(op, result):
    """只从历史正式结果恢复可核实的部分，不把当前数据集和表单默认值当作历史输出。"""
    out = _Output()
    tables = result.get("tables", {})
    eda = result.get("exploration") or {}
    if op in {"interaction_statistics", "explore_interaction"} and result.get("interaction"):
        out.charts(result["interaction"])
    elif op.startswith("explore_") and eda:
        out.explore(op, eda)
    elif op in {"strategy_single", "strategy_pair", "strategy_binary", "strategy_multiway"} and "candidates" in result:
        out.candidates(result["candidates"])
    elif op == "strategy_candidates":
        out.tables = [title for title in tables if title.startswith("候选规则 / ")]
    elif op == "strategy_features":
        out.tables = [title for title in tables if title.endswith((" / 单变量分箱表", " / 金额口径分箱表"))]
    elif op == "strategy_pair_report":
        out.tables = [title for title in tables if title.endswith((" / 2D分箱表", " / 2D分箱明细表"))]
    elif op == "strategy_tree_report":
        out.tables = [title for title in tables if title.startswith("树规则表") or title.endswith(" / 多变量分箱表")]
    elif op == "strategy_mine":
        out.tables = [title for title in ("规则明细", "规则集效果") if title in tables]
    elif op == "ruleset_report":
        out.report(tables, result.get("workbooks", {}).values())
    elif op == "model_screen" and "训练集分批 IV 预筛" in tables:
        out.tables = ["训练集分批 IV 预筛"]
    elif op == "model_candidates" and result.get("best_model"):
        out.metrics(result.get("validation_scores", {}), result["best_model"])
        out.tables = [title for title in tables if title.endswith("与搜索")]
    elif op == "model_evaluation":
        out.tables = [title for title in tables if title.endswith((" / 评估指标", " / 特征重要性"))]
    elif op == "model_comparison" and "模型对比" in tables:
        out.tables = ["模型对比"]
    elif op == "third_party_report":
        out.tables = [title for title in tables if title != "章节状态"]
    elif op in {"third_party_preview", "explanation_report", "strategy_images"}:
        out.files = [item["file"] for item in result.get("images", [])]
        if "章节状态" in tables:
            out.tables = ["章节状态"]
    return out


def _read(path):
    try:
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load_node_outputs(directory, graph, metadata, result=None, *, read_result=None, table=None):
    """索引与正式报告合并时只引用已发布结果；运行或失败时仅展示已完成步骤的独立摘要。"""
    directory = Path(directory)
    saved = _read(directory / OUTPUTS_FILE)
    outputs = saved.get("node_outputs", {})
    tables = saved.get("tables", {})
    allowed = set()
    nodes = {node["id"]: node["op"] for node in graph["nodes"]}
    if metadata.get("status") == "成功":
        if read_result and "task_result" in outputs and (table is None or table in tables):
            allowed = set(metadata.get("artifacts", []))
            for entry in outputs.values():
                entry["files"] = [name for name in entry["files"] if name in allowed]
            return outputs, tables
        if result is None:
            result = (read_result or _read)(directory / "result.json")
        allowed = set(metadata.get("artifacts", result.get("artifacts", [])))
        if result and not outputs:
            legacy = TaskOutputs(directory)
            for key, op in nodes.items():
                try:
                    out = _legacy_output(op, result)
                except (AttributeError, KeyError, TypeError, ValueError):
                    continue
                if out.tables or out.summary or out.files:
                    legacy._add(key, out)
            outputs, tables = legacy.outputs, legacy.previews
        tables.update(result.get("tables", {}))
        for key, detail in _exploration_tables(result).items():
            if key in nodes:
                entry = outputs.setdefault(key, {"summary": {}, "files": [], "tables": [], "ports": {}})
                entry["tables"] = list(dict.fromkeys([*entry["tables"], *detail]))
                tables.update(detail)
        # 末节点可回看已发布的完整报告，旧任务也可找到没有单独节点索引的表和文件。
        for key, op in nodes.items():
            if op == "task_result" and result:
                files = result.get("artifacts", [])
                titles = list(result.get("tables", {}))
                outputs[key] = {"summary": {"结果表数": len(titles), "产物数": len(files)}, "files": files, "tables": titles, "ports": {}}
    visible = {}
    indexed = {}
    for key, entry in outputs.items():
        if key not in nodes:
            continue
        titles = [title for title in entry["tables"] if title in tables]
        visible[key] = {**entry, "files": [file for file in entry["files"] if file in allowed], "tables": titles}
        indexed.update({title: tables[title] for title in titles})
    return visible, indexed
