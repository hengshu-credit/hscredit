"""从画布注册目录及节点帮助生成分组参考手册。运行 python scripts/build_flow_operator_docs.py。"""

import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hscredit.web.flow import operator_catalog
from hscredit.web.models import model_catalog
from hscredit.web.flow_regressors import regressor_catalog

DEST = ROOT / "docs" / "flow-operators"
GROUPS = {
    "数据获取": "sources",
    "样本划分": "splits",
    "数据合并": "joins",
    "特征工程": "features",
    "数据挖掘": "mining",
    "特征筛选": "selection",
    "分箱器": "binning",
    "编码器": "encoding",
    "模型调参": "search",
    "分类模型": "classification",
    "回归模型": "regression",
    "概率校准": "calibration",
    "评分转换": "scores",
    "规则": "rules",
    "分析报告": "reports",
}
TYPES = {
    "graph_data": "带任务的图数据集", "graph_split": "训练、验证与测试图目标",
    "graph_search": "固定验证集搜索配置", "graph_model": "图学习器及保留的划分",
    "rules": "候选规则集",
    "frame": "数据表",
    "samples": "分类样本",
    "pipeline": "特征流水线",
    "data": "旧版建模数据",
    "partitions": "命名分区",
    "selected": "筛后数据 out 与已拟合筛选器 fitted",
    "fitted": "已拟合筛选器",
    "tuning": "搜索配置",
    "artifact": "分类模型或规则制品",
    "regression_artifact": "回归模型制品",
    "report": "评估表",
    "label_config": "标签规则",
    "regression_samples": "回归样本",
    "split_pair": "待绑定标签的双分区",
}
CONFIG = {
    "label_mode": "选择已有标签、逾期口径或原生 Python 字典。",
    "overdue": "用于计算逾期标签的天数字段，可指定多列。",
    "dpds": "与每个逾期字段组合的天数阈值，例如 [7, 30]。",
    "overdue_operator": "真实逾期天数与阈值的比较符。",
    "del_grey": "在相应口径中将灰样本置为缺失。",
    "handle_missing_target": "drop 保留为缺失，positive 或 negative 归类，raise 报错。",
    "positive_label": "分类标签中识别为坏样本的原始取值。",
    "evaluation_targets": "主标签外要参与评估的其他标签列。",
    "positive_labels": "按评估标签分别指定坏样本原值。",
    "source_fields": "Python 方法动态读取的输入范围，标签来源从训练特征中排除。",
    "seed": "固定抽样或训练的伪随机序列。",
    "join": "inner 取共同列，outer 取两侧并集，left 或 right 沿用一侧的列。",
    "how": "inner 只保留匹配行。left 保留全部左表记录。outer 保留两侧记录。",
    "on": "两表同名的关联列，可按顺序填写复合键。",
    "left_on": "左表异名键，按位置与 right_on 配对。",
    "right_on": "右表异名键，数量与 left_on 相同。",
    "suffixes": "两侧重名的非键字段分别追加的后缀。",
    "features": "显式选择本步骤使用的候选列。",
    "reference": "用于度量分布变化的独立样本。",
    "time_mode": "ratio 按时间排序后分配比例，cutoff 按给定日期边界切分。",
    "cutoffs": "相邻分区之间的日期边界，按时间递增。",
    "gap": "相邻时间分区之间跳过的记录数。",
    "oot_start": "时间外评估窗口的起始日期。",
    "oot_end": "可选的评估窗口终点。",
    "group_col": "同一取值的记录整组分配。",
    "time_col": "用于排序及判断窗口归属的日期列。",
    "n_trials": "最多尝试的参数组合数。",
    "cv": "训练集内部的折数，None 表示单次留出。",
    "validation_fraction": "单次留出时分配给内部验证的样本比例。",
    "sampler_kwargs": "传给采样器构造方法的关键字参数。",
    "metric_code": "选择自定义指标时，定义接收真实值和预测值的 metric 函数。",
    "metric_direction": "自定义指标选择较大或较小的结果。",
    "metric_params": "传给选模指标的参数。",
    "bins": "评估时对模型输出划分的箱数。",
    "top_n": "按规则挖掘排序保留的候选条数。",
    "params": "传给底层模型构造器。",
    "fit_params": "传给 fit 方法。样本权重可填训练分区字段名。",
    "options": "传给本节点对应的算法构造器。",
    "pretrain_params": "传给半监督模型的 pretrain 方法。",
    "parts": "按输出顺序填写 id、名称及比例或条件。id 决定下游接线。",
    "target_code": "各输入表分别执行这段 Python 并绑定返回的标签字典。",
    "target_order": "字典中各口径的顺序，primary_index 据此选择主标签。",
    "search_space": "键为模型参数，值为候选列表或搜索维度配置。",
    "code": "使用本类别预定义的 run 签名，完整示例见下方。",
    "acquisition": "用于重新取数的类型、文件名、SQL 或格式等信息。",
    "train_roles": "允许指定的报告角色字段同时作为候选训练特征。",
}
MODEL_KNOBS = {
    "C": "正则化强度的倒数。",
    "alpha": "正则化惩罚系数。",
    "max_iter": "最大迭代次数。",
    "max_depth": "树的最大深度。",
    "min_samples_leaf": "叶节点最少训练样本数。",
    "n_estimators": "基学习器或集成成员数。",
    "learning_rate": "每轮更新的步长。",
    "iterations": "提升迭代次数。",
    "depth": "树深度。",
    "num_leaves": "每棵树的最大叶数。",
    "max_epochs": "最大训练轮数。",
    "batch_size": "每批训练样本量。",
    "pdo": "赔率翻倍对应的分差。",
    "base_score": "基准分。",
    "min_lift": "规则的最低提升度。",
    "top_n": "保留规则的数量。",
    "device": "模型的执行设备。",
    "fit_intercept": "控制是否拟合截距。",
    "l1_ratio": "L1 惩罚在混合惩罚中的比例。",
    "epsilon": "回归误差容忍带。",
    "kernel": "核函数类型。",
    "method": "校准映射的方法。",
    "calib_ratio": "内部校准样本占比。",
}


def literal(value):
    if isinstance(value, (list, dict)) and value:
        return "见节点初始配置"
    if isinstance(value, str) and len(value) > 48:
        return "见节点编辑器"
    return "`" + repr(value).replace("|", "\\|") + "`"


def types(kinds):
    return " / ".join(TYPES[k] for k in kinds)


def ports(key, spec):
    ins = spec.get("input_ports")
    if ins is not None:
        left = "。".join(f"`{p['id']}` {p['label']}（{types(p['types'])}{'，可多接' if p.get('multiple') else ''}）" for p in ins)
    else:
        left = "。".join(f"`{port}` → `{arg}`" for port, arg in spec["input_parameters"].items())
        if left:
            left += f"。接收 {types(spec['inputs'])}"
    left = left or ("任务输入快照传给 `frame`" if key == "custom_source" else "无上游端口")
    if key in {"label_definition", "field_set", "derive_feature"}:
        left += "。每多接一张数据表，就有一个对应的数据输出"
    if key == "label_definition":
        right = "`out` 标签规则。对应输入的 `data`、`data_2` 等端口输出标签数据表"
    elif spec.get("family") == "split_dataset" or key == "split_dataset":
        right = "`partitions[id]` 取得对应数据分区"
        if key != "split_dataset":
            right += "。双分区的 `@samples` 在 Python 中为 `partitions.samples`"
    elif spec.get("output_ports"):
        right = "。".join(f"`{p['id']}` {p['label']}（{types([p['type']])}）" for p in spec["output_ports"])
    elif key == "field_set":
        right = "每路输出保留对应输入的数据表、建模样本或分区类型"
    elif key == "define_labels":
        right = "单输入输出标签表，接入独立评估表时输出建模样本"
    else:
        right = TYPES[spec["output"]]
    return left, right


def chapter(group, items):
    lines = [f"# {group}算子", "", f"[算子目录与公共示例环境](index.md)", "", "各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。"]
    for key, s in items:
        g = s["guide"]
        label = s["label"] + ("（历史节点）" if s.get("legacy") and "旧版" not in s["label"] else "")
        left, right = ports(key, s)
        lines.extend(
            ["", f"## {label} `{key}`", "", g["purpose"], "", f"- 输入　{left}", f"- 输出　{right}", "", g["usage"]]
        )
        if s["implementation_api"]:
            lines += ["", "底层 API　" + "、".join("`" + api + "`" for api in s["implementation_api"])]
        fixed = s.get("fixed", {})
        if fixed:
            lines += ["", "固定算法　" + "，".join("`" + k + "=" + repr(v) + "`" for k, v in fixed.items())]
        rows = []
        for name, field in s["params"].items():
            if name in {"inferred_sources", "opaque_sources"}:
                continue
            if name in {"code", "target_code", "metric_code"}:
                default = "见节点编辑器"
            else:
                default = literal(s["defaults"].get(name))
            description = CONFIG.get(name) or field.get("description") or field.get("title", name)
            choices = field.get("enum")
            if choices:
                description += " 可选 " + "、".join(map(str, choices)) + "。"
            rows.append((name, default, description))
        opts = s.get("selector_options") or s.get("class_options", {})
        # 优先解释该条示例实际设置的选项，再列出同算法的常用参数。
        example_options = [
            key.value
            for node in ast.walk(ast.parse(g["example"]))
            if isinstance(node, ast.keyword) and node.arg == "options" and isinstance(node.value, ast.Dict)
            for key in node.value.keys
            if isinstance(key, ast.Constant) and key.value in opts
        ]
        for name in list(dict.fromkeys([*example_options, *opts]))[:6]:
            spec = opts[name]
            description = (spec.get("description") or "算法构造参数。").split("\n")[0].replace("|", "\\|")
            rows.append(("options." + name, literal(spec.get("default")), description))
        model = fixed.get("model")
        if model:
            info = regressor_catalog().get(model) or model_catalog()[model]
            rows.extend(
                ("params." + n, literal(v), MODEL_KNOBS.get(n, "底层模型的构造参数。"))
                for n, v in info["params"].items()
            )
        if rows:
            lines += ["", "| 配置项 | 初始值 | 作用 |", "| --- | --- | --- |"]
            lines += [f"| `{n}` | {v} | {d} |" for n, v, d in rows]
        lines += ["", "**调用示例**", "", "```python", g["example"], "```"]
    return "\n".join(lines) + "\n"


def build():
    catalog = operator_catalog()
    DEST.mkdir(exist_ok=True)
    counts = []
    for group, slug in GROUPS.items():
        items = [(k, v) for k, v in catalog.items() if v["group"] == group]
        (DEST / (slug + ".md")).write_text(chapter(group, items), encoding="utf8")
        counts.append(f"| [{group}]({slug}.md) | {len(items)} |")
    if {s["group"] for s in catalog.values()} != set(GROUPS):
        raise ValueError("目录存在未登记的算子分类")
    index = [
        "# 流程画布算子手册",
        "",
        "在左侧节点库单击算子，展开右栏的「使用说明与示例」，即可查看对应条目。此处按画布分类收录全部算子，也包含旧画布回放使用的历史节点。",
        "",
        "| 分类 | 算子数 |",
        "| --- | ---: |",
        *counts,
        "",
        "## 示例环境",
        "",
        "先运行 {download}`流程画布算子 Notebook <../../examples/flow_canvas_operators.ipynb>`。其中的分类、回归、规则和输出目录可复用于各页的示例。[在仓库中查看 Notebook](../../examples/flow_canvas_operators.ipynb)。",
        "",
        "| 变量 | 准备方式与用途 |",
        "| --- | --- |",
        "| `flow`、`sources`、`selection`、`custom` | 分别为 `hscredit.web` 下的 `flow_operators`、`flow_sources`、`flow_selectors`、`custom_operators` 模块。 |",
        "| `workspace`、`asset`、`output` | 临时工作空间、已注册数据的元信息、制品输出目录。 |",
        "| `data`、`labeled_data`、`model_data` | 原始贷款记录、带坏样本标签的表、仅保留候选特征与上下文的表。 |",
        "| `parts`、`cutoff` | 训练与评估分区的名称、比例及固定 id。时间拆分示例使用的日期边界。 |",
        "| `samples`、`train`、`test` | 分类样本对象及其训练、评估两张表。 |",
        "| `calibration`、`reference`、`unlabeled` | 单独预留的校准表、稳定性对照表、无标签预训练表。 |",
        "| `reg_samples`、`reg_train`、`reg_test` | 目标为贷款金额的回归样本及两个分区。 |",
        "| `selected`、`classifier`、`regressor`、`business_rule`、`model_source` | Notebook 已拟合的筛选结果、分类/回归制品、年龄规则及兼容旧流程的分类数据。 |",
        "",
        "## 阅读生成的脚本",
        "",
        "每个节点对应一个 Python 调用。普通数据参数沿用上游变量。具名端口明确区分左表与右表、模型与校准集、筛后数据与筛选器。多个分支分别计算，汇合时引用对应产物。制品调用中的 `n1`、`n2` 等编号与任务下载文件对应。",
        "",
        "```{toctree}",
        ":hidden:",
        "",
        *GROUPS.values(),
        "```",
        "",
    ]
    (DEST / "index.md").write_text("\n".join(index), encoding="utf8")


if __name__ == "__main__":
    build()
