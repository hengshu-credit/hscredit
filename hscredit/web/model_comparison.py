"""为任务详情和 Excel 汇总同一批已拟合模型的跨样本、跨标签结果。"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from hscredit.core.metrics import MonitoringBaseline
from hscredit.core.metrics._semantics import validate_amounts
from hscredit.core.models._contracts import positive_probability
from hscredit.core.models.base import _evaluate_binary_predictions
from hscredit.report._comparison_curves import comparison_curves
from hscredit.utils.dates import date_groups, frequency_name
from hscredit.utils.overdue import overdue_label
from .models import canonical_model_params

_METRICS = (
    ("AUC", "max", True, "好坏样本的排序区分度，平分计半。单类留空。"),
    ("KS", "max", True, "好坏样本累计分布的最大绝对差，单类取 0。"),
    ("Gini", "max", False, "两类齐全时为 2 × AUC − 1，单类取 0。"),
    ("平均精确率", "max", True, "以各阈值的召回率增量加权精确率（AP），没有坏样本时留空。"),
    ("LIFT@10%", "max", False, "风险最高的 10% 样本坏率 ÷ 总体坏率。人数向上取整，同分按比例计入。"),
    ("准确率", "max", True, "按任务阈值正确分类的样本数 ÷ 有效样本数。"),
    ("精确率", "max", True, "判为坏且实际为坏的样本数 ÷ 判为坏的样本数，分母为零取 0。"),
    ("召回率", "max", True, "判为坏且实际为坏的样本数 ÷ 实际坏样本数，分母为零取 0。"),
    ("F1", "max", True, "精确率与召回率的调和平均值，分母为零取 0。"),
    ("Brier", "min", False, "坏样本概率与实际 0/1 标签之差的平方均值。"),
    ("LogLoss", "min", False, "平均负对数似然，误判且置信度高的样本损失更大。"),
    ("PSI", "min", False, "与同标签训练集有效样本相比的预测概率分布偏移。训练集为基准，留空。"),
)
_CLASSIFICATION_NAMES = {"Accuracy": "准确率", "Precision": "精确率", "Recall": "召回率"}


def _label_details(names, config):
    target = config.get("target")
    definitions = {}
    if config.get("label_mode") == "overdue":
        op = config.get("overdue_operator", ">")
        for field in config["overdue"]:
            for dpd in config["dpds"]:
                definitions[overdue_label(field, dpd, op)] = f"{field} {op} {dpd:g}"
    elif isinstance(target, dict):
        for name, definition in target.items():
            if isinstance(definition, dict):
                op = definition.get("operator")
                value = definition["value"] if op else 1
                definitions[name] = f"{definition['field']} {op or '=='} {value!r}"
            else:
                definitions[name] = "传入标签值为 1"
    else:
        for name in names:
            default = config.get("positive_label", 1) if name == target else 1
            value = config.get("positive_labels", {}).get(name, default)
            definitions[name] = f"{name} == {value!r}"
    missing = {"drop": "排除", "positive": "计为坏样本", "negative": "计为好样本", "raise": "遇缺失报错"}
    return [
        {
            "标签": name,
            "用途": "训练与评估" if i == 0 else "仅评估",
            "坏样本定义": definitions[name],
            "缺失处理": missing[config.get("handle_missing_target", "drop")],
            "剔除灰样本": "是" if config.get("del_grey") else "否",
        }
        for i, name in enumerate(names)
    ]


def _complete_groups(groups):
    """真实组名即便是缺失标记也不与空值合并。"""
    if not groups.isna().any():
        return groups
    missing = "（缺失）"
    while groups.eq(missing).any():
        missing += "＊"
    return groups.fillna(missing)


def _dimensions(frame, config, info):
    yield "总体", pd.Series("全部", index=frame.index)
    period = None
    if config.get("date"):
        dates = pd.to_datetime(frame[config["date"]], errors="coerce")
        freq = frequency_name(config.get("freq", "M"))
        period = {"Y": "年度", "Q": "季度", "M": "月份", "W": "周次", "D": "日期"}.get(freq, f"时间（{freq}）")
        info.update(时间字段=config["date"], 时间频率=freq)
        info["日期起点"] = str(dates.min().date()) if dates.notna().any() else None
        info["日期终点"] = str(dates.max().date()) if dates.notna().any() else None
        yield period, _complete_groups(date_groups(dates, freq))
    if config.get("group"):
        group = config["group"]
        info["分组字段"] = group
        yield group if group not in ("总体", period) else f"分组（{group}）", _complete_groups(frame[group].astype("string"))


def _trend_slices(dimensions, config):
    """按行位置复用分布表的分组，时间、客群及客群内时间各自独立。"""
    period = dimensions[1][1] if config.get("date") else None
    group = dimensions[-1][1] if config.get("group") else None
    if period is not None:
        for value, indices in period.groupby(period, sort=True, observed=True).indices.items():
            yield "时间", None, str(value), indices
    if group is not None:
        for value, indices in group.groupby(group, sort=True, observed=True).indices.items():
            yield "分组", str(value), None, indices
    if period is not None and group is not None:
        for (name, value), indices in group.groupby([group, period], sort=True, observed=True).indices.items():
            yield "分组时间", str(name), str(value), indices


def _distribution(frame, mapped, config, info, dimensions):
    """每个维度独立汇总，分母是当前样本集。件数、金额分别按标签有效行统计。"""
    amount = None
    if config.get("amount"):
        info["金额字段"] = config["amount"]
        amount = validate_amounts(frame[config["amount"]], len(frame))
    for dimension, groups in dimensions:
        for label, values in mapped.items():
            counts = pd.DataFrame({"目标": values}, index=frame.index)
            if amount is not None:
                counts["金额"] = amount
                counts["有效金额"] = counts["金额"].where(values.notna(), 0)
                counts["坏样本金额"] = counts["金额"].where(values.eq(1), 0)
            grouped = counts.groupby(groups, observed=True, sort=True)
            totals = grouped["目标"].agg(["size", "count", "sum"])
            if amount is not None:
                totals = totals.join(grouped[["金额", "有效金额", "坏样本金额"]].sum())
            for group, row in totals.iterrows():
                size, valid, bad = int(row["size"]), int(row["count"]), int(row["sum"])
                result = {
                    "数据集": info["数据集"],
                    "标签": label,
                    "维度": dimension,
                    "分组": str(group),
                    "样本数": size,
                    "样本占比": size / len(frame),
                    "有效样本数": valid,
                    "排除样本数": size - valid,
                    "好样本数": valid - bad,
                    "坏样本数": bad,
                    "坏样本率": bad / valid if valid else None,
                }
                if amount is not None:
                    valid_sum, bad_sum = float(row["有效金额"]), float(row["坏样本金额"])
                    result.update(金额合计=float(row["金额"]), 有效金额=valid_sum, 坏样本金额=bad_sum, 金额坏率=bad_sum / valid_sum if valid_sum else None)
                yield result


def comparison_context(frames, mapped, config, source_name, dropped, *, partitions=None):
    """以训练与报告共用的行索引建立数据集及标签目录，不重复读取快照。"""
    labels = list(next(iter(mapped.values())))
    bindings = iter(([config["test_dataset"]] if config.get("test_dataset") else []) + config.get("evaluation_datasets", []))
    datasets, distribution = [], []
    for name, frame in frames.items():
        internal = name in ("训练集", "留出测试集")
        revision = config.get("dataset_revision") if internal else next(bindings, {}).get("revision")
        info = {
            "数据集": name,
            "来源": (source_name or config.get("dataset_id")) if internal else name.partition(" · ")[2] or name,
            "版本": revision,
            "样本数": len(frame),
            "特征数": len(config["features"]),
            "拆分前主标签排除数": dropped if name == "训练集" else None,
        }
        dimensions = list(_dimensions(frame, config, info))
        distribution.extend(_distribution(frame, mapped[name], config, info, dimensions))
        if partitions is not None:
            partitions[name] = list(_trend_slices(dimensions, config))
        datasets.append(info)
    return {
        "primary_label": labels[0],
        "preferred_dataset": datasets[int(len(datasets) > 1)]["数据集"],
        "threshold": config["threshold"],
        "labels": _label_details(labels, config),
        "datasets": datasets,
        "distribution": distribution,
        "metrics": [dict(name=name, direction=direction, percent=percent, description=description) for name, direction, percent, description in _METRICS],
        "performance": [],
        "trends": [],
        "curves": [],
        "models": [],
    }


def _performance(y, probability, reference, threshold, direction, extra):
    if not len(y):
        return {}
    values = _evaluate_binary_predictions(
        y,
        probability,
        (probability >= threshold).astype(int),
        metrics=["auc", "ks", "gini", "lift_10", "accuracy", "precision", "recall", "f1", "brier", "logloss"],
        score_direction=direction,
    )
    if y.any():
        values["平均精确率"] = average_precision_score(y, probability)
    if reference is not None:
        values["PSI"] = reference.evaluate(probability)["PSI"]
    if y.min() != y.max():
        for metric in extra:
            values[metric.name] = metric.evaluate(y, probability)
    return {_CLASSIFICATION_NAMES.get(k, k): float(v) for k, v in values.items() if np.isfinite(v)}


def append_performance(result, name, frames, mapped, probabilities, *, direction="higher_risk", metrics=(), partitions=None):
    """按当前标签独立取有效行，保留单类和全空组合。训练概率只作同标签 PSI 基准。"""
    existing = {m[0] for m in _METRICS}
    extra = [m for m in metrics if m.name not in existing]
    if not result["performance"]:
        for metric in extra:
            result["metrics"].append(dict(name=metric.name, direction="max" if metric.greater_is_better else "min", percent=False, description="按单模型报告中配置的扩展指标计算。"))
        if direction == "higher_safe":
            result["metrics"][0]["description"] += "按报告配置，分值越高越安全。"
    references = {}
    for dataset, info in zip(frames, result["datasets"]):
        scores = np.asarray(probabilities[dataset], dtype=float)
        if partitions is None:
            config = {"date": info.get("时间字段"), "freq": info.get("时间频率", "M"), "group": info.get("分组字段")}
            slices = list(_trend_slices(list(_dimensions(frames[dataset], config, {})), config))
        else:
            slices = partitions[dataset]
        for label, series in mapped[dataset].items():
            valid = series.notna().to_numpy()
            target = series.fillna(0).to_numpy(dtype=int)
            y = target[valid]
            p = scores[valid]
            values = _performance(y, p, references.get(label), result["threshold"], direction, extra)
            identity = {"模型": name, "数据集": dataset, "标签": label}
            result["curves"].append({**identity, **comparison_curves(y, p, result["threshold"], direction=direction)})
            if dataset == "训练集" and len(p) and (slices or len(frames) > 1):
                # 对每个模型、每个评估口径只拟合一次训练基准。训练集的子组也和全训练集比较。
                references[label] = MonitoringBaseline().fit(p)
            result["performance"].append(
                {
                    **identity,
                    "有效样本数": len(y),
                    "坏样本率": float(y.mean()) if len(y) else None,
                    **{metric["name"]: values.get(metric["name"]) for metric in result["metrics"]},
                }
            )
            for dimension, group, period, indices in slices:
                positions = indices[valid[indices]]
                actual = target[positions]
                values = _performance(actual, scores[positions], references.get(label), result["threshold"], direction, extra)
                result["trends"].append(
                    {
                        **identity,
                        "维度": dimension,
                        "分组": group,
                        "期间": period,
                        "样本数": len(indices),
                        "有效样本数": len(actual),
                        "坏样本数": int(actual.sum()),
                        "坏样本率": float(actual.mean()) if len(actual) else None,
                        **{metric["name"]: values.get(metric["name"]) for metric in result["metrics"]},
                    }
                )


def add_candidate(result, key, entry, config, frames, mapped, report, test_scores, importance, summary, best_key, *, partitions=None):
    """复用主报告预测。外部样本若有缺失主标签，重新对齐其全量特征后一次预测所有口径。"""
    name = entry["name"]
    predictions = {"训练集": report._datasets[report._train_key].y_proba}
    for dataset, frame in list(frames.items())[1:]:
        if (dataset == "留出测试集" or (config.get("test_dataset") and dataset == result["preferred_dataset"])) and len(frame) == len(test_scores):
            predictions[dataset] = test_scores
        else:
            model = report.model
            predictions[dataset] = positive_probability(model.predict_proba(frame[config["features"]]), model.classes_, positive_class=1) if len(frame) else []
    append_performance(result, name, frames, mapped, predictions, direction=report.score_direction, metrics=report.metrics, partitions=partitions)
    params = {**entry["params"], **canonical_model_params(key, config["model_params"].get(key, {})), **canonical_model_params(key, summary.get("最佳参数", {}))}
    validation = f"{config['cv']} 折交叉验证" if config.get("cv") else "训练内单次验证" if summary else "直接拟合"
    result["models"].append(
        {
            "模型": name,
            "标识": key,
            "训练标签": result["primary_label"],
            "输入特征数": len(config["features"]),
            "验证方式": validation,
            "验证AUC": float(summary["最佳得分"]) if summary else None,
            "分类阈值": result["threshold"],
            "默认模型": "是" if key == best_key else "否",
            "模型参数": json.dumps(params, ensure_ascii=False, default=str),
            "主要特征": "、".join(map(str, importance.index[:5])),
            "随机种子": config["random_state"],
            "试验次数": len(summary.get("试验", [])),
            "评分转换": "是" if config.get("scorecard") else "否",
        }
    )
    # 只给本模型的工作簿传入自己的评估行。各标签严格共用同一份预测概率。
    if len(result["labels"]) > 1:
        return {
            "primary_label": result["primary_label"],
            "preferred_dataset": result["preferred_dataset"],
            "threshold": result["threshold"],
            "metrics": result["metrics"],
            "labels": result["labels"],
            "performance": [row for row in result["performance"] if row["模型"] == name],
            "curves": [row for row in result["curves"] if row["模型"] == name],
        }
