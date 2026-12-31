"""三方测试画布，按字段投影取数，独立绑定标签并生成完整报告和页面预览。"""

from . import analysis
from .execution import selected_columns
from .form_catalog import BINNING
from .task_flow import LABELS, pick


def build(add, config):
    add("third_party_source", "读取三方测试字段", pick(config, "dataset_id", "dataset_revision", "features"))
    overdue = config["label_mode"] == "overdue"
    add("third_party_overdue" if overdue else "third_party_target", "生成逾期标签" if overdue else "绑定测试标签", pick(config, *LABELS))
    report = pick(config, *BINNING, "date", "amount", "freq", "pictures", "corr", "dropna", "margins", "long_format", scopes=("binning", "feature_bins", "feature_report", "excel_writer"))
    add("third_party_report", "三方特征分箱与分析报告", report)
    add("third_party_preview", "登记图表与章节预览", {})


def _source(ctx, value, params):
    ctx.progress(3, f"正在读取数据快照，共 {len(params['features'])} 个分析字段")
    return ctx.workspace.read_dataset(params["dataset_id"], params.get("dataset_revision"), columns=selected_columns(ctx.config) or None)


def _labels(ctx, data, params):
    return analysis._third_party_labels(data, ctx.config)


def _report(ctx, sample, params):
    data, labels, dropped = sample
    return analysis._third_party_report(data, labels, ctx.config, ctx.directory, ctx.progress), dropped


def _preview(ctx, value, params):
    result, dropped = value
    return analysis._third_party_result(result, dropped, ctx.config, ctx.directory, ctx.progress)


OPERATORS = {
    "third_party_source": _source,
    "third_party_target": _labels,
    "third_party_overdue": _labels,
    "third_party_report": _report,
    "third_party_preview": _preview,
}
