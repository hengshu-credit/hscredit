"""模型构建与样本解释的任务画布及节点间传递的运行数据。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from . import analysis
from .execution import selected_columns
from .form_catalog import BINNING, DIMENSIONS
from .task_flow import LABELS, pick


@dataclass
class ModelInput:
    """同一批快照与有效配置，分批预筛只覆盖本次训练使用的字段。"""

    data: pd.DataFrame
    config: dict
    directory: Path
    progress: Callable
    extra_frames: Optional[dict] = None
    source_name: Optional[str] = None
    screening: Optional[pd.DataFrame] = None


@dataclass
class ModelSamples:
    """各候选共用同一次划分、基准分箱和按原始行号对齐的标签。"""

    source: ModelInput
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    population: str
    dropped: int
    reference_rules: dict
    report_train: pd.DataFrame
    report_test: pd.DataFrame
    report_frames: dict
    report_labels: dict


@dataclass
class FittedCandidates:
    """全部训练结束后才开始出报告，避免逐份报告重复拟合。"""

    samples: ModelSamples
    fitted: dict
    probabilities: dict
    summaries: dict
    scores: dict
    trials: list
    validation_label: str
    best_key: str


@dataclass
class ModelReports:
    candidates: FittedCandidates
    tables: dict
    table_headers: dict
    curves: dict
    visuals: dict
    artifacts: list
    comparison: Optional[dict]


def needs_comparison(config):
    return not config.get("workflow") or config.get("model_mode") == "compare"


def build(add, config):
    """按实验、对比、样本解释及可选预筛配置编排节点。"""
    if config["kind"] == "explain":
        add("explanation_source", "加载模型与背景样本", pick(config, "source_job", "model_file", "dataset_id", "dataset_revision"))
        add("explanation_report", "生成逐样本解释图", pick(config, "sample_rows", scopes=("sample_shap",)))
        return

    batch = config.get("workflow") and config.get("selector") == "iv_batch"
    if batch:
        add("model_screen", "训练集分批 IV 预筛", pick(config, "selector", "selector_threshold", scopes=("selector",)))
    add("model_source", "读取训练与评估快照", pick(config, "dataset_id", "dataset_revision", "features", "test_dataset", "evaluation_datasets"))
    add("model_samples", "绑定标签、划分样本与拟合基准分箱", pick(config, *LABELS, *BINNING, "sample_key", "use_holdout", "test_size", "random_state", scopes=("binning",)))
    # 非分批筛选随模型在各训练折内拟合，不能提前应用于全部候选样本。
    options = () if batch else ("selector", "selector_threshold")
    scopes = ("tuner", "sampler") if batch else ("selector", "tuner", "sampler")
    training = pick(config, *options, "models", "model_params", "model_fit_params", "threshold", "cv", "search", "search_spaces", "n_iter", scopes=scopes)
    add("model_candidates", "候选模型训练与预测", training)
    report = pick(config, *DIMENSIONS, "scorecard", "pdo", "base_score", "explain", scopes=("score_transform", "model_report", "model_excel", "model_bins", "importance", "roc", "ks", "lift", "confusion"))
    add("model_evaluation", "模型评估与报告", report)
    if needs_comparison(config):
        add("model_comparison", "生成模型对比报告", pick(config, "model_mode", scopes=("comparison",)))
    add("model_result", "导出最优模型与汇总结果", {})


def _screen(ctx, value, params):
    from .experiments import screen_features

    return screen_features(ctx.workspace, ctx.config, ctx.progress)


def _read(ctx, screening, params):
    if ctx.config.get("workflow"):
        from .experiments import read_experiment

        return read_experiment(ctx.workspace, ctx.config, ctx.directory, ctx.progress, screening)
    data = ctx.workspace.read_dataset(params["dataset_id"], params.get("dataset_revision"), columns=selected_columns(ctx.config) or None)
    return ModelInput(data, ctx.config, ctx.directory, ctx.progress)


def _result(ctx, reports, params):
    from .experiments import add_screening_result

    return add_screening_result(reports.candidates.samples.source, analysis._model_result(reports))


def _explanation_source(ctx, value, params):
    from .experiments import explanation_source

    return explanation_source(ctx.workspace, params)


def _explanation_report(ctx, source, params):
    from .experiments import explanation_report

    return explanation_report(source, params, ctx.directory, ctx.progress)


OPERATORS = {
    "model_screen": _screen,
    "model_source": _read,
    "model_samples": lambda ctx, source, params: analysis._prepare_model_samples(source),
    "model_candidates": lambda ctx, samples, params: analysis._fit_candidates(samples),
    "model_evaluation": lambda ctx, candidates, params: analysis._evaluate_candidates(candidates),
    "model_comparison": lambda ctx, reports, params: analysis._compare_candidates(reports),
    "model_result": _result,
    "explanation_source": _explanation_source,
    "explanation_report": _explanation_report,
}
