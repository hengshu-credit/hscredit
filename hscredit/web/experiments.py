"""模型实验、独立样本评估与逐样本解释，统一委托模型和报告公共接口。"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import gc
import itertools
import multiprocessing
import os
import warnings

import joblib
import pandas as pd
import psutil

from .analysis import _bind_training_label, _report_callback, train, training_partition
from .dictionary_labels import feature_map, model_dictionary_options, report_dictionary
from .parameters import library_options, model_excel_options, model_report_options, report_identifiers
from .workflows import bound_frames, ReportBundle
from .job_output import preview_table


def experiment(workspace, config, directory, progress):
    screening = screen_features(workspace, config, progress) if config.get("selector") == "iv_batch" else None
    source = read_experiment(workspace, config, directory, progress, screening)
    result = train(source.data, source.config, directory, source.progress, extra_frames=source.extra_frames, source_name=source.source_name)
    return add_screening_result(source, result)


def read_experiment(workspace, config, directory, progress, screening):
    from .task_model import ModelInput

    if screening is not None:
        selected = screening.loc[screening["入选"], "特征名"].tolist()
        if not selected:
            raise ValueError("没有原始特征达到 IV 阈值，请调整筛选阈值")
        config = {**config, "features": selected, "selector": "none"}
        progress(40, f"已从 {len(screening)} 个字段选出 {len(selected)} 个，正在读取训练数据")
    frames = bound_frames(workspace, config)
    training_name = next(iter(frames))
    training = frames.pop(training_name)
    name = training_name.partition(" · ")[2] if config.get("model_mode") else None
    notify = progress if screening is None else lambda p, msg: progress(40 + p * 3 // 5, msg)
    return ModelInput(training, config, directory, notify, frames, name, screening)


def add_screening_result(source, result):
    screening = source.screening
    if screening is not None:
        from .job_reports import write_result_workbook
        from .storage import records

        table = {"训练集分批 IV 预筛": records(screening)}
        path = write_result_workbook(source.directory, {"tables": table}, "selection.xlsx")
        result["tables"].update(table)
        result["artifacts"].append(path.name)
        result["note"] += f" 训练集分批 IV 预筛从 {len(screening)} 个原始字段选出 {len(source.config['features'])} 个。"
    return result


def screen_features(workspace, config, progress):
    """仅在训练行拟合原始字段分箱和 IV，按列投影避免加载整张宽表。"""
    from hscredit.core.selectors import IVSelector
    from .execution import selected_columns
    from .parameters import binning_params

    meta = workspace.dataset_version(config["dataset_id"], config["dataset_revision"], include_examples=False)
    base = {**config, "features": []}
    data = workspace.read_snapshot_columns(meta, selected_columns(base))
    clean, _, target, _ = _bind_training_label(data, config)
    rows = clean.index
    if not config.get("test_dataset") and config.get("use_holdout", True):
        rows, _ = training_partition(clean, target, config)
    y = clean.loc[rows, target]
    features = config["features"]
    names = feature_map(meta, features)
    settings = {"bin_params": binning_params(config), "n_jobs": 1, **library_options(config, "selector")}
    # 已单独传入 y，名为 target 的普通字段仍须参与分箱。
    if settings["bin_params"] is not None:
        settings["bin_params"] = {**settings["bin_params"], "target": None}
    result = []
    for start in range(0, len(features), 64):
        batch = features[start : start + 64]
        progress(2 + 37 * start // len(features), f"训练集分批 IV 预筛（{start}/{len(features)}）")
        values = workspace.read_snapshot_columns(meta, batch).loc[rows]
        opts = dict(settings)
        for key in ("include", "exclude", "force_drop"):
            if opts.get(key):
                fields = [opts[key]] if isinstance(opts[key], str) else opts[key]
                opts[key] = [name for name in fields if name in batch]
        selector = IVSelector(threshold=config["selector_threshold"], target=None, **opts).fit(values, y)
        chosen = set(selector.selected_features_)
        result.extend({"特征名": name, **({"中文名称": names.get(name, "")} if names else {}), "训练样本数": len(y), "缺失率": float(values[name].isna().mean()), "IV": selector.scores_.get(name), "入选": name in chosen} for name in batch)
        preview_table("训练集分批 IV 预筛", result)
    return pd.DataFrame(result)


def explanation_inputs(model, frame):
    """复用拟合时的预处理，让 SHAP 看见模型实际收到的字段与尺度。"""
    from sklearn.pipeline import Pipeline
    from hscredit.core.models import ProbabilityScoreCard

    if isinstance(model, ProbabilityScoreCard) and isinstance(getattr(model, "model_", None), Pipeline):
        model = model.model_
    if isinstance(model, Pipeline):
        if len(model.steps) > 1:
            frame = model[:-1].transform(frame)
        model = model.steps[-1][1]
    return model, frame


def _plot_worker_init():
    """子进程只负责独立画布，复用平台字体与单线程数值计算预算。"""
    import matplotlib as mpl
    from threadpoolctl import threadpool_limits
    from ._worker import _plot_font_settings

    mpl.rcParams.update(_plot_font_settings())
    threadpool_limits(limits=1)


def _plot_feature(task):
    from hscredit.report.model_report import _render_feature_plots
    from hscredit.core.viz.utils import _threaded_agg_rendering

    with warnings.catch_warnings(), _threaded_agg_rendering():
        warnings.simplefilter("ignore", UserWarning)
        result = _render_feature_plots(task)
    # Agg 画布有循环引用，长批次中主动回收避免图像缓冲区积压。
    gc.collect(1)
    return result


def _plot_batch(tasks, count, notify):
    """只提交有限数量的单列任务，保持输入顺序，不复制模型或整张宽表。"""
    budget = int(os.environ.get("HSCREDIT_PLATFORM_CPU_BUDGET", "1"))
    available = psutil.virtual_memory().available
    workers = max(1, min(budget, 6, available // (640 * 1024**2), count))
    notify("绘图", 0, count)
    if workers == 1:
        for i, task in enumerate(tasks, 1):
            yield _plot_feature(task)
            if i % 10 == 0 or i == count:
                notify("绘图", i, count)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_plot_worker_init) as pool:
        pending = deque(pool.submit(_plot_feature, task) for task in itertools.islice(tasks, workers * 2))
        done = 0
        while pending:
            result = pending.popleft().result()
            done += 1
            task = next(tasks, None)
            if task is not None:
                pending.append(pool.submit(_plot_feature, task))
            if done % 10 == 0 or done == count:
                notify("绘图", done, count)
            yield result


def _evaluation_tables(bundle, key, label, evaluation, frames):
    """额外标签只取既有评估结果，兼容工作台的跨样本表和按样本指标表。"""
    rows = [row for row in evaluation["performance"] if row["标签"] == label]
    table = pd.DataFrame(rows).set_index("数据集").drop(columns=["标签", "模型"]).T
    table = table.rename(index={"有效样本数": "样本数"}).rename_axis("统计项").reset_index()
    if len(frames) > 1:
        bundle.table(f"跨样本指标 / {key} / {label}", table)
    for name in frames:
        bundle.table(f"{key} / {name} / {label} / 评估指标", table[["统计项", name]])


def evaluate_model(model, key, X_train, y_train, frames, mapped, config, directory, reference_rules, *, comparison=None, primary_report=None, progress=None):
    from hscredit.report import auto_model_report
    from hscredit.core.viz import plot_model_feature_importance

    bundle = ReportBundle(directory, prefix=key + "_")
    dimensions = [config[k] for k in ("amount", "date", "group") if config.get(k)]
    report_fields = list(dict.fromkeys([*config["features"], *dimensions]))
    training_fields = list(dict.fromkeys([*report_fields, *report_identifiers(config)]))
    label_count = len(next(iter(mapped.values())))
    source = report_dictionary(*frames.values())
    excel_options = model_dictionary_options(model_excel_options(config), source, config["features"], frame=X_train)
    evaluation = getattr(primary_report, "_evaluation_comparison", None)
    explanations = {}
    if primary_report is not None and primary_report.model is model and primary_report._auto_shap and primary_report._model_explanation_cache:
        explanations[tuple(X_train.index)] = primary_report._model_explanation_cache
    for index, label in enumerate(next(iter(mapped.values()))):

        notify = _report_callback(progress, index, label_count, f"标签 {index + 1}/{label_count} · {label} · ")
        notify("评估")
        if index and evaluation and config.get("model_mode") == "compare":
            # 模型对比仅按训练主标签生成一份完整模型报告，所有评估标签集中到同一工作簿。
            _evaluation_tables(bundle, key, label, evaluation, frames)
            notify("登记工作簿")
            continue
        datasets = {}
        status_by_sample = {}
        for name, frame in frames.items():
            values = mapped[name][label].dropna()
            if values.nunique() < 2:
                bundle.table(f"{key} / {name} / {label}", pd.DataFrame([{"状态": "标签不足两个类别，无法计算 AUC/KS", "有效样本": len(values)}]))
                status_by_sample[name] = f"有效样本 {len(values)} 行，类别不足两类"
                continue
            fields = training_fields if name == next(iter(frames)) else report_fields
            datasets[name] = (frame.loc[values.index, fields], values)
            status_by_sample[name] = "已评估"
        title = f"跨样本指标 / {key} / {label}"
        status_row = pd.DataFrame([{"统计项": "评估状态", **status_by_sample}])
        if not datasets:
            if len(frames) > 1:
                bundle.table(title, status_row)
            continue
        report = auto_model_report(model, datasets=datasets, features=config["features"], rules=reference_rules, verbose=False, **model_report_options(config))
        if index == 0 and evaluation:
            report._evaluation_comparison = evaluation
        # 作用域仅限本次 train() 的固定 frames、mapped 和配置。不同标签不可共享分箱/IV/KS。
        shared = None
        if comparison is not None and report.cache_policy == "full" and getattr(model, "binner", None) is None:
            shared = comparison.setdefault((label, tuple(datasets)), {})
            report._comparison_features = shared
            report._feature_bin_table_cache.update(shared.get("tables", {}))
            report._corr_cache = shared.get("corr")
        # 自动全局解释只依赖当前模型和输入样本。图中的标签仍由当前报告逐行绑定。
        first = next(iter(datasets))
        train_key = tuple(datasets[first][0].index) if first == next(iter(frames)) else None
        if report._auto_shap and train_key in explanations and report.cache_policy == "full":
            report._model_explanation_cache = explanations[train_key]
        report._feature_progress = notify
        if len(config["features"]) >= 64 and "n_jobs" not in library_options(config, "model_report") and "HSCREDIT_PLATFORM_CPU_BUDGET" in os.environ:
            report._render_feature_batch = lambda tasks, total: _plot_batch(tasks, total, notify)
        metrics = report.get_metrics()
        if len(frames) > 1:
            comparison_table = metrics.reindex(columns=["统计项", *frames])
            bundle.table(title, pd.concat([comparison_table, status_row], ignore_index=True))
        for name in datasets:
            bundle.table(f"{key} / {name} / {label} / 评估指标", metrics[["统计项", name]])
        filename = f"report_{key}.xlsx" if index == 0 else f"report_{key}_label_{index}.xlsx"
        options = dict(excel_options)
        if evaluation:
            model_name = evaluation["performance"][0]["模型"]
            options.setdefault("model_name", model_name)
            options.setdefault("project_desc", f"{model_name}使用「{evaluation['primary_label']}」训练。本页评估标签为「{label}」，其他口径使用同一已拟合模型。")
        status = report.to_excel(str(directory / filename), mode="strict", return_result=True, **options)
        status.ensure_publishable()
        if shared is not None:
            shared["tables"] = report._feature_bin_table_cache
            shared["corr"] = report._corr_cache
        if train_key is not None and report._auto_shap and report._model_explanation_cache:
            explanations[train_key] = report._model_explanation_cache
        notify("登记工作簿")
        bundle.table(f"{key} / {label} / 报告状态", status.status_table())
        bundle.workbook(filename)
        del report
        gc.collect()
    if config.get("explain"):
        X = X_train.sample(min(200, len(X_train)), random_state=config["random_state"])
        try:
            predictor, inputs = explanation_inputs(model, X)
            bundle.plot(f"{key} / 重要性、SHAP与变量交互（模型输入字段）", lambda: plot_model_feature_importance(predictor, inputs, y_train.loc[X.index], importance_source="shap", show=False, **{"background_size": min(50, len(X)), "left_top_n": 20, "right_top_n": 3, "dpi": 110, **library_options(config, "importance")}), dpi=library_options(config, "importance").get("dpi", 110))
        except (ImportError, ValueError, TypeError, RuntimeError) as exc:
            bundle.table(f"{key} / SHAP状态", pd.DataFrame([{"状态": "解释失败", "原因": str(exc)}]))
    return bundle.result()


def sample_explanation(workspace, config, directory, progress):
    return explanation_report(explanation_source(workspace, config), config, directory, progress)


def explanation_source(workspace, config):
    from .serving import job_model_path

    model = joblib.load(job_model_path(workspace, config["source_job"], config["model_file"]))
    source = workspace.get("jobs", config["source_job"])["config"]
    background_path = workspace.path("jobs", config["source_job"]) / "explanation_background.parquet"
    background = pd.read_parquet(background_path) if background_path.exists() else workspace.read_dataset(source["dataset_id"], source["dataset_revision"], columns=source["features"])
    data = workspace.read_dataset(config["dataset_id"], config["dataset_revision"], columns=list(background))
    return model, background, data


def explanation_report(source, config, directory, progress):
    from hscredit.core.viz import plot_model_sample_shap

    model, background, data = source
    bundle = ReportBundle(directory)
    predictor, background = explanation_inputs(model, background)
    _, samples = explanation_inputs(model, data.iloc[config["sample_rows"]])
    for i, row in enumerate(config["sample_rows"]):
        progress(10 + int(i / len(config["sample_rows"]) * 80), f"解释第 {row + 1} 行样本")
        bundle.plot(f"第 {row + 1} 行预测解释", lambda: plot_model_sample_shap(predictor, samples.iloc[[i]], background, show=False, **{"background_size": min(50, len(background)), "dpi": 110, **library_options(config, "sample_shap")}), dpi=library_options(config, "sample_shap").get("dpi", 110))
        preview_table("已生成的样本解释图", [{"图表": image["title"]} for image in bundle.images[-10:]])
    return bundle.result()
