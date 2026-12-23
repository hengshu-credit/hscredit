"""模型实验、独立样本评估与逐样本解释，统一委托模型和报告公共接口。"""

import joblib
import pandas as pd

from .analysis import _bind_training_label, train, training_partition
from .parameters import library_options, model_excel_options, model_report_options
from .workflows import bound_frames, ReportBundle


def experiment(workspace, config, directory, progress):
    screening = None
    if config.get("selector") == "iv_batch":
        screening = screen_features(workspace, config, progress)
        selected = screening.loc[screening["入选"], "特征名"].tolist()
        if not selected:
            raise ValueError("没有原始特征达到 IV 阈值，请调整筛选阈值")
        config = {**config, "features": selected, "selector": "none"}
        progress(40, f"已从 {len(screening)} 个字段选出 {len(selected)} 个，正在读取训练数据")
    frames = bound_frames(workspace, config)
    training = frames.pop(next(iter(frames)))
    result = train(training, config, directory, progress if screening is None else lambda p, msg: progress(40 + p * 3 // 5, msg), extra_frames=frames)
    if screening is not None:
        from .job_reports import write_result_workbook
        from .storage import records

        table = {"训练集分批 IV 预筛": records(screening)}
        path = write_result_workbook(directory, {"tables": table}, "selection.xlsx")
        result["tables"].update(table)
        result["artifacts"].append(path.name)
        result["note"] += f" 训练集分批 IV 预筛从 {len(screening)} 个原始字段选出 {len(selected)} 个。"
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
                names = [opts[key]] if isinstance(opts[key], str) else opts[key]
                opts[key] = [name for name in names if name in batch]
        selector = IVSelector(threshold=config["selector_threshold"], target=None, **opts).fit(values, y)
        chosen = set(selector.selected_features_)
        result.extend({"特征名": name, "训练样本数": len(y), "缺失率": float(values[name].isna().mean()), "IV": selector.scores_.get(name), "入选": name in chosen} for name in batch)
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


def evaluate_model(model, key, X_train, y_train, frames, mapped, config, directory, reference_rules):
    from hscredit.report import auto_model_report
    from hscredit.core.viz import plot_model_feature_importance

    bundle = ReportBundle(directory, prefix=key + "_")
    dimensions = [config[k] for k in ("amount", "date", "group") if config.get(k)]
    report_fields = list(dict.fromkeys([*config["features"], *dimensions]))
    for index, label in enumerate(next(iter(mapped.values()))):
        datasets = {}
        status_by_sample = {}
        for name, frame in frames.items():
            values = mapped[name][label].dropna()
            if values.nunique() < 2:
                bundle.table(f"{key} / {name} / {label}", pd.DataFrame([{"状态": "标签不足两个类别，无法计算 AUC/KS", "有效样本": len(values)}]))
                status_by_sample[name] = f"有效样本 {len(values)} 行，类别不足两类"
                continue
            datasets[name] = (frame.loc[values.index, report_fields], values)
            status_by_sample[name] = "已评估"
        title = f"跨样本指标 / {key} / {label}"
        status_row = pd.DataFrame([{"统计项": "评估状态", **status_by_sample}])
        if not datasets:
            if len(frames) > 1:
                bundle.table(title, status_row)
            continue
        report = auto_model_report(model, datasets=datasets, features=config["features"], rules=reference_rules, verbose=False, **model_report_options(config))
        metrics = report.get_metrics()
        if len(frames) > 1:
            comparison = metrics.reindex(columns=["统计项", *frames])
            bundle.table(title, pd.concat([comparison, status_row], ignore_index=True))
        for name in datasets:
            bundle.table(f"{key} / {name} / {label} / 评估指标", metrics[["统计项", name]])
        filename = f"report_{key}.xlsx" if index == 0 else f"report_{key}_label_{index}.xlsx"
        status = report.to_excel(str(directory / filename), mode="strict", return_result=True, **model_excel_options(config))
        status.ensure_publishable()
        bundle.table(f"{key} / {label} / 报告状态", status.status_table())
        bundle.workbook(filename)
    if config.get("explain"):
        X = X_train.sample(min(200, len(X_train)), random_state=config["random_state"])
        try:
            predictor, inputs = explanation_inputs(model, X)
            bundle.plot(f"{key} / 重要性、SHAP与变量交互（模型输入字段）", lambda: plot_model_feature_importance(predictor, inputs, y_train.loc[X.index], importance_source="shap", show=False, **{"background_size": min(50, len(X)), "left_top_n": 20, "right_top_n": 3, "dpi": 110, **library_options(config, "importance")}), dpi=library_options(config, "importance").get("dpi", 110))
        except (ImportError, ValueError, TypeError, RuntimeError) as exc:
            bundle.table(f"{key} / SHAP状态", pd.DataFrame([{"状态": "解释失败", "原因": str(exc)}]))
    return bundle.result()


def sample_explanation(workspace, config, directory, progress):
    from hscredit.core.viz import plot_model_sample_shap
    from .serving import job_model_path

    model = joblib.load(job_model_path(workspace, config["source_job"], config["model_file"]))
    source = workspace.get("jobs", config["source_job"])["config"]
    background_path = workspace.path("jobs", config["source_job"]) / "explanation_background.parquet"
    background = pd.read_parquet(background_path) if background_path.exists() else workspace.read_dataset(source["dataset_id"], source["dataset_revision"], columns=source["features"])
    data = workspace.read_dataset(config["dataset_id"], config["dataset_revision"], columns=list(background))
    bundle = ReportBundle(directory)
    predictor, background = explanation_inputs(model, background)
    _, samples = explanation_inputs(model, data.iloc[config["sample_rows"]])
    for i, row in enumerate(config["sample_rows"]):
        progress(10 + int(i / len(config["sample_rows"]) * 80), f"解释第 {row + 1} 行样本")
        bundle.plot(f"第 {row + 1} 行预测解释", lambda: plot_model_sample_shap(predictor, samples.iloc[[i]], background, show=False, **{"background_size": min(50, len(background)), "dpi": 110, **library_options(config, "sample_shap")}), dpi=library_options(config, "sample_shap").get("dpi", 110))
    return bundle.result()
