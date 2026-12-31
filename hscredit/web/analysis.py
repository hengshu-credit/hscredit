"""工作台的探索、策略、训练和三方报告服务，复用 hscredit 公共能力。"""

import json
import re
from time import monotonic

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from hscredit.core.models._contracts import positive_probability
from .deployment import export_model
from .dictionary_labels import apply_summary_labels, feature_map, model_dictionary_options, report_dictionary, with_feature_map
from .execution import feature_report, reference_bins, validate_target_features
from .targets import label_map, overdue_options, source_columns, training_label, validate_columns
from .storage import records, write_json
from .explore_time import time_distribution
from .profiles import histogram_interval
from .job_output import preview_table, SUMMARY_FILE


from .parameters import binning_params, library_options, model_excel_options, model_report_options, report_identifiers
from .models import canonical_model_params, make_model, model_catalog, model_setting


def labeled_data(data, config, labels=None):
    features = config.get("features", [])
    validate_columns(data, features)
    validate_target_features(config)
    return _bind_training_label(data, config, labels)


def _bind_training_label(data, config, labels=None):
    """在原始行索引上绑定标签，也适用于仅投影标签与分组列的预筛任务。"""
    features = config.get("features", [])
    if labels is None:
        labels = label_map(data, config, evaluation=True)
    target, series = training_label(labels)
    # 派生标签同名字段可能已被用作特征，只在训练副本上绑定到空闲列。
    if target in features or config.get("label_mode") == "overdue" or isinstance(config.get("target"), dict):
        while target in data or target in features:
            target = "_" + target
    valid = series.notna()
    clean = data.copy(deep=False) if valid.all() else data.loc[valid].copy()
    clean[target] = series.loc[valid].astype(int)
    return clean, features, target, int((~valid).sum())


def explore(data, feature=None, other=None, bins=20, targets=None, positive_labels=None, freq="M"):
    return {**explore_summary(data, targets, positive_labels), **explore_charts(data, feature, other, bins, freq=freq), "correlation": numeric_correlation(data)}


def numeric_correlation(data):
    """早期探索接口和报告使用的数值 Pearson 矩阵。"""
    matrix = data.select_dtypes(include="number").corr()
    return {"columns": matrix.columns.tolist(), "values": json.loads(matrix.to_json(orient="values"))}


def explore_summary(data, targets=None, positive_labels=None, *, val_df=None, summary_params=None, features=None, duplicates=None, include_dictionary=True, evaluation=False, **options):
    """计算仅依赖数据及标签配置的字段概况。"""
    config = dict(kind="explore", targets=targets or [], positive_labels=positive_labels or {}, **options)
    if config.get("label_mode") == "overdue":
        label_args = overdue_options(data, config)
    else:
        labels = label_map(data, config, evaluation=evaluation)
        label_args = {"target": labels} if labels else {}
    if features is None:
        features = [name for name in data if name not in source_columns(config)]
    if not features:
        raise ValueError("请至少保留一个非标签字段用于字段概况")
    summary_options = {"features": features, "n_jobs": 1, "show_progress": False, **(summary_params or {})}
    if summary_options.get("model_params"):
        model = summary_options.get("model_type")
        model = "random_forest" if model in ("rf", "randomforest") else model
        settings = canonical_model_params(model, summary_options["model_params"])
        summary_options["model_params"] = {key: model_setting(key, v) for key, v in settings.items()}
    if val_df is not None:
        if not any(col in val_df for col in features):
            raise ValueError("PSI 对照样本缺少可比较的特征字段")
        summary_options["val_df"] = val_df
    table = data.summary(**summary_options, **label_args)
    columns = []
    if isinstance(table.columns, pd.MultiIndex):
        for group in table.columns.get_level_values(0).unique():
            columns.append({"label": str(group), "children": [{"key": f"{group} / {name}", "label": str(name)} for name in table[group].columns]})
        table.columns = [f"{group} / {name}" for group, name in table.columns]
    else:
        columns = [{"key": str(name), "label": str(name)} for name in table.columns]
    result = {"summary": records(table), "summary_columns": columns, "rows": len(data), "duplicates": int(data.duplicated().sum()) if duplicates is None else duplicates}
    return apply_summary_labels(result, data) if include_dictionary else result


def explore_charts(data, feature=None, other=None, bins=20, *, freq="M", feature_kind=None, top_n=30, outcomes=None):
    """更新变量图表时不重复计算字段概况。"""
    result = {"feature": feature, "other": other}
    if feature:
        validate_columns(data, [feature])
        series = data[feature]
        if feature_kind is None and not pd.api.types.is_numeric_dtype(series) and re.search(r"date|time|日期|时间", feature, re.I):
            sample = series.dropna().head(100)
            feature_kind = "date" if len(sample) and pd.to_datetime(sample, errors="coerce").notna().mean() > 0.9 else None
        if feature_kind == "date" or pd.api.types.is_datetime64_any_dtype(series):
            result.update(kind="date", **time_distribution(series, freq, outcomes))
        elif pd.api.types.is_numeric_dtype(series):
            values = series.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
            hist, edges = np.histogram(values, bins=bins)
            result["distribution"] = [{"区间": histogram_interval(a, b), "样本数": int(n)} for a, b, n in zip(edges[:-1], edges[1:], hist)]
            if outcomes is not None:
                bad_hist, _ = np.histogram(values.loc[outcomes.reindex(values.index).eq(1)], bins=edges)
                for row, bad in zip(result["distribution"], bad_hist):
                    row["坏样本"] = int(bad)
            result.update(kind="numeric", valid=len(values), missing=int(series.isna().sum()), invalid=int(series.isin([np.inf, -np.inf]).sum()))
            result["distribution_note"] = f"当前字段有效数值 {len(values)} 行；缺失 {result['missing']} 行、无穷值 {result['invalid']} 行不参与直方图。"
        else:
            categories = series.astype("string").fillna("（缺失）")
            counts = categories.value_counts()
            result["distribution"] = [{"区间": str(k), "样本数": int(v)} for k, v in counts.head(top_n).items()]
            if len(counts) > top_n:
                result["distribution"].append({"区间": "（其余类别合计）", "样本数": int(counts.iloc[top_n:].sum())})
            if outcomes is not None:
                bad_counts = outcomes.groupby(categories).sum().reindex(counts.index)
                for row, bad in zip(result["distribution"], [*bad_counts.head(top_n), bad_counts.iloc[top_n:].sum()]):
                    row["坏样本"] = int(bad)
            result.update(kind="category", missing=int(series.isna().sum()), invalid=0, valid=int(series.notna().sum()))
            result["distribution_note"] = f"按全量样本统计，缺失值单独计数；显示前 {top_n} 类，其余类别合并。"
        if other:
            validate_columns(data, [other])
            if not all(pd.api.types.is_numeric_dtype(data[c]) for c in (feature, other)):
                raise ValueError("散点图需要选择两个数值字段")
            points = data[[feature, other]].replace([np.inf, -np.inf], np.nan).dropna()
            sampled = points.sample(min(3000, len(points)), random_state=42)
            result["scatter"] = json.loads(sampled.to_json(orient="values"))
            result["scatter_total"] = len(points)
    return result


def display_table(table, *, headers=None):
    """保留原有 JSON 行键，另存报告的两级表头，避免从显示文本猜测分组。"""
    # 仅转换页面展示的行，避免为明细表全量复制列和重置索引。
    table = table.iloc[:2000].copy(deep=False)
    if not isinstance(table.index, pd.RangeIndex):
        table = table.reset_index()
    keys = [" / ".join(str(p) for p in col if str(p)) if isinstance(col, tuple) else str(col) for col in table.columns]
    if headers is not None and table.columns.nlevels == 2:
        headers.update({key: [str(group), str(label)] for key, (group, label) in zip(keys, table.columns)})
    table.columns = keys
    return records(table)


def report_tables(result):
    tables = {n: display_table(t) for n, t in result.items() if isinstance(t, pd.DataFrame)}
    tables["章节状态"] = records(result.status_table())
    return tables


def collect_report_images(directory):
    """把 hscredit 已生成的报告图片登记为可在网页预览的产物。"""
    import shutil

    images = []
    for index, path in enumerate(sorted((directory / "figures").rglob("*.png"))):
        filename = f"feature_plot_{index}.png"
        shutil.copyfile(path, directory / filename)
        images.append({"title": path.stem, "file": filename})
    return images


def strategy(data, config, directory, progress):
    """保留传入原始数据的旧接口，和任务画布复用分箱与挖掘步骤。"""
    sample = _strategy_sample(data, config)
    report = _strategy_bin_report(sample, config, directory, progress)
    if config["mining"]:
        _mine_strategy_rules(sample, report, config, directory, progress)
    return _strategy_result(report, directory)


def _strategy_sample(data, config):
    clean, features, target, dropped = labeled_data(data, config)
    return clean, features, target, dropped, with_feature_map({}, data, features)


def _strategy_bin_report(sample, config, directory, progress):
    from hscredit.report import auto_feature_analysis

    clean, features, target, dropped, mapping = sample
    params = binning_params(config)
    progress(15, "正在生成 hscredit 分箱分析报告")
    result = auto_feature_analysis(clean, features=features, target=target, bin_params=params, pictures=["bin"], save=str(directory / "report.xlsx"), output_dir=str(directory / "figures"), n_jobs=1, show_progress=False, mode="strict", return_result=True, **mapping)
    result.ensure_publishable()
    tables = report_tables(result)
    if tables:
        preview_table(*next(iter(tables.items())))
    return {"tables": tables, "artifacts": ["report.xlsx"], "dropped_target": dropped}


def _mine_strategy_rules(sample, report, config, directory, progress):
    from hscredit.report import ruleset_analysis
    from hscredit.report.mining import SingleFeatureRuleMiner
    from hscredit.excel import ExcelWriter, dataframe2excel

    clean, features, target, _, mapping = sample
    tables = report["tables"]
    progress(65, "正在挖掘规则并生成规则集分析")
    miner = SingleFeatureRuleMiner(**{"n_jobs": 1, **binning_params(config)}, target=target, features=features, min_lift=config["min_lift"], min_samples=config["min_samples"], **mapping).fit(clean)
    top = miner.get_top_rules(top_n=config["top_n"]).drop(columns=["规则报告"], errors="ignore")
    tables["规则明细"] = display_table(top)
    preview_table("规则明细", tables["规则明细"])
    rules = miner.get_rules(top_n=config["top_n"])
    if rules:
        rule_table = ruleset_analysis(clean, rules, target=target, n_jobs=1)
        tables["规则集效果"] = display_table(rule_table)
        writer = ExcelWriter()
        dataframe2excel(top, writer, sheet_name="规则明细", index=False)
        dataframe2excel(rule_table, writer, sheet_name="规则集效果", index=True)
        writer.save(str(directory / "rules.xlsx"))
        report["artifacts"].append("rules.xlsx")


def _strategy_result(report, directory):
    images = collect_report_images(directory)
    report["artifacts"].extend(image["file"] for image in images)
    return {**report, "images": images, "note": "分箱报告来自 auto_feature_analysis，规则集效果来自 ruleset_analysis；当前指标为样本内探索结果。"}


def normalize_model_input(data, numeric, categorical):
    """训练与导出模型共用同一输入规范，保留缺失值并处理新类别。"""
    data = data.copy()
    data[numeric] = data[numeric].replace([np.inf, -np.inf], np.nan)
    for col in categorical:
        data[col] = data[col].map(lambda v: str(v) if pd.notna(v) else np.nan)
    return data


class _LegacyFramePreprocessor(TransformerMixin, BaseEstimator):
    """在缺少 pandas 输出接口的 sklearn 中保留字段名、行索引和全空字段。"""

    def __init__(self, numeric, categorical):
        self.numeric = numeric
        self.categorical = categorical

    def fit(self, X, y=None):
        if self.numeric:
            values = X[self.numeric].astype(float)
            self.medians_ = values.median().fillna(0.0)
            self.scaler_ = StandardScaler().fit(values.fillna(self.medians_))
        if self.categorical:
            from hscredit.core.encoders import OneHotEncoder as CreditOneHotEncoder

            values = X[self.categorical].astype(object)
            # 全空列没有众数，保留为编码器的缺失类别。
            self.modes_ = {}
            for name in self.categorical:
                modes = values[name].mode()
                if not modes.empty:
                    self.modes_[name] = modes.iloc[0]
            self.encoder_ = CreditOneHotEncoder(features=self.categorical, max_categories=50, handle_unknown="ignore", use_cat_names=False, n_jobs=1)
            self.encoder_.fit(values.fillna(self.modes_))
        return self

    def transform(self, X):
        parts = []
        if self.numeric:
            values = X[self.numeric].astype(float).fillna(self.medians_)
            scaled = pd.DataFrame(self.scaler_.transform(values), index=X.index, columns=self.numeric)
            parts.append(scaled.add_prefix("numeric__"))
        if self.categorical:
            values = X[self.categorical].astype(object).fillna(self.modes_)
            parts.append(self.encoder_.transform(values).add_prefix("category__"))
        return pd.concat(parts, axis=1)


def _boosting_names(names):
    """仅对底层提升模型使用的编码列名做可逆转义，原始字段、类别及列顺序不变。"""

    def escape(match):
        return "".join(f"%{byte:02X}" for byte in match[0].encode("utf-8"))

    return np.asarray([re.sub(r'[%\s\x00-\x1f\[\]{}":,<>\\]', escape, name) for name in names], dtype=object)


class _BoostingPreprocessor(ColumnTransformer):
    def get_feature_names_out(self, input_features=None):
        return _boosting_names(super().get_feature_names_out(input_features))


class _LegacyBoostingPreprocessor(_LegacyFramePreprocessor):
    def transform(self, X):
        frame = super().transform(X)
        frame.columns = _boosting_names(frame.columns)
        return frame


def _model_preprocessor(numeric, categorical, *, escape_names=False):
    if not hasattr(ColumnTransformer, "set_output"):
        return (_LegacyBoostingPreprocessor if escape_names else _LegacyFramePreprocessor)(numeric, categorical)
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("category", Pipeline([("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)), ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=50))]), categorical))
    cls = _BoostingPreprocessor if escape_names else ColumnTransformer
    return cls(transformers).set_output(transform="pandas")


def model_pipeline(key, params, numeric, categorical, seed):
    estimator, native_input = make_model(key, params, seed)
    return estimator_pipeline(estimator, native_input, numeric, categorical)


def estimator_pipeline(estimator, native_input, numeric, categorical):
    if native_input:
        return Pipeline([("model", estimator)])
    normalize = FunctionTransformer(normalize_model_input, kw_args={"numeric": numeric, "categorical": categorical})
    prepare = _model_preprocessor(numeric, categorical, escape_names=type(estimator).__name__ in {"LightGBM", "XGBoost"})
    return Pipeline([("normalize", normalize), ("prepare", prepare), ("model", estimator)])


def model_fit_options(params, data, train_index, *, pipeline=True):
    """按原行号对齐拟合参数，保留旧版 Pipeline 接口的 model__ 前缀。"""
    from hscredit.core.models._contracts import SAMPLE_PARAMETER_NAMES

    options = {}
    for key, value in params.items():
        if key in SAMPLE_PARAMETER_NAMES and value is not None:
            values = data[value] if isinstance(value, str) else pd.Series(value, index=data.index)
            value = values.loc[train_index].to_numpy()
        options["model__" + key if pipeline else key] = value
    return options


def training_partition(clean, target, config):
    """预筛与最终训练在相同的有效标签行上划分，共用随机种子与分组规则。"""
    from hscredit.core.model_selection import partition_frame

    group = config.get("sample_key")
    ratio = config["test_size"]
    (_, dev), (_, test) = partition_frame(clean[[group or target]], ["训练", "测试"], ratios=[1 - ratio, ratio], method="group" if group else "random", group_col=group, stratify=None if group else target, random_state=config["random_state"])
    return dev.index, test.index


def _report_callback(progress, label_index=0, label_count=1, prefix=""):
    """按实际阶段和字段计数推进单个标签的报告进度，留出工作簿写入与登记时间。"""
    fraction = 0

    def notify(stage, number=0, count=0):
        nonlocal fraction
        if progress is None:
            return
        # 分箱通知在每批开始前，绘图通知在每批完成后。跳过或复用阶段时进度不能回退。
        if stage == "特征分箱" and count:
            step = 0.10 + 0.30 * (number - 1) / count
        elif stage == "绘图" and count:
            step = 0.40 + 0.35 * number / count
        else:
            step = {"写入工作簿": 0.80, "登记工作簿": 0.95}.get(stage, 0)
        fraction = max(fraction, step)
        detail = f" {number}/{count}" if count else ""
        progress(label_index + fraction, label_count, f"{prefix}{stage}{detail}")

    return notify


def train(data, config, directory, progress, extra_frames=None, *, source_name=None):
    """直接调用与任务画布共用划分、拟合、评估和发布步骤。"""
    from .task_model import ModelInput, needs_comparison

    source = ModelInput(data, config, directory, progress, extra_frames, source_name)
    samples = _prepare_model_samples(source)
    reports = _evaluate_candidates(_fit_candidates(samples))
    if needs_comparison(config):
        _compare_candidates(reports)
    return _model_result(reports)


def _prepare_model_samples(source):
    from hscredit.utils import init_setting
    from .task_model import ModelSamples

    init_setting()
    data, config, extra_frames = source.data, source.config, source.extra_frames
    labels = label_map(data, config, evaluation=True)
    clean, features, target, dropped = labeled_data(data, config, labels)
    X, y = clean[features], clean[target]
    external = next(iter(extra_frames.items()), None) if config.get("test_dataset") else None
    if external:
        evaluation, _, test_target, _ = labeled_data(external[1], config)
        X_train, y_train, X_test, y_test = X, y, evaluation[features], evaluation[test_target]
    elif config.get("use_holdout", True):
        dev, test = training_partition(clean, target, config)
        X_train, X_test, y_train, y_test = X.loc[dev], X.loc[test], y.loc[dev], y.loc[test]
    else:
        X_train, y_train, X_test, y_test = X, y, X, y
    folds = config.get("cv")
    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("训练和主测试样本均须包含两类标签")
    if folds is not None and y_train.value_counts().min() < folds:
        raise ValueError("每类训练样本数必须不少于交叉验证折数")
    population = "独立测试集" if external else "留出集" if config.get("use_holdout", True) else "训练集"
    test_size = f" · {population} {len(X_test):,} 行" if population != "训练集" else ""
    source.progress(3, f"正在拟合训练基准分箱 · 训练集 {len(X_train):,} 行{test_size} · {len(features)} 个字段")
    reference_rules = reference_bins(X_train, y_train, binning_params(config))
    report_frames = {"训练集": data.loc[X_train.index]}
    if config.get("use_holdout", True) and not external:
        report_frames["留出测试集"] = data.loc[X_test.index]
    # 先在原样本上绑定标签，再按实际训练和留出行取值，兼容按行传入的标签数组。
    report_labels = {name: {key: y.loc[frame.index] for key, y in labels.items()} for name, frame in report_frames.items()}
    report_labels.update({name: label_map(frame, config, evaluation=True) for name, frame in (extra_frames or {}).items()})
    report_frames.update(extra_frames or {})
    if config.get("workflow"):
        background = X_train.sample(min(50, len(X_train)), random_state=config["random_state"])
        background.attrs.pop("_hs_dictionary", None)
        background.to_parquet(source.directory / "explanation_background.parquet")
    report_train, report_test = X_train, X_test
    dimensions = [config[k] for k in ("amount", "date", "group") if config.get(k)]
    if (dimensions or report_identifiers(config)) and not config.get("workflow"):
        report_fields = list(dict.fromkeys([*features, *dimensions]))
        report_train = clean.loc[X_train.index, list(dict.fromkeys([*report_fields, *report_identifiers(config)]))]
        test_source = evaluation if external else clean
        report_test = test_source.loc[X_test.index, report_fields]
    return ModelSamples(source, X_train, y_train, X_test, y_test, population, dropped, reference_rules, report_train, report_test, report_frames, report_labels)


def _fit_candidates(samples):
    from . import flow_training
    from .task_model import FittedCandidates

    source = samples.source
    data, config, directory, progress = source.data, source.config, source.directory, source.progress
    X_train, y_train, X_test, y_test = samples.X_train, samples.y_train, samples.X_test, samples.y_test
    test_rows = X_test.index.to_numpy()
    catalog = model_catalog()
    model_count = len(config["models"])
    cv = config.get("cv")
    validate_candidates = cv is not None or config["search"] or model_count > 1
    validation_label = ("交叉验证" if cv is not None else "训练内单次验证") if validate_candidates else ""
    trials, fitted, scores = [], {}, {}
    holdout_probabilities = {}
    summaries = {}
    for index, key in enumerate(config["models"]):
        name = catalog[key]["name"]
        progress(5 + int(index / model_count * 30), f"训练模型 {index+1}/{model_count} · {name}")
        selector = None
        if config.get("selector", "none") != "none":
            from hscredit.core.selectors import NullSelector, IVSelector

            selector_opts = library_options(config, "selector")
            if config["selector"] == "null":
                selector = NullSelector(threshold=config["selector_threshold"], **selector_opts)
            else:
                iv_options = {"n_jobs": 1, "bin_params": {"min_n_bins": 1, "min_bin_size": 1}, **selector_opts}
                selector = IVSelector(threshold=config["selector_threshold"], **iv_options)
        recipe = dict(model=key, settings=config["model_params"].get(key, {}), seed=config["random_state"], regression=False, pending=(), fitted=(), unlabeled=None, pretraining={}, selector=selector)
        fit_options = model_fit_options(config.get("model_fit_params", {}).get(key, {}), data, X_train.index, pipeline=False)
        tuning = None
        if validate_candidates:
            options = dict(library_options(config, "tuner"))
            if config.get("sample_key"):
                options["groups"] = data.loc[X_train.index, config["sample_key"]].to_numpy()
            tuning = dict(search_space=(config["search_spaces"].get(key) or catalog[key]["search"]) if config["search"] else {}, metric="auto", cv=cv, n_trials=config["n_iter"] if config["search"] else 1, sampler=options.pop("sampler", "random"), sampler_kwargs=library_options(config, "sampler"), tuner_options=options)
        estimator, summary = flow_training.train(X_train, y_train, recipe=recipe, fit_params=fit_options, tuning=tuning)
        summaries[key] = summary or {}
        if summary:
            scores[key] = float(summary["最佳得分"])
            for trial in summary["试验"]:
                trials.append({"模型": name, "试验编号": trial["编号"], "参数": json.dumps(trial["参数"], ensure_ascii=False), validation_label + "AUC": trial["得分"]})
            preview_table(validation_label + "与搜索", trials)
        probabilities = positive_probability(estimator.predict_proba(X_test), estimator.classes_, positive_class=1)
        predictions = (probabilities >= config["threshold"]).astype(int)
        holdout_probabilities[key] = probabilities
        fitted[key] = estimator
        pd.DataFrame({"原始行号": test_rows, "真实标签": y_test.to_numpy(), "坏样本概率": probabilities, "预测标签": predictions}).to_csv(directory / f"predictions_{key}.csv", index=False, encoding="utf-8-sig")
        if config.get("workflow") and not config.get("scorecard"):
            # 提前验证序列化。只有任务成功后才登记并发布全部制品。
            export_model(estimator, directory / f"model_{key}.joblib", X_train, threshold=config["threshold"])
        progress(5 + int((index + 1) / model_count * 30), f"训练完成 {index+1}/{model_count} · {name} · 已生成 {len(predictions):,} 行预测")

    # 先完成所有候选模型的训练与预测，再逐个导出报告。共享数据只在本次任务内生效。
    best_key = max(scores, key=scores.get) if scores else config["models"][0]
    return FittedCandidates(samples, fitted, holdout_probabilities, summaries, scores, trials, validation_label, best_key)


def _evaluate_candidates(candidates):
    from hscredit.report import auto_model_report
    from hscredit.core.viz import roc_plot, ks_plot, lift_plot, confusion_matrix_plot
    from matplotlib import pyplot as plt
    from .task_model import ModelReports, needs_comparison

    samples = candidates.samples
    source = samples.source
    data, config, directory, progress = source.data, source.config, source.directory, source.progress
    features = config["features"]
    X_train, y_train, X_test, y_test = samples.X_train, samples.y_train, samples.X_test, samples.y_test
    report_train, report_test = samples.report_train, samples.report_test
    report_frames, report_labels = samples.report_frames, samples.report_labels
    reference_rules, population = samples.reference_rules, samples.population
    catalog = model_catalog()
    model_count = len(config["models"])
    fitted = candidates.fitted
    curves, tables, visuals, table_headers, artifacts = {}, {}, {}, {}, []
    dictionary = report_dictionary(data, *(source.extra_frames or {}).values())
    names = feature_map(dictionary, features, library_options(config, "model_excel").get("feature_map"))
    comparison_result = None
    if needs_comparison(config) or len(report_labels["训练集"]) > 1:
        from .model_comparison import add_candidate, comparison_context

        trend_partitions = {}
        comparison_result = comparison_context(report_frames, report_labels, config, source.source_name, samples.dropped, partitions=trend_partitions)
    comparison_cache = {} if model_count > 1 else None
    primary_stats = {}
    for index, key in enumerate(config["models"]):
        name = catalog[key]["name"]
        estimator = fitted[key]
        probabilities = candidates.probabilities[key]
        predictions = (probabilities >= config["threshold"]).astype(int)

        def report_progress(label_position, label_count, message):
            percent = 35 + int(60 * (index + label_position / label_count) / model_count)
            progress(percent, f"模型报告 {index+1}/{model_count} · {name} · {message}")

        report_progress(0, 1, "计算指标与特征重要性")
        report = auto_model_report(estimator, X_train=report_train, y_train=y_train, X_test=report_test, y_test=y_test, features=features, rules=reference_rules, verbose=False, **model_report_options(config))
        if comparison_cache is not None and config.get("workflow") and report.cache_policy == "full":
            report._comparison_features = primary_stats
        tables[f"{name} / 评估指标"] = display_table(report.get_metrics())
        preview_table(f"{name} / 评估指标", tables[f"{name} / 评估指标"])
        tables[f"{name} / {population}分箱"] = display_table(report.get_bin_table(dataset="test", max_n_bins=config["max_n_bins"], **library_options(config, "model_bins")))
        importance = report.get_feature_importance(top_n=30)
        if importance.empty and "prepare" in estimator.named_steps:
            transformed_train = estimator[:-1].transform(X_train)
            transformed_test = estimator[:-1].transform(X_test)
            encoded_report = auto_model_report(estimator.steps[-1][1], X_train=transformed_train, y_train=y_train, X_test=transformed_test, y_test=y_test, verbose=False, **model_report_options(config))
            importance = encoded_report.get_feature_importance(top_n=30)
        if names and not importance.empty:
            importance = importance.copy(deep=False)
            importance.insert(0, "中文名称", importance.index.map(names).fillna(""))
        tables[f"{name} / 特征重要性"] = display_table(importance)
        if comparison_result is not None:
            report._evaluation_comparison = add_candidate(comparison_result, key, catalog[key], config, report_frames, report_labels, report, probabilities, importance, candidates.summaries[key], candidates.best_key, partitions=trend_partitions)
        for section, table in report.get_training_process().items():
            if isinstance(table, pd.DataFrame) and not table.empty:
                tables[f"{name} / {section}"] = display_table(table)
        if not config.get("workflow"):
            report._feature_progress = _report_callback(report_progress)
            options = model_dictionary_options(model_excel_options(config), data, features)
            status = report.to_excel(str(directory / f"report_{key}.xlsx"), mode="strict", return_result=True, **options)
            status.ensure_publishable()
            report._feature_progress("登记工作簿")
            tables[f"{name} / 报告状态"] = records(status.status_table())
        visuals[key] = {"name": name, "images": [], "importance": tables[f"{name} / 特征重要性"], "bins": tables[f"{name} / {population}分箱"]}
        plots = [
            ("ROC", "roc", roc_plot, (y_test, probabilities), {"title": f"{name} · {population} ROC", "label": name, "score_direction": "higher_risk"}),
            ("KS", "ks", ks_plot, (probabilities, y_test), {"title": f"{name} · {population} KS", "score_direction": "higher_risk", "curve": "ks"}),
            ("LIFT", "lift", lift_plot, (y_test, probabilities), {"title": f"{name} · {population} LIFT", **model_report_options(config)["binning_constraints"]}),
            ("混淆矩阵", "confusion", confusion_matrix_plot, (y_test, predictions), {"title": f"{name} · 混淆矩阵"}),
        ]
        for label, scope, draw, args, defaults in plots:
            options = {"figsize": (8, 5), **defaults, **library_options(config, scope)}
            fig = draw(*args, **options)
            if not hasattr(fig, "savefig"):
                fig = fig.figure if hasattr(fig, "figure") else plt.gcf()
            if label == "ROC":
                line = fig.axes[0].lines[-1]
                curves[key] = {"fpr": np.asarray(line.get_xdata()).tolist(), "tpr": np.asarray(line.get_ydata()).tolist()}
            filename = f"plot_{key}_{len(visuals[key]['images'])}.png"
            fig.savefig(directory / filename, dpi=options.get("dpi", 110), bbox_inches="tight")
            plt.close(fig)
            visuals[key]["images"].append({"title": label, "file": filename})
            artifacts.append(filename)
        artifacts.append(f"predictions_{key}.csv")
        if not config.get("workflow"):
            artifacts.append(f"report_{key}.xlsx")
        if config.get("workflow"):
            from .experiments import evaluate_model

            if config.get("scorecard"):
                from hscredit.core.models import ProbabilityScoreCard

                fitted[key] = ProbabilityScoreCard(model=estimator, prefit=True, base_score=config["base_score"], pdo=config["pdo"], **library_options(config, "score_transform")).fit(X_train, y_train)
                tables[f"{name} / 评分转换"] = display_table(pd.DataFrame({"坏样本概率": probabilities, "评分": fitted[key].predict_score(X_test)}))
                export_model(fitted[key], directory / f"model_{key}.joblib", X_train, threshold=config["threshold"])
            extra = evaluate_model(fitted[key], key, X_train, y_train, report_frames, report_labels, config, directory, reference_rules, comparison=comparison_cache, primary_report=report, progress=report_progress)
            tables.update(extra["tables"])
            table_headers.update(extra.get("table_headers", {}))
            artifacts.extend(extra["artifacts"])
            visuals[key]["images"].extend(extra["images"])
            artifacts.append(f"model_{key}.joblib")
    return ModelReports(candidates, tables, table_headers, curves, visuals, artifacts, comparison_result)


def _compare_candidates(reports):
    from hscredit.report import compare_models
    from hscredit.report.model_comparison import write_model_comparison

    candidates = reports.candidates
    samples = candidates.samples
    source = samples.source
    catalog = model_catalog()
    source.progress(96, "正在生成模型对比报告")
    options = dict(library_options(source.config, "comparison"))
    sheet = options.pop("sheet", None)
    test_args = (samples.X_test, samples.y_test) if samples.population != "训练集" else ()
    comparison = compare_models({catalog[k]["name"]: m for k, m in candidates.fitted.items()}, samples.X_train, samples.y_train, *test_args, n_jobs=1, **options)
    reports.tables = {"模型对比": display_table(comparison, headers=reports.table_headers.setdefault("模型对比", {})), **reports.tables}
    write_model_comparison(source.directory / "comparison.xlsx", reports.comparison, sheet=sheet)
    reports.artifacts.append("comparison.xlsx")
    return reports


def _model_result(reports):
    candidates = reports.candidates
    samples = candidates.samples
    config, directory = samples.source.config, samples.source.directory
    features, X_train = config["features"], samples.X_train
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in features if c not in numeric]
    primary_name = next(iter(samples.report_labels["训练集"]))
    best_key = candidates.best_key
    comparison_result, tables, artifacts = reports.comparison, reports.tables, reports.artifacts
    validation_label = candidates.validation_label
    if comparison_result is not None:
        # 任务详情只需要展示用的有限曲线点和汇总表，不必加载所有工作簿的逐行预览。
        write_json(directory / "comparison.json", comparison_result, compact=True)
    if validation_label:
        tables[validation_label + "与搜索"] = candidates.trials
    export_model(candidates.fitted[best_key], directory / "model.joblib", X_train, threshold=config["threshold"])
    derived = config.get("label_mode") == "overdue" or isinstance(config.get("target"), dict)
    positive = 1 if derived else config.get("positive_labels", {}).get(primary_name, config.get("positive_label", 1))
    write_json(directory / "model_metadata.json", {"features": features, "numeric": numeric, "categorical": categorical, "target": primary_name, "positive_label": positive, "best_model": best_key, "config": config})
    artifacts += ["model.joblib", "model_metadata.json"]
    note = f"按{validation_label} AUC 选优，在全部训练样本上拟合最终模型。" if validation_label else "已在全部训练样本上直接拟合所选模型。"
    note += " 评估与分箱来自 ModelReport，图表由 hscredit 绘图函数生成。"
    if comparison_result is not None:
        note += f" 训练标签为「{primary_name}」。各评估标签复用已拟合模型，独立筛选有效样本，分类指标采用任务阈值。"
    if samples.population == "训练集":
        note += " 本次未绑定测试集或划分留出集，测试位置展示训练样本内结果，不能视为独立验证。"
    return {"tables": tables, "table_headers": reports.table_headers, "curves": reports.curves, "visuals": reports.visuals, "cv_scores": candidates.scores if config.get("cv") is not None else {}, "validation_scores": candidates.scores, "best_model": best_key, "artifacts": artifacts, "dropped_target": samples.dropped, "note": note, **({"model_comparison": comparison_result} if comparison_result is not None else {})}


def third_party(data, config, directory, progress):
    """以已加载的数据直接生成三方报告，与画布共用标签、报告与预览步骤。"""
    data, label, dropped = _third_party_labels(data, config)
    result = _third_party_report(data, label, config, directory, progress)
    return _third_party_result(result, dropped, config, directory, progress)


def _third_party_labels(data, config):
    validate_columns(data, config["features"])
    validate_target_features(config)
    dropped = 0
    if config["label_mode"] == "overdue":
        label = overdue_options(data, config)
    else:
        labels = label_map(data, config)
        if len(labels) == 1 and not isinstance(config.get("target"), dict) and not config.get("include_target_features"):
            name, values = next(iter(labels.items()))
            dropped = int(values.isna().sum())
            data = data.loc[values.notna()] if dropped else data.copy(deep=False)
            data[name] = values.dropna().astype(int)
            label = {"target": name}
        else:
            label = {"target": labels}
    for key in ("date", "amount"):
        if config[key]:
            validate_columns(data, [config[key]])
    return data, label, dropped


def _third_party_report(data, label, config, directory, progress):
    preview = []
    preview_limit = min(2000, len(config["features"]))
    last_update = 0
    last_percent = 0

    def report_progress(percent, message, summary):
        nonlocal last_update, last_percent
        now = monotonic()
        publish = percent != last_percent or now - last_update >= 1
        if summary is not None and len(preview) < preview_limit:
            preview.extend(records(summary.head(preview_limit - len(preview))))
            complete = len(preview) == preview_limit
            publish = publish or complete or not (directory / SUMMARY_FILE).exists()
            if publish:
                # 预览仅供当前任务详情读取，不写入任务列表，也不提前发布工作簿。
                try:
                    write_json(directory / SUMMARY_FILE, {"rows": preview, "complete": complete})
                except PermissionError:
                    pass  # Windows 预览正在被读取，下次更新重试。
        if publish:
            progress(percent, message)
            last_update, last_percent = now, percent

    progress(7, "正在准备标签和特征数据")
    return feature_report(data, features=config["features"], config=config, labels=label, writer_params=library_options(config, "excel_writer"), save=str(directory / "report.xlsx"), output_dir=directory / "figures", progress_callback=report_progress)


def _third_party_result(result, dropped, config, directory, progress):
    progress(99, "正在登记报告图表与统计结果")
    tables = {n: records(t.head(2000)) for n, t in result.items() if isinstance(t, pd.DataFrame)}
    tables["章节状态"] = records(result.status_table())
    images = collect_report_images(directory)
    report = {"tables": tables, "artifacts": ["report.xlsx"] + [image["file"] for image in images], "images": images, "complete": result.complete, "dropped_target": dropped, "note": "页面展示 hscredit 生成的分析图表与章节结果；Excel 包含完整分析结果，页面每个章节最多预览 2000 行。"}
    if "分箱降级明细" in result:
        report["completion_message"] = f"任务完成，已保留全部 {len(config['features'])} 个字段。其中 {len(result['分箱降级明细'])} 个字段已自动降级，请查看报告中的「分箱降级明细」。"
    return report
