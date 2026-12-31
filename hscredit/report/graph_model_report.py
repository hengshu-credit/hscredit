"""将图监督目标接入标准模型报告，补充图结构、时序构图、分类和回归分析。"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from ..core.metrics import confusion_matrix, ks
from ..core.models._contracts import validate_sample_weight
from ..core.models.graph._metrics import graph_metric_direction, graph_metric_value
from ..core.models.losses._sample_params import has_bound_sample_params, slice_sample_loss
from ..core.models.graph.data import HeteroGraphData, _numpy_metadata, as_graph_data
from ..exceptions import ValidationError
from ..utils.targets import bind_targets
from ._graph_targets import (
    TEMPORAL_FIELDS,
    USER_RELATION,
    GraphTargets,
    normalize_graph_prediction,
    selected_target,
    target_features,
    target_index,
    target_positions,
    temporal_chart,
    topology_table,
)
from ._model_context import report_model_current
from .model_report import ModelReport, ReportDataset, _normalize_prediction

_METRIC_NAMES = {"accuracy": "准确率", "precision": "精确率", "recall": "召回率", "f1": "F1", "macro_f1": "宏平均F1（出现类别）", "logloss": "LogLoss", "auc": "AUC", "brier": "Brier"}
_TARGET_NAMES = {"node": "节点", "edge": "候选边", "subgraph": "子图", "graph": "整图"}
_HARD_SAMPLE_LIMIT = 5


def _classification_metrics(truth, decisions, probability, n_classes, weights=None):
    """用完整类别分布计算任务指标，单类样本的区分度留空。"""
    values = {}
    if decisions is not None:
        average = "binary" if n_classes == 2 else "macro"
        params = dict(average=average, labels=np.arange(n_classes), sample_weight=weights, zero_division=0)
        values.update(accuracy=accuracy_score(truth, decisions, sample_weight=weights), precision=precision_score(truth, decisions, **params), recall=recall_score(truth, decisions, **params), f1=f1_score(truth, decisions, **params))
        values["macro_f1"] = f1_score(truth, decisions, average="macro", sample_weight=weights, zero_division=0)
    if probability is not None:
        p = probability.astype(float)
        p = p / p.sum(axis=1, keepdims=True)
        values["logloss"] = graph_metric_value("log_loss", truth, p, weights)
        values["brier"] = graph_metric_value("brier", truth, p, weights)
        if n_classes == 2:
            values["ks"] = ks(truth, probability[:, 1], sample_weight=weights)
        observed = np.unique(truth if weights is None else truth[weights > 0])
        values["auc"] = np.nan
        if len(observed) == n_classes:
            values["auc"] = roc_auc_score(truth, probability[:, 1] if n_classes == 2 else p, multi_class="ovr", sample_weight=weights)
    return values


class GraphModelReport(ModelReport):
    """在原始消息图上推理，按节点、候选边、子图或整图汇总评估并筛选难样本。

    **参数**

    :param model: 已训练的图分类器。传入图回归模型时自动使用 GraphRegressionReport。
    :param X_train: 训练图，也可传入命名图列表。
    :param y_train: 训练目标，可覆盖图内标签。
    :param X_test: 测试图。
    :param y_test: 测试目标。
    :param X_oot: 时间外验证图。
    :param y_oot: 时间外目标。
    :param features: 用于报告的目标级字段。
    :param target: 二分类业务标签，可为目标列名、Series、ndarray、逐目标 list、callable 或命名字典，与 overdue 互斥。
    :param datasets: 包含命名图或 (图, 标签) 的数据集集合。
    :param overdue: 用于派生逾期标签的字段。
    :param dpds: 逾期天数阈值。
    :param del_grey: 是否排除灰样本。
    :param overdue_operator: 逾期天数与阈值的比较方式，默认沿用标准报告口径。
    :param handle_missing_target: 缺失标签处理策略。多分类支持 drop 或 raise。
    :param prediction_method: 模型报告使用的预测方法。
    :param prediction_kwargs: 预测方法的额外参数。
    :param explain_config: 解释配置，完整图推理不支持独立目标行的表格 SHAP。
    :param n_jobs: 报告计算的并行预算，默认 -1。
    :param parallel_backend: 报告计算使用的 joblib 后端。
    :param parallel_config: 报告计算的并行配置。
    :param target_masks: 数据集名称到布尔掩码的字典，与原图的目标顺序一致。
    :param target_frames: 可选的逐目标 DataFrame 字典，每行与原图一个目标对应。可提供日期、
        金额、分组、业务标签、样本标识或权重列，供标准报告参数引用。
    :param report_class: 标准风控章节所分析的正类编号。二分类默认 1，多分类默认 0。
        标签为“是否属于该类”，分数为该类别的预测概率。图任务章节同时展示全类别效果。
    :param feature_view: auto 对节点使用原始特征，对边使用端点特征及对齐的边属性，
        对子图、整图使用分类头的输入表示。embedding 可为所有任务显式选择分类头输入。
    :param entries: 兼容的 (数据集名称, 图或 (图, 标签)) 序列。推荐传 datasets。
    :param kwargs: 与 ModelReport 相同。如 datasets、features、metrics、rules 和 sample_weight。

    **属性**

    :ivar report_class_: 标准分箱、风险排名和稳定性分析共用的正类。
    :ivar feature_names: 当前报告实际分析的变量。图目标位置和辅助业务字段默认只用于定位和统计。

    **输出结果**

    get_metrics、summary、get_bin_table、get_training_process、to_excel 和 to_dict 使用标准报告契约。
    get_graph_metrics 返回图任务总体效果，get_class_metrics 返回各类别对其余类别的效果。
    get_prediction_summary 汇总实际与预测类别，get_hard_samples 返回各分区置信度最高的漏判和误报样本。

    **参考引用**

    :class:`hscredit.report.ModelReport`、:func:`hscredit.report.auto_model_report`。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData, GraphSAGE, auto_model_report
    >>> g = GraphData(np.eye(6), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1, 0, 1])
    >>> m = GraphSAGE(max_epochs=1, hidden_dim=4, random_state=7).fit(g)
    >>> r = auto_model_report(m, datasets={"训练": g}, verbose=False)
    >>> int(r.get_metrics().set_index("统计项").loc["样本数", "训练"])
    6
    >>> r.get_bin_table("训练", max_n_bins=3).empty
    False
    """

    _supports_tabular_shap = False

    def __init__(
        self,
        model,
        X_train=None,
        y_train=None,
        X_test=None,
        y_test=None,
        X_oot=None,
        y_oot=None,
        features=None,
        target=None,
        datasets=None,
        overdue=None,
        dpds=None,
        del_grey=False,
        prediction_method=None,
        prediction_kwargs=None,
        explain_config=None,
        n_jobs=-1,
        parallel_backend=None,
        parallel_config=None,
        *,
        target_masks=None,
        target_frames=None,
        report_class=None,
        feature_view="auto",
        entries=None,
        overdue_operator=None,
        handle_missing_target="drop",
        **kwargs,
    ):
        if entries is None and isinstance(X_train, (list, tuple)) and all(isinstance(row, (list, tuple)) and len(row) == 2 and isinstance(row[0], str) for row in X_train):
            entries, X_train = X_train, None
        if entries is not None:
            if any(item is not None for item in (datasets, X_train, y_train, X_test, y_test, X_oot, y_oot)):
                raise ValidationError("请通过 datasets 或 entries 传入图数据")
            datasets = dict(entries)
        self.graph_task = model.task
        self.graph_type = getattr(model, "graph_type_", getattr(model, "graph_type", "auto"))
        self._configure_graph_task(model, report_class)
        if feature_view not in ("auto", "embedding"):
            raise ValidationError("feature_view 可选 auto 或 embedding")
        self.feature_view = feature_view
        self._use_embeddings = feature_view == "embedding" or self.graph_task in ("graph", "subgraph")
        self._graph_targets = {}
        self._graph_fields = []
        self._initial_masks = target_masks
        self._initial_frames = target_frames
        super().__init__(
            model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            X_oot=X_oot,
            y_oot=y_oot,
            features=features,
            target=target,
            datasets=datasets,
            overdue=overdue,
            dpds=dpds,
            del_grey=del_grey,
            prediction_method=prediction_method,
            prediction_kwargs=prediction_kwargs,
            explain_config=explain_config,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            parallel_config=parallel_config,
            overdue_operator=overdue_operator,
            handle_missing_target=handle_missing_target,
            **kwargs,
        )
        self._initial_masks = self._initial_frames = None

    def _configure_graph_task(self, model, report_class):
        self.num_classes = int(model.num_classes)
        self.report_class_ = (1 if self.num_classes == 2 else 0) if report_class is None else report_class
        if isinstance(self.report_class_, (bool, np.bool_)) or not isinstance(self.report_class_, (int, np.integer)) or not 0 <= self.report_class_ < self.num_classes:
            raise ValidationError("report_class 必须是图分类模型的有效类别编号")
        if self.num_classes > 2 or self.report_class_ != 1:
            self._performance_title = f"模型性能验证指标（风控指标的正类为类别 {self.report_class_}）"

    def _init_model_context(self, score_direction, metrics, sample_weight):
        if self.explain_config["enabled"]:
            raise ValidationError("图模型的消息传递需要完整拓扑，表格 SHAP 不能对目标行独立预测")
        if self.task_type_ == "regression":
            return super()._init_model_context(score_direction, metrics, sample_weight)
        requested = [] if metrics is None else list(metrics) if isinstance(metrics, (list, tuple)) else [metrics]
        aliases = {"acc": "accuracy", "log_loss": "logloss"}
        requested = [aliases.get(m.lower(), m.lower()) if isinstance(m, str) else m for m in requested]
        self._overall_metrics = []
        standard, decision_metrics = [], []
        for metric in requested:
            if metric == "macro_f1" or (self.num_classes > 2 and isinstance(metric, str) and metric in _METRIC_NAMES):
                self._overall_metrics.append(metric)
            elif self.prediction_method == "predict" and metric in ("accuracy", "precision", "recall", "f1"):
                decision_metrics.append(metric)
            else:
                standard.append(metric)
        if self.num_classes > 2 and metrics is None:
            self._overall_metrics = ["accuracy", "f1"]
            if self.prediction_method in ("predict_proba", "predict_prob"):
                self._overall_metrics.append("logloss")
        if self.prediction_method not in ("predict_proba", "predict_prob") and set(self._overall_metrics).intersection({"auc", "brier", "logloss"}):
            raise ValidationError("图模型概率指标需要 predict_proba")
        if "macro_f1" in self._overall_metrics and self.prediction_method not in ("predict", "predict_proba", "predict_prob"):
            raise ValidationError("宏平均F1 需要类别预测或类别概率")
        if score_direction is None and self.prediction_method == "predict_score" and self.report_class_ == 0:
            score_direction = "higher_risk"
        super()._init_model_context(score_direction, standard, sample_weight)
        self.label_metrics_.extend(decision_metrics)

    def _resolve_target_name(self, target):
        if self.task_type_ != "regression" and (self.num_classes > 2 or self.report_class_ != 1):
            return f"类别{self.report_class_}（对其余类别）"
        return super()._resolve_target_name(target)

    def _report_feature_names(self):
        return [name for name in (self._feature_names or self._graph_fields) if name in self._graph_fields]

    def _embedded_labels(self, data, explicit_y, positions, count, key):
        reader = getattr(self.model, "_raw_target_labels", None) or self.model._labels
        raw = _numpy_metadata(reader(data, explicit_y))
        if raw.shape != (count,):
            raise ValidationError(f"{key} 的图监督标签须与目标等长")
        if self.task_type_ == "regression":
            from ._regression_model import target_values

            # -1 和小数均为有效连续标签，只对掩码选中的目标执行缺失值策略。
            selected = pd.DataFrame(index=range(len(positions)))
            truth = target_values(selected, raw[positions], self._target_name, self.handle_missing_target).to_numpy()
            return truth, truth
        selected = pd.Series(raw[positions]).replace(-1, np.nan)
        if self.num_classes == 2:
            policy = self.handle_missing_target
            if self.report_class_ == 0:
                policy = {"positive": "negative", "negative": "positive"}.get(policy, policy)
            bound, targets = bind_targets(pd.DataFrame(index=selected.index), target=selected.to_numpy(), del_grey=self.del_grey, handle_missing_target=policy, dataset_name=key)
            truth = bound[targets.columns[0]].to_numpy(dtype=float)
        else:
            if self.handle_missing_target not in ("drop", "raise"):
                raise ValidationError("多分类图缺失标签无法唯一归入其余类别，请使用 drop 或 raise")
            if self.handle_missing_target == "raise" and selected.isna().any():
                raise ValidationError(f"{key} 的图目标含缺失标签")
            if not selected.dropna().isin(range(self.num_classes)).all():
                raise ValidationError(f"{key} 存在不在模型类别范围内的图标签")
            truth = selected.to_numpy(dtype=float, na_value=np.nan)
        if np.isfinite(truth).all():
            truth = truth.astype(int, copy=False)
            return truth, (truth == self.report_class_).astype(int)
        binary = np.where(np.isfinite(truth), truth == self.report_class_, np.nan)
        return truth, binary

    def _prepare_graph_dataset(self, key, label, graph, explicit_y, mask, auxiliary, raw_weight, cache):
        if id(graph) not in cache:
            data = as_graph_data(graph)
            index = target_index(self.model, data)
            if callable(self.prediction_method):
                predicted = self._call_custom_method(graph, graph=graph, data=graph, g=graph)
            else:
                method = "predict_proba" if self.prediction_method == "predict_prob" else self.prediction_method
                predicted = getattr(self.model, method)(graph, **self.prediction_kwargs)
            if self.task_type_ == "regression":
                probability = decisions = None
                raw_score = _normalize_prediction(self.model, _numpy_metadata(predicted), index[-1], probability=False)
            else:
                probability, decisions, raw_score = normalize_graph_prediction(self.model, predicted, index[-1], self.prediction_method)
            embeddings = self.model.get_target_embeddings(graph) if self._use_embeddings else None
            cache[id(graph)] = data, index, probability, decisions, raw_score, embeddings
        data, index, probability, decisions, raw_score, embeddings = cache[id(graph)]
        count = index[-1]
        pos = target_positions(mask, count)
        variables, identifiers = target_features(self.model, data, pos, index, embeddings)
        frame = pd.concat([variables, identifiers], axis=1)
        if auxiliary is not None:
            if not isinstance(auxiliary, pd.DataFrame) or len(auxiliary) != count or not auxiliary.columns.is_unique:
                raise ValidationError(f"{label} 的 target_frames 须与原图目标等长且字段唯一")
            extra = auxiliary.iloc[pos].reset_index(drop=True)
            common = frame.columns.intersection(extra.columns)
            for name in common:
                equal = frame[name].eq(extra[name]).fillna(False) | (frame[name].isna() & extra[name].isna())
                if not equal.all():
                    raise ValidationError(f"{label} 的业务列 {name!r} 与原图变量或目标编号的值不同，请区分字段名")
            frame = pd.concat([frame, extra.drop(columns=common)], axis=1)
        # 模型保存的目标名称可为内嵌图标签命名；另给的业务列仍按标准报告解析。
        temporal = getattr(data, "temporal_summary", None) or {}
        graph_names = (getattr(self.model, "target_", None), getattr(self.model, "target", None), temporal.get("目标列"))
        embedded_name = isinstance(self._target_cfg, str) and self._target_cfg not in frame and self._target_cfg in graph_names
        alt_target = explicit_y is None and (self.overdue is not None or (self._target_cfg is not None and not embedded_name))
        y_dict = None
        if alt_target:
            if self.task_type_ != "regression" and (self.num_classes != 2 or self.report_class_ != 1):
                raise ValidationError("替代业务标签或逾期口径适用于正类为 1 的二分类图")
            original_index = auxiliary.index if auxiliary is not None else pd.RangeIndex(count)
            cfg = selected_target(self._target_cfg, original_index, pos)
            business_y, y_dict = self._build_y(frame.set_axis(original_index[pos]), cfg, dataset_name=key)
            truth = business_y.to_numpy()
            report_y = truth
            source = "overdue" if self.overdue is not None else "target"
        else:
            truth, report_y = self._embedded_labels(data, explicit_y, pos, count, key)
            source = "explicit_y"
        p = None if probability is None else probability[pos]
        d = None if decisions is None else decisions[pos]
        if p is not None:
            score = p[:, self.report_class_]
        elif raw_score is not None:
            score = raw_score[pos]
        else:
            score = (d == self.report_class_).astype(float)
        weight = None if raw_weight is None else validate_sample_weight(raw_weight, count)[pos]
        if weight is not None:
            validate_sample_weight(weight, len(pos))
        dataset = ReportDataset(key, label, frame, pd.Series(report_y, name=self._target_name), score.copy(), y_dict)
        return dataset, GraphTargets(data, pos, truth, p, d), list(variables), source, weight

    def _init_from_normalized(self, normalized):
        masks, frames = self._initial_masks, self._initial_frames
        for name, mapping in (("target_masks", masks), ("target_frames", frames)):
            if mapping is not None and (not isinstance(mapping, dict) or set(mapping) != set(normalized)):
                raise ValidationError(f"{name} 须按报告数据集名称提供，键与 datasets 一致")
        if not normalized:
            raise ValidationError("图模型报告至少需要一个数据集")
        raw_weights = self.sample_weight
        if raw_weights is not None and not isinstance(raw_weights, str):
            if isinstance(raw_weights, dict):
                if set(raw_weights) != set(normalized):
                    raise ValidationError("sample_weight 的键须与图数据集名称一致")
            elif len(normalized) == 1:
                raw_weights = {next(iter(normalized)): raw_weights}
            else:
                raise ValidationError("多份图数据集的权重请按数据集名称提供")
        selected_weights, cache = {}, {}
        if self._target_cfg is None and self._target_name == "target":
            names = {(getattr(graph, "temporal_summary", None) or {}).get("目标列") for graph, _ in normalized.values()}
            if len(names) == 1 and None not in names:
                self._target_name = names.pop()
        for key, (graph, y) in normalized.items():
            prepared = self._prepare_graph_dataset(key, key, graph, y, None if masks is None else masks[key], None if frames is None else frames[key], raw_weights.get(key) if isinstance(raw_weights, dict) else None, cache)
            dataset, targets, fields, source, weight = prepared
            if not self._datasets:
                self._graph_fields = fields
            self._check_fields(dataset, fields)
            self._datasets[key] = dataset
            self._datasets_info[key] = key
            self._graph_targets[key] = targets
            self._dataset_target_sources[key] = source
            if dataset.y_dict and not self._label_names:
                self._label_names = list(dataset.y_dict)
            if weight is not None:
                selected_weights[key] = weight
            if has_bound_sample_params(self.metrics):
                count = target_index(self.model, targets.graph)[-1]
                self.metrics = [slice_sample_loss(metric, targets.positions, count) for metric in self.metrics]
        if selected_weights:
            self.sample_weight = selected_weights

    def _check_fields(self, dataset, fields):
        selected = self._report_feature_names()
        missing = set(self._feature_names or selected).difference(dataset.X) | set(selected).difference(fields)
        if missing:
            raise ValidationError(f"{dataset.label} 缺少图报告变量 {sorted(missing)}")
        if not selected:
            raise ValidationError("报告的 features 须包含节点、端点或预测头的输入变量，定位及辅助字段可通过 target_frames 提供")

    @report_model_current
    def add_dataset(self, key, label, X, y=None, features=None, *, target_mask=None, target_frame=None, sample_weight=None):
        """向已建报告添加一份图或更新同名分区，随后按当前基准重新计算派生表。

        **参数**

        :param key: 数据集内部名称，例如 oot。
        :param label: 报告上显示的名称。
        :param X: 新图或原生 PyG 对象。
        :param y: 可选的原图目标标签。
        :param features: 沿用报告构造时的变量列表。
        :param target_mask: 与新图的监督目标等长的布尔掩码。
        :param target_frame: 可选的完整逐目标业务字段表。
        :param sample_weight: 可选的原图逐目标权重，按掩码取行。

        **输出结果**

        :return: None。使用 get_metrics 或 get_bin_table 读取更新后的结果。

        **参考引用**

        :meth:`hscredit.report.ModelReport.add_dataset`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData, GraphSAGE, ModelReport
        >>> g = GraphData(np.eye(4), [[0, 1], [1, 2]], y=[0, 1, 0, 1])
        >>> r = ModelReport(GraphSAGE(max_epochs=1).fit(g), datasets={"训练": g})
        >>> r.add_dataset("oot", "跨期", g, target_mask=np.array([True, True, False, False]))
        >>> int(r.get_metrics().set_index("统计项").loc["样本数", "跨期"])
        2
        """
        if features is not None and list(features) != self.feature_names:
            raise ValidationError("新增图数据集须使用当前报告的分析变量")
        if has_bound_sample_params(self.metrics):
            raise ValidationError("绑定逐行金融参数的指标对应原图目标，新增数据集请使用目标权重列")
        if isinstance(self.sample_weight, dict) and sample_weight is None:
            raise ValidationError("当前报告使用逐目标权重，请同时传入新数据集的 sample_weight")
        if not isinstance(self.sample_weight, dict) and sample_weight is not None:
            raise ValidationError("请在创建报告时为各分区统一配置 sample_weight")
        dataset, targets, fields, source, weight = self._prepare_graph_dataset(key, label, X, y, target_mask, target_frame, sample_weight, {})
        self._check_fields(dataset, fields)
        if isinstance(self.sample_weight, str):
            if self.sample_weight not in dataset.X:
                raise ValidationError(f"新增图数据集缺少权重列 {self.sample_weight}")
            validate_sample_weight(dataset.X[self.sample_weight], len(targets.labels))
        if self._label_names and list(dataset.y_dict or {}) != self._label_names:
            raise ValidationError("新增图数据集的业务标签口径与现有报告不一致")
        self._datasets[key], self._datasets_info[key] = dataset, label
        self._graph_targets[key], self._dataset_target_sources[key] = targets, source
        if weight is not None:
            self.sample_weight[key] = weight
        self._invalidate_caches()

    def _collect_training_process(self):
        self.model_context_.update(图任务=self.graph_task, 图类型=self.graph_type, 分数口径=self._score_definition(), 变量口径=self._feature_definition(), 报告分析字段数=len(self.feature_names), 可用图变量数=len(self._graph_fields))
        if self.task_type_ != "regression":
            self.model_context_["报告正类"] = int(self.report_class_)
            if self.num_classes > 2:
                self.model_context_["任务类型"] = "多分类（标准章节按指定类别对其余类别评估）"
        raw = super()._collect_training_process()
        trials = getattr(self.model, "search_results_", None)
        if isinstance(trials, pd.DataFrame) and not trials.empty:
            metric = trials.iloc[0]["指标"]
            minimize = graph_metric_direction(metric) == "minimize"
            direction = "最小化" if minimize else "最大化"
            best_index = getattr(self.model, "best_trial_index_", None)
            if best_index is None:
                best_index = trials["验证得分"].argmin() if minimize else trials["验证得分"].argmax()
            revision = getattr(self.model, "search_fit_revision_", None)
            relation = "固定验证搜索记录未保存原拟合修订"
            if revision is not None:
                relation = "当前报告模型是固定验证搜索选中的已拟合候选" if revision == self.model.fit_revision_ else "保留原固定验证搜索结果，当前模型已再次拟合"
            raw["模型口径"] = pd.concat([raw["模型口径"], pd.DataFrame([{"配置项": "与调参关系", "配置值": relation}])], ignore_index=True)
            raw["搜索指标"] = pd.DataFrame([{"指标": metric, "方向": direction}])
            method = getattr(self.model, "search_method_", "grid")
            raw["搜索设置"] = pd.DataFrame(
                [
                    ("搜索方式", {"grid": "网格搜索", "optuna": "Optuna"}[method]),
                    ("验证方式", "固定验证集"),
                    ("搜索指标", metric),
                    ("优化方向", direction),
                    ("候选数", len(trials)),
                    ("搜索选中试验", int(best_index) + 1),
                    ("最优验证得分", self.model.search_score_),
                ],
                columns=["配置项", "配置值"],
            )
            records = []
            metadata = {"验证得分", "指标", "最佳轮次", "训练轮数"}
            for i, trial in enumerate(trials.to_dict("records")):
                records.append(
                    {
                        "试验编号": i + 1,
                        "状态": "完成",
                        "搜索选中": i == best_index,
                        "各目标得分": [trial["验证得分"]],
                        "采样参数": {k: v for k, v in trial.items() if k not in metadata},
                        **{k: trial[k] for k in ("最佳轮次", "训练轮数") if k in trial},
                    }
                )
            raw["调参记录"] = pd.DataFrame(records)
        return raw

    def _feature_definition(self):
        if self._use_embeddings:
            head = "回归头" if self.task_type_ == "regression" else "分类头"
            return f"{head}实际输入的目标表示，每列为一个表示维度"
        return "目标类型节点的原始输入特征" if self.graph_task == "node" else "候选边的源、目的节点特征及与消息边对齐的边属性"

    def _positive_definition(self):
        positive = f"类别 {self.report_class_}"
        if self._is_overdue_cfg() and set(self._dataset_target_sources.values()) == {"overdue"}:
            fields, thresholds = self._overdue_dpds()
            if len(fields) == len(thresholds) == 1:
                positive += f"（{fields[0]} {self.overdue_operator} {thresholds[0]}）"
            elif fields and thresholds:
                positive += "（满足任一已配置逾期条件）"
        return positive

    def _score_definition(self):
        if self.task_type_ == "regression":
            return "连续预测值，残差为预测值减实际值"
        if self.prediction_method in ("predict_proba", "predict_prob"):
            return f"报告正类为{self._positive_definition()}，分数取该类预测概率"
        if self.prediction_method == "predict":
            return f"预测为类别 {self.report_class_} 记为 1，其他预测记为 0"
        return f"所选预测方法的原始分数，正类为 {self.report_class_}"

    def _decision_definition(self):
        if self.prediction_method in ("predict_proba", "predict_prob"):
            return "取概率最大的类别，并列时按模型列序取第一个并列类别"
        if self.prediction_method == "predict":
            return "采用模型 predict 返回的类别"
        return "所选方法输出连续分数"

    def _task_values(self, key, weighted=False):
        item = self._graph_targets[key]
        valid = np.isfinite(item.labels)
        if not valid.any():
            return {}
        weight = self._metric_weight(key, weighted=weighted)
        return _classification_metrics(item.labels[valid].astype(int), None if item.decisions is None else item.decisions[valid], None if item.probability is None else item.probability[valid], self.num_classes, weight)

    def _extra_metric_rows(self, label, *, weighted=False):
        if self.label_metrics_:
            for key, item in self._graph_targets.items():
                if item.decisions is not None:
                    self._label_prediction_cache[key] = (item.decisions == self.report_class_).astype(int)
        rows = super()._extra_metric_rows(label, weighted=weighted)
        if self._overall_metrics:
            scores = {ds.label: self._task_values(key, weighted) for key, ds in self._datasets.items()}
            for metric in self._overall_metrics:
                prefix = "多分类" if self.num_classes > 2 and metric != "macro_f1" else ""
                name = ("宏平均" if self.num_classes > 2 and metric in {"auc", "precision", "recall", "f1"} else prefix) + _METRIC_NAMES[metric]
                rows.append({"统计项": name, **{key: values.get(metric, np.nan) for key, values in scores.items()}})
        return rows

    @report_model_current
    def get_temporal_summary(self):
        """列出每份时序图的构图规则与完整拓扑规模，报告掩码仅控制监督目标。"""
        rows = []
        for key, item in self._graph_targets.items():
            summary = getattr(item.graph, "temporal_summary", None)
            if summary:
                rows.append({"数据集": self._datasets[key].label, **summary, "本分区目标数": len(item.positions)})
        return pd.DataFrame(rows)

    def _to_dict_impl(self):
        from ..utils.json import json_safe

        result = super()._to_dict_impl()
        result["图任务整体效果"] = json_safe(self.get_graph_metrics().to_dict("records"))
        temporal = self.get_temporal_summary()
        if not temporal.empty:
            result["时序构图"] = json_safe(temporal.to_dict("records"))
        return result

    def _graph_overview(self, key, item):
        schema = topology_table(item.graph)
        return {
            "数据集": self._datasets[key].label,
            "图类型": self.graph_type,
            "任务": self.graph_task,
            "节点数": int(schema.loc[schema["对象"] == "节点", "数量"].sum()),
            "边数": int(schema.loc[schema["对象"] == "消息边", "数量"].sum()),
            "目标数": len(item.labels),
            "有效标签数": int(np.isfinite(item.labels).sum()),
        }

    @report_model_current
    def get_graph_metrics(self):
        """按数据集返回图规模及全类别效果。

        **参数**

        无。掩码和权重沿用构造配置。

        **输出结果**

        :return: 每个数据集一行的 DataFrame。节点数与消息边数统计完整拓扑，目标数只统计选中的行。
            多分类的“宏平均F1”对模型全部类别取平均；“宏平均F1（出现类别）”对真实或预测出现的
            类别取平均，与原生评估和搜索的 macro_f1 一致。

        **参考引用**

        :meth:`hscredit.report.ModelReport.get_metrics`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData, GraphSAGE, auto_model_report
        >>> g = GraphData(np.eye(4), [[0, 1], [1, 2]], y=[0, 1, 0, 1])
        >>> r = auto_model_report(GraphSAGE(max_epochs=1).fit(g), datasets={"测试": g}, verbose=False)
        >>> int(r.get_graph_metrics().iloc[0]["目标数"])
        4
        """
        rows = []
        for key, item in self._graph_targets.items():
            row = {**self._graph_overview(key, item), "类别数": self.num_classes}
            for weighted in ([False, True] if self.show_weighted_metrics else [False]):
                for metric, value in self._task_values(key, weighted).items():
                    name = "KS" if metric == "ks" else _METRIC_NAMES[metric]
                    if self.num_classes > 2 and metric in ("f1", "precision", "recall", "auc"):
                        name = "宏平均" + name
                    row[name + ("（加权）" if weighted else "")] = value
            rows.append(row)
        return pd.DataFrame(rows)

    @report_model_current
    def get_class_metrics(self):
        """逐类别统计样本数、命中数和该类别的 OvR 区分度。

        **参数**

        无。

        **输出结果**

        :return: 数据集、类别、实际样本数、预测样本数、命中数、AUC 和 KS 等字段的 DataFrame。
            每一行使用对应类别的概率列。某一类别缺少正例或反例时区分度留空。

        **参考引用**

        :meth:`hscredit.report.GraphModelReport.get_graph_metrics`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData, GraphSAGE, auto_model_report
        >>> g = GraphData(np.eye(4), [[0, 1], [1, 2]], y=[0, 1, 0, 1])
        >>> r = auto_model_report(GraphSAGE(max_epochs=1).fit(g), datasets={"测试": g}, verbose=False)
        >>> r.get_class_metrics()["实际样本数"].tolist()
        [2, 2]
        """
        rows = []
        for key, item in self._graph_targets.items():
            valid = np.isfinite(item.labels)
            for cls in range(self.num_classes):
                y = item.labels[valid] == cls
                row = {"数据集": self._datasets[key].label, "类别": cls, "实际样本数": int(y.sum()), "预测样本数": None, "命中数": None, "AUC": np.nan, "KS": np.nan}
                if item.decisions is not None:
                    found = item.decisions[valid] == cls
                    row.update(预测样本数=int(found.sum()), 命中数=int((found & y).sum()))
                if item.probability is not None and np.unique(y).size == 2:
                    p = item.probability[valid, cls]
                    row.update(AUC=roc_auc_score(y, p), KS=ks(y.astype(int), p))
                rows.append(row)
        return pd.DataFrame(rows)

    def get_eval_results(self):
        """返回拟合阶段记录的最终评估，与训练章节中的“最终评估”一致。

        :return: 最终评估 DataFrame；未传入独立评估集时可为空表。

        **参考引用**

        :meth:`hscredit.report.ModelReport.get_training_process`。
        """
        return self.get_training_process().get("最终评估", pd.DataFrame())

    @report_model_current
    def get_prediction_summary(self):
        """按数据集核对分类决策，使用掩码内具有有效标签的目标和实际样本数。

        **参数**

        无。沿用构造报告时指定的分区掩码与 report_class。

        **输出结果**

        :return: DataFrame。二分类按 report_class 列出正确判正、漏判、误报、正确判负的数量，
            以及可用的正类概率范围。多分类列出实际出现的“实际类别、预测类别”组合和样本数。
            仅提供连续分数时列出分数范围。

        **参考引用**

        :func:`hscredit.core.metrics.confusion_matrix`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData, GraphSAGE, ModelReport
        >>> g = GraphData(np.eye(4), [[0, 1], [1, 2]], y=[0, 1, 0, 1])
        >>> r = ModelReport(GraphSAGE(max_epochs=1).fit(g), datasets={"验证": g})
        >>> int(r.get_prediction_summary().iloc[0]["实际正类数"])
        2
        """
        rows = []
        for key, item in self._graph_targets.items():
            ds = self._datasets[key]
            valid = np.isfinite(item.labels)
            truth = item.labels[valid].astype(int)
            if item.decisions is None:
                scores = ds.score[valid]
                rows.append({"数据集": ds.label, "有效样本数": len(truth), "最低模型分数": scores.min() if scores.size else np.nan, "最高模型分数": scores.max() if scores.size else np.nan})
                continue
            decisions = item.decisions[valid].astype(int, copy=False)
            if self.num_classes == 2:
                tn, fp, fn, tp = confusion_matrix(truth, decisions, labels=[1 - self.report_class_, self.report_class_]).ravel()
                row = {"数据集": ds.label, "报告正类": self.report_class_, "有效样本数": len(truth), "实际正类数": tp + fn, "预测正类数": tp + fp, "正确判正数": tp, "漏判数": fn, "误报数": fp, "正确判负数": tn}
                if item.probability is not None:
                    p = item.probability[valid, self.report_class_]
                    row.update(最低正类概率=p.min() if p.size else np.nan, 最高正类概率=p.max() if p.size else np.nan)
                rows.append(row)
            else:
                total = np.bincount(truth, minlength=self.num_classes)
                pairs, counts = np.unique(np.column_stack((truth, decisions)), axis=0, return_counts=True)
                for (actual, predicted), count in zip(pairs, counts):
                    rows.append({"数据集": ds.label, "实际类别": actual, "预测类别": predicted, "样本数": count, "占该实际类别比例": count / total[actual]})
        if self.num_classes > 2 and self.prediction_method in ("predict_proba", "predict_prob", "predict"):
            return pd.DataFrame(rows, columns=["数据集", "实际类别", "预测类别", "样本数", "占该实际类别比例"])
        return pd.DataFrame(rows)

    def _record_identifiers(self, key, loc_cols, rows):
        """按分区校验业务编号的唯一性，再取所选行及原图端点。"""
        from ._model_layout import record_identifier

        ds = self._datasets[key]
        graph_fields = ("目标节点类型", "候选关系", "源节点编号", "目的节点编号")
        if getattr(self._graph_targets[key].graph, "temporal_summary", None):
            graph_fields += TEMPORAL_FIELDS
        index_name = f"{_TARGET_NAMES[self.graph_task]}索引"
        requested = [loc_cols] if isinstance(loc_cols, str) else list(dict.fromkeys(loc_cols or []))
        requested_ids = [name for name in requested if name != "目标位置" and name not in graph_fields]
        reserved = {"数据集", index_name, "实际类别", "预测类别", "判定结果", "模型分数", "组内排名", "正类概率", "负类概率"}
        if self.task_type_ == "regression":
            reserved.update({"实际值", "预测值", "残差", "绝对误差"})
        else:
            reserved.update(f"类别{i}概率" for i in range(self.num_classes))
        # 显式保留图内索引时已能唯一定位，只需格式化实际输出的业务编号。
        explicit_index = "目标位置" in requested
        source = ds.X.iloc[rows] if explicit_index else ds.X
        identifiers = pd.DataFrame(index=source.index)
        for name in requested_ids:
            if name in ds.X:
                column = f"定位字段（{name}）" if name in reserved else name
                if column in identifiers:
                    raise ValidationError(f"定位字段 {name!r} 与另一输出列重名")
                identifiers[column] = source[name].map(record_identifier)
        keep_index = explicit_index or not requested_ids or len(identifiers.columns) != len(requested_ids) or identifiers.isna().any(axis=None) or identifiers.eq("").any(axis=None) or identifiers.duplicated().any()
        frame = identifiers if explicit_index else identifiers.iloc[rows].copy()
        frame.insert(0, "数据集", ds.label)
        frame[index_name] = self._graph_targets[key].positions[rows]
        for name in graph_fields:
            if name in ds.X:
                values = ds.X[name].iloc[rows]
                frame[name] = values.map(record_identifier).to_numpy() if name == "用户标识" else values.to_numpy()
        return frame, keep_index

    @report_model_current
    def get_prediction_details(self, dataset=None, loc_cols=None):
        """在程序内读取一个或多个分区的逐目标预测快照，行顺序与掩码选中的模型输出一致。

        报告导出使用 :meth:`get_hard_samples` 选取有代表性的误判。

        **参数**

        :param dataset: 数据集名称，默认返回全部分区。
        :param loc_cols: 一个或多个业务定位字段，例如订单号。省略、缺失或组合值重复时保留图内零起始索引。
            可显式加入“目标位置”以同时保留业务编号与图内索引。

        **输出结果**

        :return: DataFrame。概率模式按类别编号各列一次概率，类别模式给出模型返回的预测类别。
            独立分数模式保留原始模型分数。候选边另含端点编号，缺失标签行标为“无有效标签”。

        **参考引用**

        :meth:`hscredit.report.GraphModelReport.get_prediction_summary`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData, GraphSAGE, ModelReport
        >>> g = GraphData(np.eye(3), [[0, 1], [1, 2]], y=[0, 1, 0])
        >>> r = ModelReport(GraphSAGE(max_epochs=1).fit(g), datasets={"测试": g})
        >>> r.get_prediction_details("测试")["节点索引"].tolist()
        [0, 1, 2]
        """
        keys = self._graph_targets if dataset is None else [self._resolve_dataset_key(dataset)]
        index_name = f"{_TARGET_NAMES[self.graph_task]}索引"
        probability_fields = [f"类别{i}概率" for i in range(self.num_classes)]
        parts = []
        keep_index = False
        for key in keys:
            item = self._graph_targets[key]
            ds = self._datasets[key]
            frame, needs_index = self._record_identifiers(key, loc_cols, slice(None))
            keep_index |= needs_index
            frame["实际类别"] = item.labels
            if item.decisions is not None:
                frame["预测类别"] = item.decisions
                correct = item.labels == item.decisions
                if self.num_classes == 2:
                    positive = item.decisions == self.report_class_
                    outcome = np.select([correct & positive, correct, positive], ["正确判正", "正确判负", "误报"], default="漏判")
                else:
                    outcome = np.where(correct, "正确", "误判")
                frame["判定结果"] = np.where(np.isfinite(item.labels), outcome, "无有效标签")
            if item.probability is not None:
                frame = pd.concat([frame, pd.DataFrame(item.probability, columns=probability_fields, index=frame.index)], axis=1)
            elif item.decisions is None:
                frame["模型分数"] = ds.score
            parts.append(frame)
        details = pd.concat(parts, ignore_index=True)
        return details if keep_index else details.drop(columns=index_name)

    @report_model_current
    def get_hard_samples(self, dataset=None, loc_cols=None):
        """按误判方向从每个分区各取最多 5 个难样本。

        **参数**

        :param dataset: 数据集名称，默认分别在所有分区筛选。
        :param loc_cols: 定位目标的业务编号，可为单列或多列。缺失或重复时补充原图索引。

        **输出结果**

        :return: DataFrame。漏判按负类概率降序，误报按正类概率降序。概率相同按原图目标顺序取样。
            多分类以 report_class 为正类，其余类别的概率之和为负类概率，预测类别沿用模型判定。
            正确判定、缺失标签及其余类别之间的误判不参与。缺少类别概率时返回空表。

        **参考引用**

        :meth:`hscredit.report.GraphModelReport.get_prediction_summary`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData, GraphSAGE, ModelReport
        >>> g = GraphData(np.eye(4), [[0, 1], [1, 2]], y=[0, 1, 0, 1])
        >>> r = ModelReport(GraphSAGE(max_epochs=1).fit(g), datasets={"测试": g})
        >>> bool(r.get_hard_samples("测试")["判定结果"].isin(["漏判", "误报"]).all())
        True
        """
        keys = self._graph_targets if dataset is None else [self._resolve_dataset_key(dataset)]
        focus = self.report_class_
        parts = []
        keep_index = False
        for key in keys:
            item = self._graph_targets[key]
            rows, kinds, ranks = [], [], []
            positive = negative = np.empty(0)
            if item.probability is not None:
                positive = item.probability[:, focus]
                if self.num_classes == 2:
                    negative = item.probability[:, 1 - focus]
                else:
                    negative = item.probability[:, :focus].sum(axis=1, dtype=float) + item.probability[:, focus + 1 :].sum(axis=1, dtype=float)
                valid = np.isfinite(item.labels)
                actual_positive, predicted_positive = item.labels == focus, item.decisions == focus
                for kind, mask, probability in (("漏判", actual_positive & ~predicted_positive, negative), ("误报", ~actual_positive & predicted_positive, positive)):
                    candidates = np.flatnonzero(valid & mask)
                    top = pd.Series(probability[candidates], index=candidates).nlargest(_HARD_SAMPLE_LIMIT, keep="first").index
                    rows.extend(top)
                    kinds.extend([kind] * len(top))
                    ranks.extend(range(1, len(top) + 1))
            selected = np.asarray(rows, dtype=int)
            frame, needs_index = self._record_identifiers(key, loc_cols, selected)
            keep_index |= needs_index
            frame.insert(1, "判定结果", kinds)
            frame.insert(2, "组内排名", np.asarray(ranks, dtype=int))
            frame["实际类别"] = item.labels[selected].astype(int)
            frame["预测类别"] = item.decisions[selected] if selected.size else np.empty(0, dtype=int)
            frame["负类概率"], frame["正类概率"] = negative[selected], positive[selected]
            parts.append(frame)
        records = pd.concat(parts, ignore_index=True)
        return records if keep_index else records.drop(columns=f"{_TARGET_NAMES[self.graph_task]}索引")

    def _supplementary_chapters(self, training_name, *, include_sample_records=True):
        index = int(training_name.split("-")[0]) + 1
        chapters = {f"{index}-图任务分析": ("图输入、分类口径及各分区的预测表现", self._write_graph_chapter)}
        if include_sample_records and self.prediction_method in ("predict_proba", "predict_prob"):
            name = f"{index + 1}-{_TARGET_NAMES[self.graph_task]}难样本"
            chapters[name] = (f"各数据集分别取漏判、误报概率最高的前 {_HARD_SAMPLE_LIMIT} 个样本", self._write_hard_samples_chapter)
        return chapters

    @staticmethod
    def _reset_previous_graph_report(writer, basic_sheet):
        """复用已有图报告的工作簿时替换生成章节，保留调用方的其他工作表。"""
        from ._model_layout import chapter_number

        book = writer.workbook
        captions = {"图任务分析"} | {target + kind for target in _TARGET_NAMES.values() for kind in ("预测明细", "难样本")}
        generated = set()
        for ws in book.worksheets:
            prefix, _, caption = ws.title.partition("-")
            if prefix.isdecimal() and caption in captions and ws["B2"].value == f"{chapter_number(int(prefix))}、{caption}":
                generated.add(ws.title)
        if not generated:
            return

        # 目录中的报告链接限定了需重写的标准章节。旧版基本信息有合并单元格，
        # 部署页还可能有上一次的样例，两者都不能直接在旧区域上覆盖。
        if "目录" in book:
            contents = book["目录"]
            linked = {cell.value for (cell,) in contents.iter_rows(min_col=3, max_col=3) if cell.hyperlink and isinstance(cell.value, str) and cell.hyperlink.location == f"#'{cell.value}'!B2"}
            if linked.intersection(generated):
                standard = {"2-模型性能", "3-入模变量分析", "4-稳定性分析", "5-模型参数", "6-模型部署需求", "7-模型解释"}
                generated.update(name for name in linked.intersection(book.sheetnames) if name in standard or name.endswith("-训练与调参过程") or (name == basic_sheet.title and book[name]["B2"].value == "一、基本信息"))
                generated.add("目录")
        for name in generated:
            ws = book[name]
            if ws is basic_sheet:
                # 保留外部传入的 Worksheet 引用。
                for area in list(ws.merged_cells.ranges):
                    ws.unmerge_cells(str(area))
                ws.delete_rows(1, ws.max_row)
                ws._images.clear()
                ws._charts.clear()
            else:
                book.remove(ws)

    def _to_excel_impl(self, filepath, **kwargs):
        if kwargs.get("_writer") is not None:
            self._reset_previous_graph_report(kwargs["_writer"], kwargs["_sheet"])
        if not kwargs.get("project_desc"):
            task = "回归" if self.task_type_ == "regression" else "分类"
            kwargs["project_desc"] = f"{kwargs.get('model_name') or type(self.model).__name__} 图{task}模型。{self._score_definition()}。"
        loc_cols = kwargs.get("loc_cols")
        if loc_cols is None:
            loc_cols = ["目标位置"]
        if getattr(self._graph_targets[self._train_key].graph, "temporal_summary", None):
            loc_cols = [loc_cols] if isinstance(loc_cols, str) else list(loc_cols)
            loc_cols.extend(c for c in TEMPORAL_FIELDS if c not in loc_cols and all(c in d.X for d in self._datasets.values()))
        kwargs["loc_cols"] = loc_cols
        if kwargs.get("feature_info") is None:
            graph = self._graph_targets[self._train_key].graph
            inputs = []
            for item in topology_table(graph).to_dict("records"):
                if getattr(graph, "user_edge_index", None) is not None and item["类型或关系"] == " / ".join(USER_RELATION):
                    inputs.extend(
                        [
                            {"输入字段": "user_edge_index", "类型或关系": item["类型或关系"], "形状": "(2, 用户间边数)", "输入说明": "按用户图编号连接较早和较晚用户"},
                            {"输入字段": "user_edge_weight", "类型或关系": item["类型或关系"], "形状": "(用户间边数,)", "输入说明": "用户间边对应的时间间隔倒数"},
                        ]
                    )
                    continue
                node = item["对象"] == "节点"
                name = "x" if node else "edge_index"
                shape = f"(节点数, {item['特征数']})" if node else "(2, 消息边数)"
                if isinstance(graph, HeteroGraphData):
                    name += "_dict"
                inputs.append({"输入字段": name, "类型或关系": item["类型或关系"], "形状": shape, "输入说明": "特征列顺序与训练时一致" if node else "源节点和目的节点在对应类型内的局部编号"})
                if not node and item["特征数"]:
                    if getattr(graph, "temporal_summary", None):
                        inputs.append({"输入字段": "edge_attr", "类型或关系": item["类型或关系"], "形状": "(订单边数,)", "输入说明": "订单边对应的时间间隔倒数"})
                    else:
                        inputs.append({"输入字段": "edge_attr_dict" if isinstance(graph, HeteroGraphData) else "edge_attr", "类型或关系": item["类型或关系"], "形状": f"(消息边数, {item['特征数']})", "输入说明": "按消息边顺序提供属性"})
            if self.graph_task != "node":
                fields = {"edge": "edge_label_index", "graph": "batch", "subgraph": "subgraph_batch"}
                name = fields[self.graph_task]
                if isinstance(graph, HeteroGraphData):
                    name += "_dict"
                elif self.graph_task == "subgraph" and graph.subgraph_index is not None:
                    name = "subgraph_index"
                inputs.append({"输入字段": name, "类型或关系": self.graph_task, "输入说明": "决定每一行模型输出对应的候选边或分组"})
            kwargs["feature_info"] = pd.DataFrame(inputs)
        return super()._to_excel_impl(filepath, **kwargs)

    def _write_graph_chapter(self, writer, sheet, destination, with_plots, include_sample_records, loc_cols, result):
        from ..excel import dataframe2excel
        from ._model_layout import chapter_number

        index = int(sheet.title.split("-")[0])
        writer.insert_value2sheet(sheet, "B2", f"{chapter_number(index)}、图任务分析", style="header_middle")
        writer.insert_hyperlink2sheet(sheet, "B2", hyperlink="#'目录'!B2")
        sheet.sheet_view.showGridLines = False
        schemas = [topology_table(item.graph).assign(数据集=self._datasets[k].label) for k, item in self._graph_targets.items()]
        regression = self.task_type_ == "regression"
        task = _TARGET_NAMES[self.graph_task] + ("回归" if regression else "分类")
        metrics = self.get_graph_metrics().replace({"任务": {self.graph_task: task}, "图类型": {"homogeneous": "同构图", "heterogeneous": "异构图"}})
        definitions = [("学习器", type(self.model).__name__), ("任务", task), ("报告分数", self._score_definition())]
        if not regression:
            definitions.append(("类别判定", self._decision_definition()))
        settings = pd.DataFrame([*definitions, ("分析变量", self._feature_definition())], columns=["项目", "说明"])
        sections = [("图模型与统计口径", settings), ("图输入与关系模式", pd.concat(schemas, ignore_index=True)), ("图任务整体效果", metrics)]
        temporal = self.get_temporal_summary()
        if not temporal.empty:
            sections.insert(2, ("时序构图", temporal))
        if not regression and self.num_classes > 2:
            sections.append(("逐类效果（该类对其余类别）", self.get_class_metrics()))
        summary = self.get_prediction_summary()
        if not summary.empty:
            if regression:
                title = "连续目标与预测值"
            elif self.prediction_method not in ("predict_proba", "predict_prob", "predict"):
                title = "报告分数分布"
            elif self.num_classes == 2:
                title = f"二分类判定结果（正类为类别 {self.report_class_}）"
                summary = summary.drop(columns="报告正类")
            else:
                title = "实际与预测类别分布"
            sections.append((title, summary))
        if regression and include_sample_records:
            records = self.get_hard_samples(loc_cols=loc_cols)
            if not records.empty:
                sections.append((f"各分区绝对误差前 {_HARD_SAMPLE_LIMIT} 个样本", records))
        if with_plots and destination is not None:
            artifacts = self._export_graph_html(Path(destination), result)
            if artifacts:
                sections.insert(2, ("交互图", pd.DataFrame(artifacts).assign(文件="打开 HTML")))
        row = 5
        ratio_names = {"准确率", "精确率", "召回率", "F1", "F1（出现类别）", "AUC", "KS", "占该实际类别比例", "最低正类概率", "最高正类概率"}
        for number, (title, table) in enumerate(sections, 1):
            percent_cols = [c for c in table if c.removesuffix("（加权）").removeprefix("宏平均") in ratio_names]
            loss_cols = [c for c in table if c.removesuffix("（加权）") in {"Brier", "LogLoss"}]
            ks_cols = [c for c in percent_cols if c.removesuffix("（加权）").removeprefix("宏平均") == "KS"]
            row, _ = dataframe2excel(table, writer, sheet_name=sheet, start_row=row, start_col=2, title=f"{number}、{title}", index=False, speed="fast", decimal=None, percent_cols=percent_cols, color_cols=ks_cols, custom_cols=loss_cols, custom_format="0.0000", auto_width=table is not settings, left_cols=["说明"] if table is settings else None)
            if table is settings:
                for line in range(row - len(settings) - 1, row):
                    sheet.merge_cells(start_row=line, end_row=line, start_column=3, end_column=8)
            if title == "交互图":
                for line, entry in enumerate(artifacts, row - len(artifacts)):
                    sheet.cell(line, 4).hyperlink = entry["文件"]
            row += 2
        if include_sample_records and not regression:
            if self.prediction_method in ("predict_proba", "predict_prob"):
                detail = f"{index + 1}-{_TARGET_NAMES[self.graph_task]}难样本"
                writer.insert_value2sheet(sheet, (row, 2), f"查看{_TARGET_NAMES[self.graph_task]}难样本", style="middle")
                writer.insert_hyperlink2sheet(sheet, (row, 2), hyperlink=f"#'{detail}'!B2")
            else:
                writer.insert_value2sheet(sheet, (row, 2), "当前预测方法未提供类别概率，无法按概率筛选难样本。", end_space=(row, 8), style="middle", align={"horizontal": "left"})

    def _write_hard_samples_chapter(self, writer, sheet, destination, with_plots, include_sample_records, loc_cols, result):
        from ..excel import dataframe2excel
        from ._model_layout import chapter_number

        name = _TARGET_NAMES[self.graph_task]
        number = int(sheet.title.split("-")[0])
        records = self.get_hard_samples(loc_cols=loc_cols)
        sheet.sheet_view.showGridLines = False
        writer.insert_value2sheet(sheet, "B2", f"{chapter_number(number)}、{name}难样本", style="header_middle")
        writer.insert_hyperlink2sheet(sheet, "B2", hyperlink="#'目录'!B2")
        end_col = 1 + len(records.columns)
        note = f"正类为{self._positive_definition()}。每个数据集分别取最多 {_HARD_SAMPLE_LIMIT} 个漏判和 {_HARD_SAMPLE_LIMIT} 个误报。" "漏判按负类概率降序，误报按正类概率降序，并列时按原图目标顺序。"
        if self.num_classes > 2:
            note += "负类概率为其余类别的概率之和。"
        if records.empty:
            writer.insert_value2sheet(sheet, "B6", "所有分区均无符合条件的漏判或误报样本。", end_space=(6, end_col), style="middle", align={"horizontal": "left"})
        else:
            for kind in ("漏判", "误报"):
                if not records["判定结果"].eq(kind).any():
                    note += f"所有分区均无{kind}样本。"
            dataframe2excel(records, writer, sheet_name=sheet, start_row=6, start_col=2, index=False, speed="fast", decimal=None, percent_cols=["负类概率", "正类概率"], auto_filter=True, auto_width=True)
            sheet.freeze_panes = sheet.cell(7, 2 + records.columns.get_loc("实际类别")).coordinate
        writer.insert_value2sheet(sheet, "B4", note, end_space=(4, end_col), style="middle", align={"horizontal": "left"}, wrap_text=True, auto_height=True)

    def _export_graph_html(self, output, result):
        from ..core.viz import plot_graph, plot_embeddings

        files = []
        for index, (key, item) in enumerate(self._graph_targets.items(), 1):
            name = self._datasets[key].label
            kind, _, _, count = target_index(self.model, item.graph)
            mask = np.zeros(count, dtype=bool)
            mask[item.positions] = True
            temporal = getattr(item.graph, "temporal_summary", None)
            plots = ["图结构", "嵌入"]
            if temporal and self.graph_task == "graph":
                plots.insert(1, "用户间关系")
            for plot in plots:
                section = f"{name} {plot}"
                result.plan(section)
                path = output.with_name(f"{output.stem}_图{index}.{plot}.html")
                try:
                    if temporal and plot in ("图结构", "用户间关系"):
                        temporal_chart(item, users=plot == "用户间关系").render(str(path))
                    elif plot == "图结构":
                        if self.graph_task == "node":
                            labels = np.full(count, None, dtype=object)
                            labels[item.positions] = item.labels
                            plot_graph(item.graph, labels=labels if kind is None else {kind: labels}, color_by="label", save=path)
                        else:
                            plot_graph(item.graph, color_by="type", save=path)
                    else:
                        plot_embeddings(self.model, item.graph, level="target", target_mask=mask, labels=item.labels, save=path)
                    result.artifacts.append({"类型": f"{plot}HTML", "路径": str(path), "数据集": name})
                    files.append({"数据集": name, "图表": plot, "文件": path.name})
                    result.success(section)
                except Exception as exc:
                    result.failure(section, str(exc))
        return files

    def release_data(self):
        """保留标准汇总指标，释放原图、各类别预测及标准报告的逐行输入。

        :return: None。已缓存的 summary 和 get_metrics 仍可读取。

        **参考引用**

        :meth:`hscredit.report.ModelReport.release_data`。
        """
        super().release_data()
        self._graph_targets.clear()


class GraphRegressionReport(GraphModelReport):
    """按原图目标计算连续值预测误差及分箱统计。

    **参数**

    :param model: 已训练的图回归模型。
    :param datasets: 名称到图或 (图, 连续目标) 的映射。未单独提供目标时使用图内标签。
    :param target_masks: 与每份原图监督目标等长的布尔掩码，多个分区可复用同一次推理。
    :param target_frames: 每个原图目标对应一行的业务字段，可包含金额、日期及权重。

    **属性**

    :ivar graph_task: 图回归的监督层级。
    :ivar feature_names: 节点输入字段或池化后的回归头输入字段。

    **输出结果**

    get_graph_metrics 汇总完整图规模及每个分区的误差，get_prediction_details 按目标返回连续预测值及残差。
    时序图的 get_temporal_summary 另列构图范围、时间单位和两层边数。

    **参考引用**

    :class:`hscredit.report.ModelReport`、:func:`hscredit.report.auto_model_report`。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GCN, GraphData, auto_model_report
    >>> graph = GraphData(np.eye(3), [[0, 1], [1, 2]], y=[-1.0, 0.25, 1.5])
    >>> model = GCN(objective="regression", max_epochs=1).fit(graph)
    >>> report = auto_model_report(model, datasets={"训练": graph}, verbose=False)
    >>> report.get_prediction_details()["实际值"].tolist()
    [-1.0, 0.25, 1.5]
    """

    def _configure_graph_task(self, model, report_class):
        from ._regression_model import is_regression

        if not is_regression(model):
            raise ValidationError("图回归报告需要已训练的回归模型")
        if report_class is not None:
            raise ValidationError("图回归报告不使用 report_class，请省略类别编号")

    @report_model_current
    def get_graph_metrics(self):
        """按分区列出完整图规模、有效目标数和连续预测误差。"""
        from ._regression_model import METRICS

        metrics = self.get_metrics().set_index("统计项").loc[list(METRICS.values())]
        rows = []
        for key, item in self._graph_targets.items():
            row = self._graph_overview(key, item)
            label = row["数据集"]
            row.update(metrics[label].to_dict())
            if self.show_weighted_metrics:
                row.update({f"{k}（加权）": v for k, v in metrics[f"{label}（加权）"].items()})
            rows.append(row)
        return pd.DataFrame(rows)

    def get_class_metrics(self):
        """图回归不按类别统计，使用 get_graph_metrics 查看误差。"""
        raise ValidationError("图回归没有类别，请使用 get_graph_metrics 查看预测误差")

    @report_model_current
    def get_prediction_summary(self):
        """返回有效目标的均值、预测均值及平均残差。"""
        table = self.get_metrics().set_index("统计项")
        labels = [dataset.label for dataset in self._datasets.values()]
        result = table.loc[["样本数", "目标均值", "预测均值", "平均残差"], labels].T
        result["样本数"] = result["样本数"].astype(int)
        return result.rename_axis(index="数据集", columns=None).reset_index()

    def _residuals(self, dataset, loc_cols, *, hard_only):
        keys = self._graph_targets if dataset is None else [self._resolve_dataset_key(dataset)]
        parts = []
        keep_index = False
        for key in keys:
            truth = self._graph_targets[key].labels
            prediction = self._datasets[key].prediction
            error = prediction - truth
            rows = slice(None)
            if hard_only:
                rows = pd.Series(abs(error)).dropna().nlargest(_HARD_SAMPLE_LIMIT).index.to_numpy()
            frame, needs_index = self._record_identifiers(key, loc_cols, rows)
            keep_index |= needs_index
            frame["实际值"], frame["预测值"] = truth[rows], prediction[rows]
            frame["残差"], frame["绝对误差"] = error[rows], abs(error[rows])
            parts.append(frame)
        details = pd.concat(parts, ignore_index=True)
        return details if keep_index else details.drop(columns=f"{_TARGET_NAMES[self.graph_task]}索引")

    @report_model_current
    def get_prediction_details(self, dataset=None, loc_cols=None):
        """按原图目标顺序返回预测快照，缺失标签对应的残差留空。"""
        return self._residuals(dataset, loc_cols, hard_only=False)

    @report_model_current
    def get_hard_samples(self, dataset=None, loc_cols=None):
        """各分区按绝对误差降序返回前五个有效目标，并列时沿用原图顺序。"""
        return self._residuals(dataset, loc_cols, hard_only=True)

    def _supplementary_chapters(self, training_name, *, include_sample_records=True):
        index = int(training_name.split("-")[0]) + 1
        return {f"{index}-图任务分析": ("图输入、连续目标与预测误差", self._write_graph_chapter)}


def graph_auto_model_report(model, **kwargs):
    """兼容旧的图报告快捷入口，使用与 ML、net 相同的报告参数和交付流程。"""
    from .model_report import auto_model_report

    return auto_model_report(model, **kwargs)


__all__ = ["GraphModelReport", "GraphRegressionReport", "graph_auto_model_report"]
