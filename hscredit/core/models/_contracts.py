"""模型公共契约：字段、标签、概率、样本参数及轻量推理制品。"""

import copy
import inspect
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.utils.validation import check_is_fitted
from ...utils.data_contracts import extract_target_column, validate_target
from ._workflow import ModelWorkflowMixin

SAMPLE_PARAMETER_NAMES = frozenset({"sample_weight", "base_margin", "init_score", "baseline", "groups"})


def evaluation_set_entries(eval_set, *, parameter="eval_set"):
    """按 ModelReport.datasets 的命名规则整理评估集，保留原始对象及顺序。

    字典的键为数据集名称；列表自动命名为数据集1、数据集2等。
    另接受单个 DataFrame 或 (X, y)。这里只解析容器，不解析标签或原生框架容器。
    """
    if eval_set is None:
        return []
    if isinstance(eval_set, dict):
        entries = [(str(name), value) for name, value in eval_set.items()]
    elif isinstance(eval_set, pd.DataFrame):
        entries = [("数据集1", eval_set)]
    elif isinstance(eval_set, (list, tuple)):
        try:
            is_pair = len(eval_set) == 2 and np.ndim(eval_set[0]) == 2 and (eval_set[1] is None or np.ndim(eval_set[1]) == 1)
        except (TypeError, ValueError):
            is_pair = False  # 数据集列表中的 (矩阵, 标签) 本身通常不能转为齐次数组。
        values = [eval_set] if is_pair else eval_set
        entries = [(f"数据集{i + 1}", value) for i, value in enumerate(values)]
    else:
        raise ValueError(f"{parameter} 必须为数据集字典、列表、单个 (X, y) 或 DataFrame")
    if not entries:
        raise ValueError(f"{parameter} 不能为空，请提供评估数据")
    names = [name for name, _ in entries]
    if any(not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError(f"{parameter} 的数据集名称不能为空，转为字符串后不能重复")
    return entries


def extract_target(X, y=None, target=None, *, require_y=True):
    """显式 y 优先；目标列无论是否提供 y 都不能成为特征。"""
    X, y = extract_target_column(X, y, target)
    if not isinstance(X, pd.DataFrame) and not issparse(X):
        X = np.asarray(X)
    if getattr(X, "ndim", None) != 2:
        raise ValueError("输入特征必须是二维数组或 DataFrame")
    if require_y and y is None:
        raise ValueError("请提供 y，或通过 target 指定数据中的目标列")
    if y is not None and (np.asarray(y).ndim != 1 or len(y) != X.shape[0]):
        raise ValueError("标签必须是一维且与特征样本等长")
    return X, y


def model_target_name(model):
    """沿 Pipeline/组合模型查找实际标签列，仅读取配置，不按数据内容猜标签。"""
    seen = set()
    while model is not None and id(model) not in seen:
        seen.add(id(model))
        for name in ("target_", "target"):
            value = getattr(model, name, None)
            if isinstance(value, str) and value:
                return value
        if getattr(model, "steps", None):
            model = model.steps[-1][1]
        else:
            model = next(
                (getattr(model, name) for name in ("base_model", "model_", "model") if getattr(model, name, None) is not None),
                None,
            )
    return None


def validate_labels(y, *, classes=(0, 1), require_both=True):
    """校验二分类标签域，不展平二维标签，也不把未知标签默认为负类。"""
    values = validate_target(y)
    observed = set(np.unique(values))
    allowed = set(classes)
    if not observed.issubset(allowed) or (require_both and observed != allowed):
        if allowed == {0, 1}:
            raise ValueError("训练标签必须同时包含 0 和 1，且 1 表示坏样本")
        raise ValueError(f"标签必须{'同时包含' if require_both else '属于'} {list(classes)}，不能包含其他标签")
    return values


def validate_sample_weight(sample_weight, n_samples):
    """样本权重按位置对齐，必须有限、非负且总和为正。"""
    if sample_weight is None:
        return None
    weights = np.asarray(sample_weight, dtype=float)
    if weights.ndim != 1 or len(weights) != n_samples:
        raise ValueError("sample_weight 必须是一维且与样本等长")
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("sample_weight 必须是有限非负数且总和大于0")
    return weights


def route_sample_weight(model, params, sample_weight):
    """显式样本权重传给最终估计器；嵌套 Pipeline 按 sklearn 参数路由约定处理。"""
    from sklearn import get_config
    from sklearn.pipeline import Pipeline

    if sample_weight is None:
        return params
    prefix = ""
    while isinstance(model, Pipeline):
        name, model = model.steps[-1]
        prefix += name + "__"
    try:
        parameters = inspect.signature(model.fit).parameters
    except (TypeError, ValueError):
        # 原生扩展不一定能提供 Python 签名；交给实际 fit 方法校验。
        parameters = None
    if parameters is not None and "sample_weight" not in parameters and not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        raise ValueError(f"最终模型 {type(model).__name__} 不支持 sample_weight，请更换模型或移除样本权重")
    if prefix and get_config().get("enable_metadata_routing", False):
        # 开启 sklearn 元数据路由时，Pipeline 按各步骤的显式请求分发顶层参数。
        prefix = ""
    params[prefix + "sample_weight"] = sample_weight
    return params


def validate_custom_loss_weights(params):
    """自定义导数不消费原生正类权重；fit和搜索共用同一校验。"""
    objective = params.get("objective", params.get("loss_function"))
    custom = callable(objective) or hasattr(objective, "calc_ders_range")
    if custom and (params.get("scale_pos_weight") not in (None, 1, "auto") or params.get("is_unbalance") or params.get("unbalance")):
        raise ValueError("自定义 loss 不使用原生 scale_pos_weight/is_unbalance；" "请通过损失参数或 sample_weight 设置类别权重")
    return custom


def take_rows(values, indices):
    """按位置切分，保留 DataFrame 类别类型、索引及稀疏矩阵。"""
    if values is None:
        return None
    if hasattr(values, "iloc"):
        return values.iloc[indices]
    return values[indices] if issparse(values) else np.asarray(values)[indices]


def split_sample_params(params, indices, n_samples):
    """仅切分已知样本参数（含 Pipeline 前缀），不按长度猜测回调或字段配置。"""
    result = dict(params)
    for name, value in result.items():
        if name.rsplit("__", 1)[-1] not in SAMPLE_PARAMETER_NAMES or value is None:
            continue
        if np.ndim(value) == 0 or len(value) != n_samples:
            raise ValueError(f"训练参数 {name} 必须与完整训练数据等长")
        if indices is not None:
            result[name] = take_rows(value, indices)
    return result


@dataclass(frozen=True)
class FeatureSchema:
    """记录字段顺序与类型；仅在显式重建样本时恢复 dtype。"""

    names: tuple
    dtypes: tuple = ()
    named: bool = True

    @classmethod
    def from_data(cls, X):
        if isinstance(X, pd.DataFrame):
            if not X.columns.is_unique:
                raise ValueError("输入特征列名不能重复")
            return cls(tuple(X.columns), tuple(X.dtypes))
        if getattr(X, "ndim", None) != 2:
            raise ValueError("输入特征必须是二维数组")
        return cls(tuple(f"feature_{i}" for i in range(X.shape[1])), named=False)

    def align(self, X, *, restore_dtypes=False):
        if isinstance(X, pd.DataFrame):
            if not X.columns.is_unique:
                raise ValueError("输入特征列名不能重复")
            if self.named:
                missing = [name for name in self.names if name not in X.columns]
                if missing:
                    raise ValueError(f"输入数据缺少训练字段: {missing}")
                X = X.loc[:, list(self.names)]
            elif X.shape[1] != len(self.names):
                raise ValueError(f"输入特征数量不匹配：训练时为{len(self.names)}，当前为{X.shape[1]}")
            if restore_dtypes and self.dtypes:
                X = X.astype(dict(zip(self.names, self.dtypes)))
            return X
        if not issparse(X):
            X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("输入特征必须是二维数组")
        if X.shape[1] != len(self.names):
            raise ValueError(f"输入特征数量不匹配：训练时为{len(self.names)}，当前为{X.shape[1]}")
        return X


def record_feature_schema(model, X):
    """记录公共字段契约，并兼容既有 sklearn 风格属性。"""
    schema = FeatureSchema.from_data(X)
    model.feature_schema_ = schema
    model.feature_names_in_ = list(schema.names)
    model.n_features_in_ = len(schema.names)
    model._feature_names_known_ = schema.named
    return schema


def align_model_features(model, X):
    """按已记录字段对齐；旧制品没有 schema 时仍使用原字段元数据。"""
    schema = getattr(model, "feature_schema_", None)
    if schema is None:
        names = getattr(model, "feature_names_in_", None)
        if names is None:
            return X
        schema = FeatureSchema(tuple(names), named=getattr(model, "_feature_names_known_", True))
    return schema.align(X)


def positive_class_index(classes, positive_class=None):
    """按真实 classes_ 查找正类；None 延续二分类第 2 个类别的约定。"""
    classes = np.asarray(classes)
    if classes.ndim != 1 or len(classes) < 2:
        raise ValueError("模型必须提供至少两个类别的 classes_")
    label = classes[1] if positive_class is None else positive_class
    matches = np.flatnonzero(classes == label)
    if len(matches) != 1:
        raise ValueError(f"模型概率列中不存在唯一正类标签: {label!r}")
    return int(matches[0])


def _probability_values(raw):
    if np.iscomplexobj(raw):
        raise ValueError("概率必须为实数")
    try:
        values = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("概率必须为数值") from exc
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("概率必须是[0, 1]范围内的有限数")
    return values


def validate_probability_matrix(proba, *, classes=None, n_samples=None):
    """校验逐样本概率矩阵并保留所有类别列，按原始浮点精度检查归一化。"""
    raw = np.asarray(proba)
    if raw.ndim != 2 or not raw.shape[1] or (n_samples is not None and raw.shape[0] != n_samples):
        raise ValueError("概率矩阵必须为每个输入样本提供一行类别概率")
    if classes is not None:
        if np.ndim(classes) != 1 or len(classes) != raw.shape[1]:
            raise ValueError("概率列数与模型类别数不一致")
        labels = pd.Index(classes)
        if not labels.is_unique or labels.hasnans:
            raise ValueError("概率列对应的类别不能重复或缺失")
    values = _probability_values(raw)
    precision = np.finfo(raw.dtype).eps if np.issubdtype(raw.dtype, np.floating) else 0.0
    if not np.allclose(values.sum(axis=1), 1.0, rtol=max(1e-6, precision), atol=1e-8):
        raise ValueError("每行概率之和必须为1")
    return values


def positive_probability(proba, classes=None, positive_class=None, *, n_samples=None):
    """提取指定正类的有限概率；二维概率须与类别数和归一化约束一致。"""
    raw = np.asarray(proba)
    if raw.ndim not in (1, 2) or raw.shape[0] == 0:
        raise ValueError("概率必须是非空的一维数组或二维概率矩阵")
    if n_samples is not None and raw.shape[0] != n_samples:
        raise ValueError("模型预测概率行数必须与输入样本数一致")
    if raw.ndim == 1:
        return _probability_values(raw)
    classes = np.asarray([0, 1] if classes is None else classes)
    values = validate_probability_matrix(raw, classes=classes)
    return values[:, positive_class_index(classes, positive_class)]


def is_model_fitted(model):
    """显式失败状态优先于遗留 coef_/classes_ 等属性。"""
    if model is None:
        return False
    if hasattr(model, "_is_fitted"):
        return bool(model._is_fitted)
    try:
        check_is_fitted(model)
        return True
    except (TypeError, ValueError, AttributeError):
        return False


class ExtraParamsMixin:
    """让通过 **kwargs 接收的配置参与 clone/get_params/set_params 往返。"""

    _extra_params_attribute = "kwargs"

    def __setstate__(self, state):
        super().__setstate__(state)
        from ._lifecycle import restore_model_defaults

        restore_model_defaults(self)

    def get_params(self, deep=True):
        params = dict(getattr(self, self._extra_params_attribute, {}))
        params.update(super().get_params(deep=False))
        if deep:
            for name, value in list(params.items()):
                if hasattr(value, "get_params") and not isinstance(value, type):
                    params.update((f"{name}__{key}", item) for key, item in value.get_params().items())
        return params

    def set_params(self, **params):
        explicit = set(self._get_param_names())
        extra = dict(getattr(self, self._extra_params_attribute, {}))
        nested = {}
        for name, value in params.items():
            root, separator, child = name.partition("__")
            if separator:
                nested.setdefault(root, {})[child] = value
            elif name in explicit:
                setattr(self, name, value)
                if name in extra:
                    extra[name] = value
            else:
                extra[name] = value
                if hasattr(self, name):
                    setattr(self, name, value)
        setattr(self, self._extra_params_attribute, extra)
        for name, values in nested.items():
            obj = self.get_params(deep=False).get(name)
            if not hasattr(obj, "set_params"):
                raise ValueError(f"参数 {name!r} 不支持嵌套参数设置")
            obj.set_params(**values)
        return self


class InferenceExportMixin(ModelWorkflowMixin):
    """显式导出不携带 tuner 和训练记录的推理对象，不改变当前实例。"""

    def __setstate__(self, state):
        super().__setstate__(state)
        from ._lifecycle import restore_model_defaults

        restore_model_defaults(self)


def inference_copy(model):
    """只复制需要剥离训练信息的包装器，保持 Pipeline 顺序、共享引用及环状引用。"""
    from sklearn.pipeline import Pipeline

    memo = {}

    def without_training_state(model):
        if id(model) in memo:
            return memo[id(model)]
        slim = copy.copy(model)
        slim.__dict__ = dict(model.__dict__)
        memo[id(model)] = slim
        if isinstance(model, Pipeline):
            slim.steps = [(name, without_training_state(step) if isinstance(step, (Pipeline, ModelWorkflowMixin)) else step) for name, step in model.steps]
            return slim
        for name in ("training_history_", "training_summary_", "_eval_train_indices_", "_eval_val_indices_", "eval_results_", "eval_names_", "native_params_", "optimizer_", "loss_fn_", "train_mask_", "val_mask_", "train_proba_"):
            slim.__dict__.pop(name, None)
        if "_evals_result" in slim.__dict__:
            slim._evals_result = {}
        strip = getattr(slim, "_strip_inference_training_state", None)
        if callable(strip):
            strip()
        if hasattr(slim, "tuner"):
            slim.tuner = None
        # 内置概率评分卡也有训练记录，不能让它把训练数组带回推理制品。
        for name in (
            "scorecard_",
            "score_transformer_",
            "transformer_",
            "model_",
            "model",
            "calibrator",
            "calibrator_",
            "base_model",
            "lr_model_",
            "lr_model",
        ):
            child = slim.__dict__.get(name)
            if isinstance(child, (ModelWorkflowMixin, Pipeline)) or type(child).__module__.startswith("hscredit.core.models"):
                setattr(slim, name, without_training_state(child))
        return slim

    return without_training_state(model)
