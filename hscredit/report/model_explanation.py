"""模型报告中的结构化解释构建与序列化。"""

import warnings
from typing import Any, Dict

import pandas as pd

from ..core.models.explainability import ModelExplainer
from ..exceptions import ValidationError

DEFAULT_EXPLAIN_CONFIG = {
    "enabled": False,
    "scope": "full",
    "data": None,
    "dataset": None,
    "background_data": None,
    "target_class": 1,
    "model_output": "probability",
    "algorithm": "auto",
    "max_samples": 500,
    "max_background": 200,
    "max_evals": None,
    "representative_count": 6,
    "stability_mode": "sample",
    "n_bootstrap": 100,
    "top_k": 10,
    "random_state": 42,
    "risk_direction": "higher_output_higher_risk",
    "on_explain_error": "raise",
    "X_train": None,
    "y_train": None,
    "X_validation": None,
}


class _ReportModelExplainer(ModelExplainer):
    """复用报告的原生重要性，自动回退时解释报告实际使用的标量输出。"""

    def __init__(self, model, *, predict, native_importance, **kwargs):
        super().__init__(model, **kwargs)
        self._report_predict = predict
        self._report_native_importance = native_importance

    def _resolve_target_class(self):
        if self._report_predict is None:
            return super()._resolve_target_class()
        if self.model_output != "probability":
            return None, None
        label = 1 if self.target_class is None else self.target_class
        if label not in (0, 1):
            raise ValidationError("二分类报告的 SHAP 目标类别须为 0 或 1")
        return label, label

    def _predict_selected(self, frame, class_index):
        if self._report_predict is None:
            return super()._predict_selected(frame, class_index)
        values = self._report_predict(frame)
        return 1 - values if class_index == 0 else values

    def _native_importance(self, names):
        if self._report_native_importance is None:
            return super()._native_importance(names)
        return self._report_native_importance.reindex(names)


def normalize_explain_config(config=None):
    """合并并校验显式解释配置。"""
    merged = dict(DEFAULT_EXPLAIN_CONFIG)
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError("explain_config 必须是字典或 None")
        unknown = set(config) - set(merged)
        if unknown:
            raise ValueError(f"explain_config 包含未知配置: {sorted(unknown)}")
        merged.update(config)
    if merged["on_explain_error"] not in {"raise", "warn", "ignore"}:
        raise ValueError("on_explain_error 必须是 raise、warn 或 ignore")
    if merged["scope"] not in {"full", "importance"}:
        raise ValueError("scope 必须是 full 或 importance")
    return merged


def build_model_explanation(model, config: Dict[str, Any], *, report_predict=None, native_importance=None) -> Dict[str, Any]:
    """按已校验配置生成报告所需的全部解释表。"""
    try:
        explainer = _ReportModelExplainer(
            model,
            predict=report_predict,
            native_importance=native_importance,
            background_data=config["background_data"],
            target_class=config["target_class"],
            model_output=config["model_output"],
            algorithm=config["algorithm"],
            random_state=config["random_state"],
            max_background=config["max_background"],
        )
        result = explainer.explain(config["data"], max_samples=config["max_samples"], max_evals=config["max_evals"])
        if config["scope"] == "importance":
            return {
                "元信息": {**dict(result.metadata), "背景数据": dict(result.background_summary)},
                "全局解释": explainer.get_global_report(result),
                "解释结果": result,
                "解释器": explainer,
            }
        representatives = explainer.select_representative_samples(result).head(config["representative_count"])
        return {
            "元信息": {
                **dict(result.metadata),
                "背景数据": dict(result.background_summary),
                "数据指纹": result.dataset_fingerprint,
            },
            "全局解释": explainer.get_global_report(result),
            "相关性": explainer.get_correlation_report(result, kind="shap_shap"),
            "特征聚类": explainer.get_feature_clusters(result),
            "交互": explainer.get_feature_interactions(result=result),
            "稳定性": explainer.get_stability_report(
                result,
                mode=config["stability_mode"],
                X_train=config["X_train"],
                y_train=config["y_train"],
                X_validation=config["X_validation"],
                n_bootstrap=config["n_bootstrap"],
                top_k=config["top_k"],
                random_state=config["random_state"],
            ),
            "代表样本": representatives,
            "样本解释": {sample_id: explainer.get_sample_report(result, sample_id=sample_id) for sample_id in representatives["样本索引"]},
            "原因码": explainer.get_reason_codes(result, risk_direction=config["risk_direction"]),
            "解释结果": result,
            "解释器": explainer,
        }
    except Exception as exc:
        if config["on_explain_error"] in ("warn", "ignore"):
            if config["on_explain_error"] == "warn":
                warnings.warn(f"生成模型解释失败：{exc}", UserWarning, stacklevel=2)
            return {"失败原因": str(exc)}
        raise RuntimeError(f"生成模型解释失败: {exc}") from exc


def explanation_to_dict(explanation: Dict[str, Any]) -> Dict[str, Any]:
    """把解释节点转换为可序列化字典。"""
    serialized = {}
    for key, value in explanation.items():
        if key in {"解释结果", "解释器"}:
            continue
        if isinstance(value, pd.DataFrame):
            serialized[key] = value.to_dict(orient="records")
        elif isinstance(value, dict) and key == "样本解释":
            serialized[key] = {str(sample): table.to_dict(orient="records") for sample, table in value.items()}
        else:
            serialized[key] = value
    return serialized
