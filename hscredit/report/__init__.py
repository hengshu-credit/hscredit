"""报告模块.

提供专业的模型报告生成功能。

子模块:
- feature_analyzer: 特征分箱统计与自动分析
- rule_analysis: 规则集与多标签规则分析
- swap_analysis: 规则置换风险分析
- overdue_estimator: 逾期数据预估
"""

from ..excel import ExcelWriter, dataframe2excel
from .result import ReportResult, ReportSectionResult, ReportGenerationError
from .feature_analyzer import (
    auto_feature_analysis,
    feature_binning_summary,
    feature_group_binning_summary,
    feature_bin_stats,
    feature_bin_stats_2d,
    feature_efficiency_analysis,
)
from .rule_analysis import ruleset_analysis, multi_label_rule_analysis, rule_swap_analysis
from .rule_strategy import (
    rule_group_compare,
    rule_group_hit_table,
    rule_report_table,
    rule_target_analysis,
    rule_target_table,
    swap_out_report,
)
from .swap_analysis import (
    ReferenceDataProvider,
    SwapAnalyzer,
    SwapAnalysisResult,
    SwapRiskConfig,
    create_swap_dataset,
    create_swap_dataset_from_rules,
    swap_analysis,
    SwapType,
)

from .overdue_predictor import OverduePredictor, overdue_prediction_report
from .model_report import ModelReport, QuickModelReport, auto_model_report, compare_models
from .graph_model_report import GraphModelReport, GraphRegressionReport
from .selection_report import selection_report, save_selection_report, load_selection_report
from .mining import (
    SingleFeatureRuleMiner,
    MultiFeatureRuleMiner,
    MultiLabelRuleMiner,
    TreeRuleExtractor,
    MultiwayTreeExtractor,
    RuleMetrics,
    calculate_rule_metrics,
)

try:
    from .population_drift import population_drift
except ImportError:
    population_drift = None

__all__ = [
    "ExcelWriter",
    "ReportResult",
    "ReportSectionResult",
    "ReportGenerationError",
    "selection_report",
    "save_selection_report",
    "load_selection_report",
    "dataframe2excel",
    "feature_bin_stats",
    "feature_bin_stats_2d",
    "feature_binning_summary",
    "feature_group_binning_summary",
    "feature_efficiency_analysis",
    "auto_feature_analysis",
    "ruleset_analysis",
    "multi_label_rule_analysis",
    "rule_swap_analysis",
    "rule_report_table",
    "rule_target_analysis",
    "rule_target_table",
    "rule_group_hit_table",
    "rule_group_compare",
    "swap_out_report",
    # swap分析
    "ReferenceDataProvider",
    "SwapAnalyzer",
    "SwapAnalysisResult",
    "SwapRiskConfig",
    "create_swap_dataset",
    "create_swap_dataset_from_rules",
    "swap_analysis",
    "SwapType",
    # 逾期预测
    "OverduePredictor",
    "overdue_prediction_report",
    # 规则挖掘（迁移自 core.rules.mining）
    "SingleFeatureRuleMiner",
    "MultiFeatureRuleMiner",
    "MultiLabelRuleMiner",
    "TreeRuleExtractor",
    "MultiwayTreeExtractor",
    "RuleMetrics",
    "calculate_rule_metrics",
    # 模型报告
    "ModelReport",
    "GraphModelReport",
    "GraphRegressionReport",
    "QuickModelReport",
    "auto_model_report",
    "compare_models",
    "population_drift",
]
