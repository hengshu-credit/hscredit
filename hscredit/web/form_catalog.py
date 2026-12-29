"""按请求模型生成业务表单目录，界面与执行器共用默认值、可选项和边界。"""

from functools import lru_cache

from hscredit.core.binning import OptimalBinning

JOB_FEATURE_LIMIT = 200
BINNING = ("method", "min_n_bins", "max_n_bins", "min_bin_size")
DIMENSIONS = ("date", "group", "freq", "amount")
STRATEGY = (*DIMENSIONS, *BINNING, "sample_key")
TREE = (*STRATEGY, "tree_depth", "tree_min_samples")
FORMS = {
    "binning": BINNING,
    "legacy_strategy": (*BINNING, "mining", "min_lift", "min_samples", "top_n"),
    "explore": ("bins", "freq"),
    "interaction": ("bins", "freq"),
    "holdout": ("use_holdout", "test_size"),
    "single": STRATEGY,
    "pair": STRATEGY,
    "ruleset": STRATEGY,
    "binary": (*TREE, "random_state"),
    "multiway": TREE,
    "model": ("features", "sample_key", "selector", "cv", "threshold", "search", "scorecard", *BINNING, *DIMENSIONS, "explain", "selector_threshold", "n_iter", "search_spaces", "base_score", "pdo", "random_state"),
    "third_party": ("date", "amount", "freq", *BINNING, "pictures", "corr", "dropna", "margins", "long_format"),
}
FIELDS = {
    "bins": ("分布格数", "数值分布的默认格数，单独配置的字段优先使用字段设置"),
    "use_holdout": ("留出测试集", "从主样本中划出独立测试集，关闭时使用训练样本评估"),
    "test_size": ("留出比例", "分配给留出测试集的样本比例"),
    "mining": ("挖掘规则", "生成分箱报告后继续挖掘单变量规则"),
    "min_lift": ("最低提升度", "仅保留达到此提升度的规则"),
    "min_samples": ("规则最少样本", "规则至少命中的样本数"),
    "top_n": ("最多规则数", "保留排名靠前的规则数量"),
    "method": ("分箱方法", "在拟合样本上确定数值特征的分箱边界"),
    "min_n_bins": ("最少分箱数", "一维分箱允许的最少箱数。设为 1 时，低变异字段可只保留一个箱"),
    "max_n_bins": ("最多分箱数", "限制单个数值字段的分箱粒度"),
    "min_bin_size": ("每箱最少样本", "小于 1 时按样本比例计算，例如 0.05 表示 5%。从 1 起按样本数计算"),
    "date": ("时间字段", "按期查看分布和稳定性"),
    "group": ("分组字段", "按渠道等业务分组查看表现"),
    "amount": ("金额字段", "增加金额口径报告"),
    "freq": ("时间频率", "按 pandas 日期频率统计。可选择常用周期，或输入 2W、15D、W-MON 等频率并按回车。"),
    "tree_depth": ("最大树深", "限制自动分裂深度"),
    "tree_min_samples": ("叶节点最少样本", "控制叶节点覆盖量"),
    "random_state": ("随机种子", "用于留出集、交叉验证与模型初始化"),
    "sample_key": ("样本隔离字段", "可选客户或订单编号。外部样本不得重复，模型内部留出和验证按该字段分组"),
    "features": ("字段选择", "默认不勾选直接用于定义标签的字段，仍可手动勾选"),
    "selector": ("特征选择", "分批 IV 在训练样本上按原始字段预筛，普通 IV 和缺失率筛选在各训练折内执行"),
    "cv": ("CV 交叉验证", "在训练样本内按折验证，按平均 AUC 选优"),
    "threshold": ("分类阈值", "用于预测明细、混淆矩阵和服务的分类结果"),
    "search": ("超参数搜索", "使用 ModelTuner 搜索候选值"),
    "scorecard": ("概率转评分", "导出的模型同时支持 predict_score"),
    "explain": ("SHAP 与变量交互", "解释最多 200 个训练样本"),
    "selector_threshold": ("筛选阈值", "IV 下限或允许的缺失率上限"),
    "n_iter": ("搜索次数", "限制每个模型的候选参数组合数"),
    "search_spaces": ("搜索空间", "按模型指定候选值，空对象使用推荐空间"),
    "base_score": ("基准分", "概率评分转换的基准分"),
    "pdo": ("赔率翻倍分差 PDO", "每次赔率翻倍对应的分数变化"),
    "pictures": ("报告图表", "可多选，清空后不生成所列图表"),
    "corr": ("特征相关性", "展示相关系数"),
    "dropna": ("剔除特征缺失", "逐个特征分析时，仅剔除当前特征缺失的样本"),
    "margins": ("分箱合计行", "在分箱表末尾显示合计"),
    "long_format": ("长表输出", "开启后各标签按行排列，关闭时多标签的统计结果按列展开"),
}

METHOD_NAMES = {"quantile": "等频", "uniform": "等距", "tree": "决策树", "chi": "卡方", "mdlp": "MDLP", "best_iv": "最优 IV", "best_ks": "最优 KS", "best_lift": "最优 LIFT", "or_tools": "运筹优化", "cp_sat": "约束规划", "cart": "CART 决策树", "kmeans": "K 均值聚类", "monotonic": "单调分箱", "genetic": "遗传算法", "smooth": "平滑分箱", "kernel_density": "核密度", "target_bad_rate": "目标坏样本率"}
MODEL_PARAMETERS = {
    "max_epochs": {"label": "最大训练轮数", "description": "遍历训练数据的最大轮数"},
    "batch_size": {"label": "批量大小", "description": "每次参数更新使用的样本数"},
    "num_leaves": {"label": "最大叶节点数", "description": "限制每棵树的叶节点数量"},
    "iterations": {"label": "提升迭代次数", "description": "提升算法的最大迭代次数"},
    "depth": {"label": "树深度", "description": "限制每棵提升树的分裂层数"},
    "device": {"label": "计算设备", "description": "模型训练和推理使用的设备"},
    "kernel": {"label": "核函数", "description": "支持向量机的核函数"},
    "method": {"label": "校准方法", "description": "将原始概率映射为校准概率的方法"},
    "calib_ratio": {"label": "校准样本比例", "description": "训练数据中用于概率校准的比例"},
    "pdo": {"label": "分数翻倍间隔 PDO", "description": "赔率翻倍对应的评分变化"},
    "base_score": {"label": "基准分", "description": "评分刻度的基准分"},
    "min_lift": {"label": "最小 LIFT", "description": "仅保留达到该提升度的规则"},
    "top_n": {"label": "最多规则数", "description": "最多保留的规则数量"},
    "C": {"label": "正则化强度 C", "description": "数值越小，正则化约束越强"},
    "max_iter": {"label": "最大迭代次数", "description": "限制优化器迭代次数"},
    "n_estimators": {"label": "树的数量", "description": "控制参与集成的估计器数量"},
    "max_depth": {"label": "树的最大深度", "description": "限制单棵树的分裂层数"},
    "min_samples_leaf": {"label": "叶节点最少样本", "description": "叶节点至少覆盖的样本数"},
    "learning_rate": {"label": "学习率", "description": "每次更新使用的步长"},
}
MODEL_DESCRIPTIONS = {
    "LogisticRegression": "用特征的线性组合估计坏样本概率，回归系数可用于解释变量影响。",
    "RandomForest": "在不同样本和特征子集上训练多棵决策树，综合各树的预测概率。",
    "ExtraTrees": "通过随机选取分裂阈值构建多棵决策树并汇总预测。",
    "GradientBoosting": "逐轮拟合决策树，修正前面各轮的预测误差。",
    "DecisionTreeClassifier": "按特征条件递归划分样本，使用叶节点的类别分布预测。",
    "SVM": "通过核函数学习分类边界，并输出类别概率。",
    "XGBoost": "使用带正则化的梯度提升树拟合特征间的非线性关系。",
    "LightGBM": "采用直方图分箱和按叶生长的梯度提升树。",
    "CatBoost": "使用提升树学习非线性关系，原生支持类别特征。",
    "NGBoost": "利用自然梯度提升估计预测分布。",
    "ResNet": "使用带残差连接的神经网络学习表格特征。",
    "FTTransformer": "将特征编码为向量，通过注意力机制学习特征交互。",
    "TabM": "使用共享网络的多个预测成员对表格数据进行集成预测。",
    "TabNet": "使用逐步注意力机制选择用于每一步预测的特征。",
    "TabPFN": "使用预训练表格模型，根据训练样本进行上下文预测。",
    "ScoreCard": "将分箱后的 WOE 与回归系数组合为评分卡。",
    "RoundScoreCard": "按设定精度对分箱分值取整，生成整数评分卡。",
    "ProbabilityScoreCard": "将基础模型输出的坏样本概率映射为评分。",
    "ProbabilityCalibrator": "在校准样本上调整基础模型输出的预测概率。",
    "RulesClassifier": "挖掘并组合风险规则，根据命中情况进行分类。",
}
MODEL_GROUPS = {"classical": "经典模型", "boosting": "提升模型", "net": "神经网络", "scorecard": "评分卡", "rules": "规则模型", "calibration": "概率校准"}
FREQUENCIES = {"D": "日", "W": "周", "M": "月", "Q": "季度", "Y": "年", "B": "工作日", "MS": "月初", "QS": "季初", "YS": "年初", "h": "小时", "min": "分钟", "s": "秒"}
CHOICES = {"freq": {key: f"{label}（{key}）" for key, label in FREQUENCIES.items()}, "selector": {"none": "不筛选", "iv": "IV 信息量筛选", "iv_batch": "分批 IV 预筛（单模型直接训练）", "null": "缺失率筛选"}, "pictures": {"bin": "分箱图", "ks": "KS 曲线", "hist": "分布直方图"}}


@lru_cache(maxsize=1)
def form_catalog(request_class):
    schema = request_class.model_json_schema() if hasattr(request_class, "model_json_schema") else request_class.schema()
    defaults = request_class(kind="model", dataset_id="catalog")
    fields = {}
    for key, (label, description) in FIELDS.items():
        prop = schema["properties"][key]
        # Pydantic 2 用 anyOf 描述可空类型，折数等约束位于非空分支。
        non_null = [branch for branch in prop.get("anyOf", ()) if branch.get("type") != "null"]
        if len(non_null) == 1:
            prop = non_null[0]
        item = dict(key=key, label=label, description=description, default=getattr(defaults, key))
        if prop.get("type") == "integer":
            item["integer"] = True
        for attr, output in [("minimum", "min"), ("maximum", "max"), ("maxItems", "limit")]:
            if attr in prop:
                item[output] = prop[attr]
        if key == "features":
            # 兼容旧版非工作流任务。工作台按任务类型单独指定字段选择范围。
            item["limit"] = JOB_FEATURE_LIMIT
            item["workflow_limit"] = None
        # 步长只影响控件增减，不能收窄接口接受的开区间。
        for attr, bound, exclusive in [("exclusiveMinimum", "min", "exclusiveMin"), ("exclusiveMaximum", "max", "exclusiveMax")]:
            if attr in prop:
                item[bound] = item[exclusive] = prop[attr]
        if key == "method":
            item["choices"] = [dict(value=v, label=f"{METHOD_NAMES.get(v, v)}（{v}）") for v in OptimalBinning.VALID_METHODS]
        if key in CHOICES:
            labels = CHOICES[key]
            values = prop.get("items", prop).get("enum", labels)
            item["choices"] = [dict(value=v, label=labels.get(v, v)) for v in values]
        fields[key] = item
    return {"fields": fields, "forms": FORMS, "defaults": {k: getattr(defaults, k) for k in ("rule_logic", "rule_name", "test_size", "models")}}
