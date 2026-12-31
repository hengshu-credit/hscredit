"""画布节点的业务说明和最小调用示例，供节点属性及离线手册共用。"""

# 独立节点分别说明适用场景、接线时需要做的选择，以及对应的 Python 调用。
_BASIC = {
    "graph_dataset": ("读取已登记的图快照。", "选择图数据资产，也可以在数据管理导入图 JSON。", "graph = sources.read_snapshot(workspace, asset['id'], asset['revision'], source='graph_dataset')"),
    "temporal_graph": (
        "将订单表转为带时间权重的样本图或用户图，支持分类与回归。",
        "放款时间须早于全局快照。每笔仅接收早于其放款时间及回溯时点的历史消息，权重为时间间隔的倒数。" "留空用户字段时逐订单预测。选择用户字段时，每人一图，取最后一笔可见订单的标签，按目标订单时间连接用户。" "依次连接「图目标划分」→ GCN →「图模型报告」。",
        "graph = flow.temporal_graph(data, features=['age_year'], target='坏样本',\n" "                            time_col='授信时间', user_col='用户编码', freq='D')",
    ),
    "split_graph": ("按监督目标固定划分训练、验证和测试集。", "时序图按目标时间先后留出，同一时点归入同一分区，保留历史消息边。普通图直推模式保留母图，归纳模式按独立图重排拓扑，数据自带掩码优先。", "parts = flow.split_graph(graph, validation_ratio=0.2, test_ratio=0.2, seed=42)"),
    "graph_search": (
        "在同一验证集比较图模型超参数。",
        "接到图学习器的 tuning 端口。网格搜索最多 64 组。Optuna 可从列表或 int、float 区间采样，默认 20 次，最多 64 次。" "自动选模默认分类用 log_loss，回归用 rmse。误差、log_loss 和 brier 越小越好，其他指标越大越好。auc、ks 适用于二分类。",
        "search = flow.graph_search(search_method='optuna', n_trials=12, metric='brier',\n" "    candidates={'hidden_dim': [16, 32], 'learning_rate': {'type': 'float', 'low': 0.001, 'high': 0.02, 'log': True}})",
    ),
    "train_graph": ("拟合指定的 PyG 学习器。", "连接图划分和可选搜索配置。模型参数可设置 loss、residual 和 normalization。", "trained = flow.train_graph(parts, learner='GraphSAGE', params={'max_epochs': 12}, tuning=search)"),
    "graph_report": ("对比各分区的图模型预测表现。", "分类查看 KS、AUC、分箱和误判，回归查看连续值误差和等频分箱。时序图包含构图摘要，开启样本记录后还可下载按目标订单对齐的预测明细。", "result = flow.graph_report(trained, directory=output, name='model', bins=5, with_plots=True)"),
    "exploration_report": ("汇总字段概况、分布与交叉统计。", "连接数据，可先定义标签，再选一至三个探索字段。", "result = flow.exploration_report(labeled_data, directory=output, name='explore', features=['age_year'])"),
    "feature_batch_report": ("每份数据和每个客群分别分析，在同一工作簿中分别成页。", "同一分析样本锚点可接多张带分类标签的数据表。设置客群字段可逐组独立分箱。", "result = flow.feature_batch_report(train, test, directory=output, name='features', features=['age_year'])"),
    "comparison_report": ("对已拟合制品和树规则在多份样本上逐标签评估。", "评估对象和评估样本分别使用一个可多接的锚点。各表沿用自己的标签定义，有效样本数逐标签计算。", "result = flow.comparison_report(classifier, train, test, directory=output, name='comparison')"),
    "mine_tree_rules": ("手工调整二叉树或多叉树，在训练样本筛选有效叶规则。", "全部叶规则可接跨样本评估；有效规则按训练命中数和 LIFT 筛选，接规则集策略即可发布。", "rules = flow.mine_tree_rules(samples, mode='binary', min_lift=1.0)"),
    "pandas_frame": (
        "将已登记的 DataFrame 或上传表格作为流程起点。",
        "在取数面板选定数据集及版本。多来源流程分别保存各自的快照。",
        "source_data = sources.read_snapshot(workspace, asset['id'], asset['revision'])",
    ),
    "load_pickle": (
        "读取可信的本地 Pickle，并将表格登记为可重放快照。",
        "在取数面板选择文件并确认来源。回放默认读快照。刷新来源时使用原文件或 HSCREDIT_FLOW_FILE。",
        "source_data = sources.read_snapshot(workspace, asset['id'], asset['revision'], source='load_pickle',\n                                    acquisition={'filename': 'loans.pkl'})",
    ),
    "load_datasets": (
        "用内置数据集建立训练或演示流程。",
        "builtin 决定刷新时读取的数据集。登记后使用同一快照版本验证模型。",
        "source_data = sources.load_datasets('hscredit_dataset')",
    ),
    "download_table": (
        "下载 HTTP(S) 表格并登记快照，适用于按文件发布的渠道数据。",
        "配置 GET 或 POST、请求头和请求体。下载后可用本机 Python 或 Bash 将原始文件转换为 CSV、Excel 或 Parquet，再按输出文件读取。脚本的前两个参数是输入和输出路径。",
        "source_data = sources.read_snapshot(workspace, asset['id'], asset['revision'], source='download_table')",
    ),
    "query_database": (
        "执行 SQL 或 NoSQL 只读查询，将文档、键值或图查询结果作为表格传给下游节点。",
        "先在右栏测试连接再取数。快照可离线回放。重新查询时从 HSCREDIT_FLOW_DB_CONNECTION 读取连接配置。",
        "source_data = sources.read_snapshot(workspace, asset['id'], asset['revision'], source='query_database',\n                                    acquisition={'sql': 'SELECT age_year, loan_amt FROM loans'})",
    ),
    "concat_frames": (
        "按行追加两张表，左表记录排在右表之前。",
        "join='inner' 取共同列，'outer' 保留两侧全部字段并补空值。检查两个输入是否包含相同记录。",
        "stacked_data = flow.concat_frames(left=train, right=test, join='inner')",
    ),
    "merge_frames": (
        "按业务键横向补充字段，适用于主表关联客户属性。",
        "同名键用 on，异名键成对设置 left_on 和 right_on。右表一键多行会扩展结果行数。",
        "attributes = data[['用户编码', 'age_year']].drop_duplicates('用户编码')\njoined_data = flow.merge_frames(data[['用户编码', 'loan_amt']], attributes, on=['用户编码'], how='left')",
    ),
    "label_definition": (
        "在每份输入表上生成分类或回归主标签，也可以单独输出可复用的标签规则。",
        "分类可用已有二元字段、原生 Python 标签字典或逾期口径。回归选择连续目标。将规则输出接到下游 labels，或从同编号数据端口取得带标签的数据表。",
        "label_rules = flow.label_definition(overdue=['MOB6'], dpds=[30])\nlabeled_data = flow.label_definition(data, **label_rules)",
    ),
    "define_labels": (
        "在旧流程中为数据表或独立的训练与评估分区应用同一标签。",
        "传入一张表时返回带标签的数据。传入两张表时按共同候选字段组成样本。新画布使用标签定义节点。",
        "labeled_data = flow.define_labels(data, overdue=['MOB6'], dpds=[30])",
    ),
    "field_set": (
        "规定哪些列用于训练，以及哪些列随样本保留用于报告。",
        "keep 按指定顺序保留候选字段，exclude 剔除指定字段。日期、分组、金额和标签来源默认排除出候选特征。train_roles 可显式加入选定报告维度。",
        "model_data = flow.field_set(labeled_data, mode='keep', fields=['age_year', 'loan_amt'], date='授信时间')",
    ),
    "derive_feature": (
        "按表达式给每张输入表增加一列，保留既有标签与字段角色。",
        "field_name 使用新的字段名，expression 使用当前输入表已有列。多个输入分支各自求值。",
        "derived_data = flow.derive_feature(data, field_name='金额平方', expression='loan_amt * loan_amt')",
    ),
    "read_source": (
        "旧流程从任务快照选择目标和特征，构造拆分节点所需的建模数据。",
        "排除目标列及其衍生来源。positive_label 设置坏样本取值。新流程用取数、标签定义和字段集筛选表达这三步。",
        "model_source = flow.read_source(workspace, asset['id'], asset['revision'], target='坏样本', features=['age_year'])",
    ),
    "pair_samples": (
        "旧流程将两份已有分区按同一二分类目标组合为建模样本。",
        "训练表与评估表均需包含指定特征及目标。用独立数据验证泛化表现。",
        "paired = flow.pair_samples(train, test, target='坏样本', features=['age_year'])",
    ),
    "split_samples": (
        "按旧版 Source 中的分类目标执行随机分层留出或时间外验证。",
        "随机方式设置 test_ratio 和 seed。OOT 方式设置 time_col 和 cutoff。train、test 输出可单独接到下游。",
        "samples = flow.split_samples(model_source, test_ratio=0.25, seed=42)",
    ),
    "apply_selection": (
        "将训练时学到的筛选结果应用到另一张表。",
        "将上游 fitted 输出接入同名端口，再将待转换分区接到 data。结果包含原有标签和报告上下文。",
        "filtered_test = selection.apply_selection(selected.fitted, test)",
    ),
    "configure_search": (
        "为模型声明候选参数空间和选模指标，接入模型后才开始搜索。",
        "cv 为折数，设为 None 时按 validation_fraction 在训练分区内留出。键名须属于接入模型的构造参数。",
        "search = flow.configure_search(search_space={'C': [0.1, 1.0]}, sampler='grid', cv=3)\nclassifier = flow.train_model(samples, model='logistic', tuning=search)",
    ),
    "mine_rules": (
        "在训练样本中按单特征分箱生成候选规则，并按提升度与覆盖样本量筛选。",
        "min_lift 限定最低提升度，min_samples 限定命中样本量，top_n 限定候选数。没有规则时检查阈值和输入分布。",
        "mined_rules = flow.mine_rules(samples, min_lift=1.0, min_samples=10, top_n=5)",
    ),
    "define_rule": (
        "用已有输入特征编写一条可评估、可组合的业务规则。",
        "expression 返回逐行命中结果。规则只能引用当前样本的候选字段。输出可接规则集策略。",
        "business_rule = flow.define_rule(samples, name='年轻客户', expression='age_year < 25')",
    ),
    "combine_rules": (
        "把同一份样本上的候选规则组合成可预测的策略。",
        "将多个规则来源依次接到同一候选规则组端口，logic='or' 表示任一命中，'and' 表示同时命中。各组须共享同一个样本划分。",
        "strategy = flow.combine_rules(business_rule, logic='or', name='年龄策略')",
    ),
    "evaluate_report": (
        "分别统计分类模型或规则策略在训练集和评估集上的表现。",
        "一个制品可追加多份带标签的评估表。模型按相同标签口径生成原生报告，策略按样本在同一工作簿输出置换报告，并保留预测 CSV。",
        "evaluation = flow.evaluate_report(classifier, output, 'classification', bins=5)",
    ),
    "regression_report": (
        "评估连续目标预测误差，按已配置的时间或分组维度拆解结果。",
        "同一追加评估样本端口可接多份带连续目标的表。metrics 选择 MAE、MSE、RMSE 或 R²。",
        "evaluation = flow.regression_report(regressor, output, 'regression', metrics=['MAE', 'RMSE'])",
    ),
    "null_filter": (
        "旧版流水线在训练分区拟合缺失率筛选。",
        "threshold 控制缺失率上限。该节点把步骤加入流水线，下游模型拟合时执行。",
        "filtered_samples = flow.null_filter(samples, threshold=0.9)",
    ),
    "iv_filter": (
        "旧版流水线按单变量信息价值筛选分类特征。",
        "在训练分区计算 IV，threshold 控制保留门槛。新流程可用 IVSelector 的 fitted 端口单独复用。",
        "filtered_samples = flow.iv_filter(samples, threshold=0.02)",
    ),
    "woe_encode": (
        "旧版流水线将类别或箱编号映射为证据权重。",
        "regularization 对低频类别做平滑，转换规则随下游训练模型保存。",
        "encoded_samples = flow.woe_encode(samples, regularization=1.0)",
    ),
}

_SPLIT = {
    "random": ("随机打乱并按比例划分记录。", "用 seed 复现实验。同一客户的多条记录如需一起分配，可改用分组拆分。", "seed=42"),
    "stratified": ("按指定分层字段划分，尽量维持各分区的类别比例。", "stratify 可以直接选择标签定义产生的列。每层样本数应足以分入各分区。", "stratify='坏样本'"),
    "time": (
        "按时间先后分配训练与后续验证样本。",
        "按比例时可用 gap 留出行间隔。按边界时设置 time_mode='cutoff' 及相邻分区的 cutoffs。",
        "time_col='授信时间'",
    ),
    "group": (
        "把同一个客户或业务组的记录分配到同一分区。",
        "group_col 选择稳定的组标识，比例控制组的分配。各组大小不同会影响最终行数比例。",
        "group_col='用户编码', seed=42",
    ),
    "oot": (
        "用时间外窗口检验模型在后续时期的表现。",
        "oot_start 是评估窗口起点，oot_end 可限定终点。需要两个分区及可解析的日期。",
        "time_col='授信时间', oot_start=cutoff",
    ),
    "condition": ("按分区顺序逐条匹配条件，将余下记录交给最后一份。", "前面分区的 condition 使用 AND/OR 条件树。最后一个分区承接剩余记录。", ""),
}

_SELECT = {
    "TypeSelector": ("按 pandas 数据类型选择候选字段。", {"dtype_include": "number"}),
    "RegexSelector": ("用正则表达式匹配列名。invert 可反转匹配结果。", {"pattern": "^(age_|loan_)"}),
    "NullSelector": ("删除缺失率达到阈值的字段。", {"threshold": 0.9}),
    "ModeSelector": ("删除单一取值占比达到阈值的字段。dropna 决定是否排除缺失值计算占比。", {"threshold": 0.98}),
    "CardinalitySelector": ("限制类别字段的不同取值数，控制高基数类别进入模型。", {"threshold": 30}),
    "VarianceSelector": ("保留训练方差高于阈值的特征。阈值为零可去掉常量。", {"threshold": 0.0}),
    "CorrSelector": ("在相关字段中按优先指标保留代表列，限制重复信息。", {"threshold": 0.8, "method": "spearman"}),
    "VIFSelector": ("按方差膨胀因子迭代剔除共线字段，max_iter 限制迭代次数。", {"threshold": 5.0}),
    "IVSelector": ("按单变量信息价值衡量分类区分度，threshold 设置保留门槛。", {"threshold": 0.02}),
    "KSSelector": ("计算好坏样本经验分布的最大距离，筛除区分度不足的变量。", {"threshold": 0.05}),
    "LiftSelector": ("衡量头部样本相对总体的目标改善程度，ratio 控制头部覆盖范围。", {"ratio": 0.1, "direction": "auto"}),
    "PSISelector": ("比较拟合数据和对照集的字段分布，以 PSI 筛除漂移明显的字段。", {"threshold": 0.25}),
    "FeatureImportanceSelector": ("拟合基础估计器并按训练得到的重要性筛选。", {"estimator": "random_forest"}),
    "NullImportanceSelector": ("打乱标签反复估计随机重要性，再与真实标签下的重要性比较。", {"n_runs": 3, "cv": 3}),
    "RFESelector": ("用基础估计器逐轮消除低重要性字段，直至达到目标数量。", {"n_features_to_select": 1}),
    "SequentialFeatureSelector": (
        "按交叉验证得分逐步加入或删除变量。",
        {"direction": "forward", "n_features_to_select": 1, "cv": 3},
    ),
    "StepwiseSelector": ("在逐步回归中用信息准则评价变量的加入或剔除。", {"direction": "both", "criterion": "aic"}),
    "BorutaSelector": ("将原变量与随机影子变量的重要性比较，识别稳定有用的特征。", {"max_iter": 20}),
    "MutualInfoSelector": ("以特征与目标的互信息筛选可能具有非线性关系的变量。", {"n_neighbors": 3}),
    "Chi2Selector": ("用卡方统计量衡量特征与分类目标的关联。", {"k": 1}),
    "FTestSelector": ("按类别间与类别内的方差差异计算 F 统计量。", {"k": 1}),
    "StabilityAwareSelector": ("结合训练区分度和跨样本稳定性进行筛选。", {"iv_threshold": 0.02, "psi_threshold": 0.25}),
    "ScorecardFeatureSelection": (
        "按评分卡流程组合缺失、集中度、IV 和相关性等筛选步骤。",
        {"null_threshold": 0.95, "corr_threshold": 0.8},
    ),
    "CompositeFeatureSelector": (
        "嵌套多种筛选器，按顺序或保留字段的交集组合。",
        {"strategy": "sequential", "selectors": [{"method": "NullSelector"}, {"method": "VarianceSelector"}]},
    ),
}

_BIN = {
    "uniform": "按取值范围等宽切分，极端值会改变每个区间的跨度。",
    "quantile": "按训练样本的分位点切分，让各箱样本量接近。重复取值可能合并边界。",
    "tree": "通过监督决策树学习有区分度的阈值，切点依赖训练标签。",
    "chi": "按卡方统计量合并类别分布相近的相邻区间。",
    "best_ks": "选择能拉开好坏样本累计分布差异的切点。",
    "best_iv": "搜索能提高信息价值的切点。可在独立评估集检查 IV 稳定性。",
    "mdlp": "根据标签信息增益和最小描述长度准则判断是否继续切分。",
    "or_tools": "在候选预分箱上求解带箱数和箱大小约束的优化问题。",
    "cp_sat": "用约束规划求解预分箱组合，适合需要显式优化目标和约束的场景。",
    "cart": "用 CART 提取连续变量的树切点，形成监督预分箱。",
    "kmeans": "根据训练取值的聚类中心确定区间边界，适合检查取值自然聚集。",
    "monotonic": "合并相邻预分箱以满足坏样本率或 WOE 的趋势约束。",
    "genetic": "用遗传搜索在候选切点组合中优化目标，计算量受搜索规模影响。",
    "smooth": "按平滑后的箱内统计量合并区间，减轻低频箱的坏率波动。",
    "kernel_density": "从核密度曲线的谷值寻找能分隔样本聚集区的边界。",
    "best_lift": "按提升度差异寻找切点，适合识别头部或尾部风险区间。",
    "target_bad_rate": "按指定坏率区间或合并策略生成分箱。先确认目标坏率范围与训练样本匹配。",
}
_ENCODER = {
    "WOEEncoder": ("按好坏样本分布把类别或分箱编号转换为 WOE，平滑参数限制稀有箱的极端权重。", "regularization", 1.0),
    "TargetEncoder": ("用训练目标的平滑统计量编码各类别。留出集复用训练得到的映射。", "smoothing", 10.0),
    "CountEncoder": ("用训练集中各取值的出现次数或频率替换类别。", "normalize", True),
    "OneHotEncoder": ("把类别展开为独立指示列。高基数字段会增加输出维数。", "use_cat_names", True),
    "OrdinalEncoder": ("为训练中的类别分配整数编码。在评估分区沿用同一类别映射。", "handle_unknown", "value"),
    "QuantileEncoder": ("按类别估计目标的分位数，用分位统计量表示该类别。", "quantile", 0.5),
    "CatBoostEncoder": ("用有序目标统计对类别编码，减少当前行标签直接进入自身编码的影响。", None, None),
    "GBMEncoder": ("以指定提升树引擎学习特征转换，模型类型由节点固定。", None, None),
    "CardinalityEncoder": ("保留高频类别，将其余取值合并为低频类别。", "max_categories", 8),
}
_MODEL = {
    "logistic": ("以特征的线性组合估计坏样本概率，适合作为可解释的基线模型。", "C", 0.5),
    "decisiontreeclassifier": ("学习树状分类切分。限制树深可避免稀疏叶节点。", "max_depth", 4),
    "extra_trees": ("聚合多棵随机切分的分类树，以平均预测降低单棵树的波动。", "n_estimators", 80),
    "random_forest": ("对抽样训练的分类树做集成，捕捉特征间的非线性交互。", "n_estimators", 100),
    "gradient_boosting": ("逐轮叠加弱学习器改善分类损失，轮数与学习率应结合观察。", "learning_rate", 0.05),
    "xgboost": ("用 XGBoost 提升树估计风险概率，可通过树深和学习率控制复杂度。", "max_depth", 3),
    "lightgbm": ("用 LightGBM 提升树建模，叶节点数影响可表达的交互复杂度。", "num_leaves", 15),
    "catboost": ("用 CatBoost 提升树学习分类概率，depth 控制树结构。", "depth", 4),
    "ngboost": ("通过自然梯度提升拟合分类分布，输出类别概率。", "learning_rate", 0.03),
    "svm": ("使用支持向量机学习分类边界，C 调节对分类误差的惩罚。", "C", 0.5),
    "probabilitycalibrator": ("训练带概率校准的分类估计器，calib_ratio 控制内部校准留出比例。", "calib_ratio", 0.2),
    "probabilityscorecard": ("把基础估计器的风险概率映射到评分刻度，适合按分数制定策略。", "pdo", 30),
    "roundscorecard": ("按取整后的基础分和分箱分值计分，便于逐项核对部署分数。", "pdo", 50),
    "scorecard": ("训练可拆解为基础分和特征贡献分的评分卡。", "base_score", 650),
    "rulesclassifier": ("使用规则集合建立分类器，top_n 控制选入模型的规则数量。", "top_n", 5),
    "resnet": ("以残差连接训练表格神经网络，保留深层非线性变换和输入信息。", "max_epochs", 5),
    "fttransformer": ("将表格字段编码为特征 token，通过注意力学习字段间交互。", "max_epochs", 5),
    "tabm": ("使用 TabM 表格神经网络学习多预测分支的集成表示。", "max_epochs", 5),
    "tabnet": ("使用 TabNet 的分步注意力机制选择特征并学习表格表示。", "max_epochs", 5),
    "tabpfn": ("使用表格预训练模型完成预测。运行时需要本机具备相应依赖与模型资源。", "n_estimators", 4),
    "LinearRegression": ("按最小二乘拟合连续目标，适合衡量线性基线误差。", "fit_intercept", True),
    "Ridge": ("用 L2 正则化收缩回归系数，适合输入变量相关的场景。", "alpha", 2.0),
    "Lasso": ("用 L1 正则化产生稀疏的回归系数。", "alpha", 0.1),
    "ElasticNet": ("同时施加 L1 与 L2 惩罚。l1_ratio 控制两者的混合。", "l1_ratio", 0.3),
    "DecisionTreeRegressor": ("按特征阈值递归切分后估计叶节点的连续响应。", "max_depth", 4),
    "RandomForestRegressor": ("对多棵回归树的连续预测取集成结果。", "n_estimators", 80),
    "ExtraTreesRegressor": ("利用随机阈值和树集成估计非线性连续响应。", "n_estimators", 80),
    "GradientBoostingRegressor": ("逐步拟合回归残差，学习率控制每轮模型更新。", "learning_rate", 0.05),
    "SVR": ("用支持向量回归拟合连续响应，epsilon 定义误差容忍带。", "epsilon", 0.2),
    "XGBRegressor": ("用 XGBoost 提升树最小化回归损失。", "n_estimators", 80),
    "LGBMRegressor": ("用 LightGBM 的树集成拟合连续目标。", "n_estimators", 80),
    "CatBoostRegressor": ("用 CatBoost 提升树拟合连续目标，iterations 控制迭代轮数。", "iterations", 80),
    "NGBRegressor": ("用自然梯度提升学习连续目标的条件分布，并生成点预测。", "n_estimators", 80),
}
_CAL = {
    "platt": "用 S 形函数校准基础模型的概率。",
    "isotonic": "用单调非参数映射校准概率，校准样本需覆盖模型的主要分数区间。",
    "beta": "用 Beta 校准函数校正概率分布的偏移。",
    "histogram": "将预测概率分箱，用各箱的观测比例校准预测。",
}
_SCORE = {
    "standard": "用对数赔率刻度映射分数，base_score 与 pdo 定义基准和尺度。",
    "linear": "在线性刻度上将概率映射为分数，可设置输出上下界。",
    "quantile": "按训练概率的分位分布建立评分映射，适用于关注相对排序的场景。",
    "boxcox": "对概率做 Box-Cox 变换后映射到评分区间，检查训练与评估的分数分布。",
}


def operator_guide(key, entry):
    """为注册节点建立用途、接线建议及独立调用示例。

    **参数**

    :param key: 内置或自定义算子在目录中的标识。
    :param entry: 当前节点在算子目录中的元数据。

    **输出结果**

    含 purpose、usage 和 example 的指南字典。

    **演示样例**

    .. code-block:: python

        guide = operator_guide("derive_feature", entry)
    """
    family = entry.get("family", key)
    fixed = entry.get("fixed", {})
    if entry.get("custom"):
        purpose = "在节点属性选定输入快照，run(frame) 对其副本取数或加工。" if key == "custom_source" else entry["wiring"]
        usage = "在右栏保留入口签名 " + entry["signature"] + "，按端口返回约定的 Python 对象。"
        if "output_columns" in entry["params"]:
            usage += " 改变表结构时，在节点中填写完整输出字段。"

        args = {
            p["binding"]: {
                "frame": "data",
                "left": "train",
                "right": "test",
                "samples": "samples",
                "artifact": "classifier",
                "calibration": "calibration",
                "rules": "business_rule",
                "train": "reg_train",
                "test": "reg_test",
            }[p["binding"]]
            for p in entry["input_ports"]
        }
        if key == "custom_source":
            args["frame"] = "data"
        wires = "".join(", " + k + "=" + v for k, v in args.items())
        example = 'code = """' + entry["defaults"]["code"].rstrip() + '\n"""\n' + f"result = custom.run_operator({key!r}, code{wires})"
    elif key in _BASIC:
        purpose, usage, example = _BASIC[key]
    elif family == "split_dataset":
        method = fixed.get("method", "random")
        purpose, usage, extra = _SPLIT[method]
        args = ["labeled_data", "parts=parts", f"method={method!r}"]
        if extra:
            args.append(extra)
        example = "partitions = flow.split_dataset(" + ", ".join(args) + ")"
        if method == "condition":
            example = "condition = {'type': 'leaf', 'field': 'age_year', 'operator': 'lt', 'value': 30}\n" "parts_by_age = [dict(parts[0], condition=condition), parts[1]]\n" + example.replace("parts=parts", "parts=parts_by_age")
        usage += " 分区按 parts 中的 id 取表。两个有标签的分区按顺序构成训练、评估样本。"
    elif key in _SELECT:
        purpose, options = _SELECT[key]
        reference = ", reference=reference" if entry.get("reference") else ""
        usage = "将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。"
        if reference:
            usage += " reference 接含相同候选字段的独立对照集。"
        example = f"selected = selection.fit_selector(samples{reference}, method={key!r},\n                                  options={options!r})"
    elif family == "bin_features":
        method = fixed.get("method", "quantile")
        purpose = _BIN[method]
        usage = "输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。"
        example = f"binned_samples = flow.bin_features(samples, method={method!r}, max_bins=4)"
    elif family == "encode_features":
        encoder = fixed["encoder"]
        purpose, option, value = _ENCODER[encoder]
        usage = "features 选择要处理的列，options 传底层编码器参数。将结果接到模型节点，训练得到的映射随模型复用。"
        if encoder == "GBMEncoder":
            purpose += f" 本节点使用 {fixed['model_type']}。"
        options = f", options={{{option!r}: {value!r}}}" if option else ""
        settings = ", ".join(f"{k}={v!r}" for k, v in fixed.items())
        example = f"encoded_samples = flow.encode_features(samples, {settings},\n                                       features=['age_year']{options})"
    elif family == "train_graph":
        from hscredit.core.models import graph as graph_models

        learner = fixed["learner"]
        graph_input = entry["graph_input"]
        kind = "异构图" if graph_input["graph_type"] == "heterogeneous" else "同构图"
        labels = {"node": "节点", "edge": "边", "subgraph": "子图", "graph": "整图"}
        tasks = "、".join(labels[task] for task in graph_input["tasks"])
        purpose = (getattr(graph_models, learner).__doc__ or f"用 {learner} 训练图分类模型。").splitlines()[0]
        usage = f"适用于{kind}的{tasks}分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。"
        if learner == "GCN":
            usage += "支持由订单表构建的加权时序图，根据构图节点配置进行订单节点或用户图分类及回归。"
        example = f"trained = flow.train_graph(parts, learner={learner!r}, params={{'max_epochs': 12}}, tuning=search)"
    elif family in {"train_model", "train_regression"}:
        regression = family == "train_regression"
        model = fixed.get("model", "resnet" if regression else "logistic")
        purpose, param, value = _MODEL[model]
        usage = "输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。" if regression else "输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。"
        usage += " params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。"
        sample = "reg_samples" if regression else "samples"
        extra = ""
        if entry.get("input_parameters", {}).get("unlabeled"):
            usage += " 将另一个字段结构相同的独立无标签分区接到 unlabeled，先预训练再用有标签样本拟合。"
            extra = ",\n                                 unlabeled=unlabeled, pretrain_epochs=3"
        result = "regressor" if regression else "classifier"
        example = f"{result} = flow.{family}({sample}, model={model!r}, params={{{param!r}: {value!r}}}{extra})"
    elif family == "calibrate_model":
        method = fixed.get("method", "platt")
        purpose = _CAL[method]
        usage = "artifact 接分类模型，calibration 接含两类样本的独立校准分区。复用训练标签定义，评估分区继续用于检验校准效果。"
        example = f"calibrated = flow.calibrate_model(classifier, calibration, method={method!r})"
    elif family == "score_model":
        method = fixed.get("method", "standard")
        purpose = _SCORE[method]
        usage = "输入已拟合的分类模型制品，使用训练分区建立概率到分数的映射，再接评估节点。direction 控制分数随风险的方向。"
        example = f"scorecard = flow.score_model(classifier, method={method!r}, options={{'direction': 'descending'}})"
    else:
        raise KeyError("算子缺少使用说明：" + key)
    return {"purpose": purpose, "usage": usage, "example": example}
