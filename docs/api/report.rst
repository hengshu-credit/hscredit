报告 ``hscredit.report``
========================

报告生成与规则挖掘：特征分析、规则分析、Swap 分析、逾期预测、模型报告、模型对比，
以及格式化 Excel 输出工具。

.. rubric:: 自动报告的公共参数

四类自动报告使用相同的输出参数：

* ``save``：Excel 文件路径（字符串或 ``pathlib.Path``），或已有的 ``hscredit.excel.ExcelWriter``。
  传入文件路径时保存；传入 writer 时仅写入，由调用方最后执行 ``writer.save(...)``，不自动关闭工作簿。
* ``sheet``：工作表名称，或已有的 openpyxl ``Worksheet``。同时传入 writer 和 Worksheet 时，
  两者必须属于同一工作簿。路径与 Worksheet 可组合使用，会保存 Worksheet 所属的工作簿。

标签口径统一使用 ``target``，或 ``overdue + dpds``；可共用
``overdue_operator``、``del_grey``、``handle_missing_target``。
金额、日期和时间粒度分别使用 ``amount``、``date``、``freq``。

``ModelReport.get_evaluation_sample_counts()`` 按数据集和标签列出报告目标数、有效目标数及排除目标数，沿用监督指标实际使用的标签策略。Excel 在训练与调参工作表中展示同一张表，``to_dict()`` 通过“评估样本口径”返回其记录。图模型以报告中选定的监督目标为单位。

字典中的“报告状态”记录本次 JSON 输出的完整性与章节状态。解释未启用时标记为“不适用”。解释失败时，``on_explain_error="raise"`` 抛错，``"warn"`` 发出警告，``"ignore"`` 静默继续。后两种策略均保留已完成的指标和失败原因。

.. code-block:: python

   from hscredit.report import swap_out_report, auto_model_report, auto_feature_analysis
   from hscredit.excel import ExcelWriter

   labels = dict(overdue="MOB1", dpds=[3, 7], overdue_operator=">", del_grey=True)
   swap_out_report(df, rules, date="授信时间", margins=True, save="策略.xlsx", **labels)
   auto_model_report(model, datasets, features=features, amount="loan_amt", long_format=True, save="模型.xlsx", **labels)
   multiway_tree.report(datasets, amount="loan_amt", group="GROUP", save="规则.xlsx", **labels)
   auto_feature_analysis(df, features, amount="loan_amt", long_format=True, save="三方数据.xlsx", **labels)

   writer = ExcelWriter()
   worksheet = writer.get_sheet_by_name("三方分析")
   auto_feature_analysis(df, features, save=writer, sheet=worksheet, **labels)
   swap_out_report(df, rules, save=writer, sheet="策略分析", **labels)
   writer.save("综合报告.xlsx")

模型报告的 ``sheet`` 指定基本信息页，其余章节仍生成独立工作表，目录链接同步使用实际页名。
省略 ``save`` 时不保存文件；显式传入 Worksheet 时仍写入内存工作表。各接口原有返回类型保持不变。
``compare_models`` 和模型的报告便捷方法也使用 ``save``；类型、默认工作表名与迁移表见 :doc:`../analysis_parameters`。
这些报告入口已移除 ``excel_path``、``excel_writer``、``sheet_name``，传入旧参数会报错。
底层 ``dataframe2excel`` 的参数不受此报告接口调整影响。

``long_format`` 在模型、特征和树报告中均表示按标签逐行输出。
原默认布局保持不变：模型报告默认宽表，特征报告沿用 ``bin_params``（未设置时为宽表），
树报告默认长表；需要统一展示时显式设置 ``long_format=True``。
策略报告使用固定的业务影响与规则效果布局。

:download:`下载完整报告与共享 writer 示例 <../../examples/29_api_reference.ipynb>`；
该 Notebook 使用本地真实数据，包含文件路径、工作表对象及统一保存的完整调用。

图模型使用相同的 ModelReport 目录、性能、变量、稳定性、部署和训练章节。
原图推理后按监督目标行与 ``target_masks`` 对齐，``target_frames`` 可携带金额、日期、分组或业务标识。
多分类的标准章节使用 ``report_class`` 指定的类别概率。图任务分析页汇总分类判定，
开启 ``include_sample_records`` 并使用类别概率时，图报告按数据集列出漏判和误报概率最高的各 5 个难样本。详见 :doc:`graph`。

.. automodule:: hscredit.report
   :members:
   :imported-members:
   :show-inheritance:
   :exclude-members: GraphModelReport, GraphRegressionReport, ModelReport, ExcelWriter, dataframe2excel, SingleFeatureRuleMiner, MultiFeatureRuleMiner, MultiLabelRuleMiner, TreeRuleExtractor, MultiwayTreeExtractor, RuleMetrics, calculate_rule_metrics

.. rubric:: 模型报告的配置、评估与导出

分类、回归及模型完整流程见 :doc:`../articles/model-workflow`。
``prediction_method=None`` 默认使用分类模型的 ``predict_proba``，纯评分转换器的
``transform``，回归模型的 ``predict``。ScoreCard 等具有 ``predict_proba`` 的分类模型
仍默认输出概率。显式 ``prediction_method`` 优先，可指定模型已实现的方法名或 callable；
``prediction_kwargs`` 同时支持两种形式，数据集只缓存该方法的返回结果。
纯评分转换器以概率列作为输入，例如 ``features=["原始概率"]``，不把业务目标列传入转换器。

逾期标签在所有模型报告表中统一展示为 ``字段@阈值``，例如 ``MOB1@3``；比较符不会混入标签名。
显式 target 中形如 ``MOB1大于3``、``MOB1>3`` 的名称也按此规则展示，但名称不会用于推断其计算逻辑。
归一化后重名的标签会明确报错。基本信息的“数据样本描述”使用“配置项/配置值”两列，
标签相关配置保留标签来源、操作符、灰样本定义、剔灰配置和缺失值处理；相同口径不重复展示数据集。
``>`` 的灰区为 ``(0, dpd]``，``>=`` 为 ``(0, dpd)``；``<`` 和 ``<=`` 不设置灰区。
显式 target 开启剔灰时剔除非0/1的非缺失值，否则灰样本按0。
``handle_missing_target="drop"`` 默认独立剔除缺失标签；``positive`` 归为1、``negative`` 归为0、
``raise`` 遇缺失报错，与 ``del_grey`` 相互独立。外部 y 优先并使用同一策略。
回归目标支持 ``drop`` 或 ``raise``。基本信息同时记录实际预测函数。

报告主表、分箱、分群与图形始终按实际订单及实际金额计算，不继承模型训练权重。
显式提供 ``sample_weight`` 并设置 ``show_weighted_metrics=True`` 时，整体性能表在原数据集右侧
增加加权性能对照；不会改变主表订单数量、坏样本率或分箱。无效金额字段、缺失/负数/无穷金额直接报错。

``binning_reference="train"`` 默认只在首个训练数据集拟合分箱，其他数据集复用规则；
``independent`` 可恢复各数据集独立分箱。``rules`` 列表指定评分边界，字典按特征名指定，
其中 ``score`` 或 ``__score__`` 表示模型评分。例如 ``rules={"score": [0.2, 0.5, 0.8], "年龄": [25, 40]}``。
报告复用 ``feature_bin_stats`` 的规则协议，不使用 ``user_splits`` 作为报告参数。

``to_dict()`` 返回可严格 JSON 序列化的数据，缺失数值转换为 ``null``，多层列键用 JSON 数组文本表示。
结果工作表不输出错误信息或执行状态页；严格模式抛异常，尽力模式静默保留成功内容。
需要调试时可显式读取 ``return_result=True`` 的结构化对象。

资源与部署完整示例见 :doc:`../articles/report-resources-deployment` 及
``examples/33_report_resources_deployment.ipynb``。

采用概率转评分输出时，模型参数页单独展示转换器、实际参数及转换公式。
支持标准、线性、分位数和 Box-Cox；分位数的全部分位点单独列表，Box-Cox 展示已拟合 lambda 和值域。
``transform`` 直接返回转换值；显式使用 ``predict`` 时还执行转换器的截断及四舍五入，报告说明与实际方法一致。
普通分类器默认概率报告不会因为模型持有评分转换器就自动改为评分。

.. code-block:: python

   # 默认使用模型的坏样本概率，按每个标签独立剔灰。
   report = model.model_report(
       datasets={"训练集": train, "验证集": valid},
       overdue=["MOB1"], dpds=[7, 3, 0], overdue_operator=">", del_grey=True,
   )
   # 直接报告已拟合的评分转换器，默认调用 transform；显式参数优先。
   score_report = ModelReport(
       converter, datasets={"验证集": probability_frame},
       features=["原始概率"], target="FPD", prediction_method="transform",
   )

多标签报告默认单图使用逾期标签的“任一为1”联合视图，显式 target 字典使用首标签。
联合视图只剩一个类别时，KS/LIFT 图按不适用处理，保留其他统计与图表。
“分月模型效果”始终使用第一个标签，并在标题标明标签名；标签、预测、日期和权重按该标签同步剔灰。
“分月对比PSI”以百分比格式显示，保留原始数值精度；PSI 仍按预测分布计算，不依赖标签。

报告的
``accuracy/precision/recall/f1`` 与模型的决策语义一致，规则模型保留 AND/OR 逻辑。

.. rubric:: 训练过程与 SHAP 重要性

训练过程页展示训练概览、预处理/筛选、逐试验参数和指标、最终训练记录及学习曲线。
不再递归展开 Python 对象、默认参数和依赖版本。完整模型参数在参数页；原始过程表仍可通过
``get_training_process()`` 获取，逐轮数值也仍完整保留。
Excel 的“筛选明细”只保留实际筛选阶段的特征决策、关键指标、筛选条件和原因，去掉空列以及重复指标/迭代记录。
顺序组合的重复总决策不再逐行展示，并行交集/并集的独立总决策仍保留。

``training_sheet_index=None`` 按实际启用章节生成编号：没有完整模型解释页时为
``7-训练与调参过程``，有 ``7-模型解释`` 时为 ``8-训练与调参过程``。
``to_excel`` 和 ``auto_model_report`` 均可指定 ``training_sheet_index=10`` 等未占用编号，
目录链接同步更新；编号冲突会明确报错。
正文标题固定从 B 列开始，与其他页面一致：主标题使用“七、训练与调参过程”，
小节从“1、训练概览”独立编号；最终合并宽度覆盖该节表格和图表。
参数页逐项保留嵌套模型、规则、列表和配置字典，并区分公开配置、实际训练参数以及
与构造配置不同的已拟合组件。未设置的参数显示为 ``None``，不显示成缺失的空白单元格。
配置路径使用原始参数和属性名，例如 ``model.C``、``model_.C``、``native_params_.max_depth``，
不翻译参数名，也不在路径中插入中文分组名。
模型报告不生成“报告执行状态”工作表或目录项；执行结果仍由 ``return_result=True`` 返回，
严格模式仍拒绝发布失败报告。
基本信息页的样本分布只合并“数据集”列；“数据分组”逐行保留月份或类别，
同名月份和类别不会跨数据集合并单元格。
排序性与变量分析的图组在表格列宽确定后统一定位，避免首组图与后续图组错位。
学习曲线、SHAP 重要性和回归图复用 hscredit 坐标轴样式、主题色、字号和 240 DPI 保存规范。
启用 SHAP 时，模型报告使用 ``plot_model_feature_importance``，左侧展示
重要性柱条与 SHAP 蜂群分布，最多 TOP32；右侧展示 TOP10 依赖图。
依赖图有对应标签时按标签着色，显式无标签解释数据不伪造标签颜色。
图直接复用报告已经校验的 SHAP 样本、背景和贡献值，不重复解释模型。
有原生重要性时按原生值排序，否则使用平均绝对 SHAP 值；回归不按每个连续目标值分组。
成功生成的综合图位于「3-入模变量分析」。关闭 SHAP 时，若模型提供原生重要性，柱形表示单个变量
占总重要性的比例，折线按表中序号累加至 100%。排序和分母均使用完整变量表。
逻辑回归按系数绝对值计算占比，系数方向见「5-模型参数」的拟合表。
``feature_contribution_label_max_features`` 控制贡献率图显示数值标签的特征数上限，
默认 10，设为 0 隐藏数值，设为 ``None`` 全部标注。

hscredit 的二分类逻辑回归使用 ``calculate_stats=True`` 或 ``statistics_level="full"``
训练后，拟合表显示系数、标准误、z 统计量、P 值、95% 置信区间及 VIF，
启用图表时另绘系数区间图。``statistics_level="coef"`` 仅计算系数相关统计。
正则化拟合会注明区间与显著性统计采用的信息矩阵近似。训练时关闭统计或超出计算预算时，
报告列出已拟合系数并说明原因。

重要性使用 SHAP 的平均绝对贡献，另保留平均 SHAP 值的正负方向。
树模型同时显示原生重要性与 SHAP；net 不编造 gain。两种数值的尺度不混合相加。
配置解释数据和背景后显式计算，避免普通报告在调用方不知情时进行大量额外预测：

.. code-block:: python

   report = model.model_report(
       datasets={"训练集": train, "选参验证集": valid},
       explain_config={
           "enabled": True,
           "scope": "importance",  # 仅全局重要性，不生成独立的完整解释页
           "dataset": "选参验证集",
           "max_samples": 100,
           "max_background": 32,
           "random_state": 42,
       },
       verbose=False,
   )
   importance = report.get_shap_importance()
   report.to_excel("模型报告.xlsx", training_sheet_index=None)

背景默认来自训练数据，解释数据由 dataset 或 data 指定，两者不能同时提供。
``scope='full'`` 保留完整分类解释页；回归使用 ``scope='importance'``，解释连续预测值。
分类解释坏样本概率。输入是 Pipeline 时解释完整预测链路的原始字段。
树后端可用时使用 Tree SHAP；通用模型、Pipeline 或不支持该输出尺度的类别输入使用排列式 SHAP，
预测前还原原始字段类型，并核对基准值与各特征贡献的和等于模型输出。
排列式 SHAP 估计 Shapley 贡献，不是打乱特征后观察 AUC 下降的性能置换重要性。
报告记录解释样本量、背景样本量、算法和输出尺度；重要性只描述当前模型在所选样本上的依赖。
TabPFN 的混合精度推理可能产生批量相关的数值差异；加总校验失败时不会用放宽断言掩盖。
可在独立模型中显式设置 inference_precision=torch.float32 后重新建立推理上下文，
并使用同一精度生成预测和解释。此配置可能改变预测值，不能把结果标作原混合精度模型的解释。

定义见 `SHAP PermutationExplainer <https://shap.readthedocs.io/en/latest/generated/shap.PermutationExplainer.html>`_
和 `SHAP 全局条形图 <https://shap.readthedocs.io/en/latest/generated/shap.plots.bar.html>`_。

.. autoclass:: hscredit.report.ModelReport
   :members:
   :show-inheritance:
   :class-doc-from: both

.. rubric:: 特征筛选报告

``summary, process = selection_report(selector=...)`` 是模型报告中的数据生成环节，
固定返回筛选汇总和具体过程两个 DataFrame，不接受 Excel 输出参数，也不写入文件。
双表整理与固定表头统一在 ``hscredit.core.selectors.base`` 实现；单个筛选器直接使用 ``selector.report()``，
组合筛选器同样使用 ``composite.report()``。本模块导出的 ``selection_report`` 就是 base 中的同一函数，
负责列表、收集器、Pipeline 等来源的收集与汇总。
输入为用户已配置并拟合的单筛选器、组合筛选器、Pipeline 或这些对象组成的列表。
列表元素可用 ``(名称, 筛选器)`` 命名，也可直接传入已保存的 ``SelectionReport`` 快照。

.. code-block:: python

   from hscredit.report import selection_report

   summary, process = fitted_selector.report()
   summary, process = fitted_composite.report()
   summary, process = selection_report(selector=fitted_pipeline)

   # 实际串行拟合过的多个单筛选器，字段必须前后衔接。
   summary, process = selection_report(
       [("缺失", fitted_null_selector), ("相关性", fitted_corr_selector)],
       relation="sequential",
   )

   # 独立的单筛选器、组合筛选器和 Pipeline，分别展示各自的完整筛选过程。
   summary, process = selection_report([
       ("单项", fitted_selector),
       ("组合", fitted_composite),
       ("流水线", fitted_pipeline),
   ])
   model_sections = {"筛选汇总": summary, "筛选过程": process}
   feature_decisions = process.loc[process["记录类型"] == "特征决策"]

汇总表按阶段保留路径、父路径、输入/选中/剔除特征数和保留率。流程根节点与
子步骤分别呈现，不能将它们的计数再次相加。列表默认独立比较，不编造最终特征数；
Pipeline 按实际步骤串行收集，列表串行或交并集关系通过 ``relation`` 显式指定。

过程表按汇总中的阶段顺序排列，用“记录类型”区分特征决策、指标明细和迭代事件，
保留原始字段、指标精度、阈值、原因和轮次；同一类型内保留原始记录顺序。
采用逐行合并，避免多指标与多轮历史相互连接造成重复计数。不重新拟合或计算指标，
也不补造拟合时未保存的历史。两张表均为隔离副本，空表保留固定结构。

默认 ``strict=True`` 拒绝不完整来源。诊断时可传 ``strict=False``，完整性及诊断保留在
``summary.attrs`` 和 ``process.attrs``。原 ``auto_selection_report``、``source``、
``excel_writer``、``return_result``、``writer_params`` 等参数不再属于该接口。

.. automethod:: hscredit.report.ModelReport.get_training_process

.. note::

   ``ExcelWriter`` / ``dataframe2excel`` 见 :doc:`excel`；规则挖掘器见子包 :doc:`mining`。

.. toctree::
   :maxdepth: 2

   mining

.. raw:: html

   <script>
   if (window.location.hash.startsWith('#hscredit.report.mining.')) {
       window.location.replace('mining.html' + window.location.hash);
   }
   </script>
