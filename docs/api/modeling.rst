模型 ``hscredit.core.models``
=============================

对应 ``hscredit/core/models/``，下列页面与其公开子包一一对应。
模型评估对象属于 ``losses`` 子包，通用指标函数见 :doc:`metrics`。

统一调用方式
------------

表格二分类模型、评分卡、规则分类器和校准包装器共用下列接口。跨模型比较时请显式传入相同的
``metrics``、测试集和评估权重。各类模型仍保留原有默认指标和专用方法。

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 操作
     - 入口与约定
   * - 训练
     - ``fit(X, y)`` 或指定 ``target`` 后 ``fit(df)``。显式传入的 y 优先，目标列从特征中剔除。
   * - 验证
     - ``eval_set`` 和报告的 ``datasets`` 均接受单个数据框、单个 (X, y)、列表和具名字典。验证集名称不可重复。
   * - 预测
     - ``predict_proba`` 按 ``classes_`` 返回概率。普通分类器的 ``predict`` 给出决策类别，评分卡的 ``predict`` 给出分数。
   * - 评估
     - ``evaluate(X, y, metrics=..., sample_weight=...)`` 返回指标字典。默认坏样本为 1，概率越高风险越大。已指定正类的校准器和概率评分卡使用对应概率列。
   * - 训练记录
     - ``get_training_history()`` 查询训练修订，``get_learning_curve()`` 查询逐轮数值，``get_eval_results()`` 查询最终模型的验证结果。
   * - 调参
     - ``model.tune(...)`` 返回重训后的模型。使用 ``ModelTuner`` 时，``fit`` 返回最佳参数，``get_best_model()`` 返回模型。
   * - 报告
     - ``model_report(datasets=...)`` 生成完整报告。评分卡或校准器的 ``report()`` 保留专用表。Excel 单元格存储指标数值，显示格式单独控制。
   * - 推理
     - ``save_inference(path)`` 和 ``load_inference(path)`` 保存、加载轻量 Python 制品。仅加载可信文件。继续训练或审计时应另存完整模型和调参记录。

权重、方向和数据隔离
~~~~~~~~~~~~~~~~~~~~

* 训练权重、选模权重和独立评估权重分别指定。报告主表按实际订单统计。
  同时传入 ``sample_weight`` 和 ``show_weighted_metrics=True`` 才会显示加权对照列。
  ``amount`` 用于金额分析。名单规模按人数向上取整，边界同分按比例计入。
* ``get_loss(...)`` 选择训练目标，``get_metric(...)`` 构造可在验证、选模和报告中复用的评估对象。
  ``loss.metric(kind="business")`` 适用于有对应业务指标的损失。按行绑定的金额须与评估数据逐行对应。
  多组数据请分别评估，或改用各数据集独立指定的权重。
* 概率阈值图把坏样本概率低于阈值的订单计为通过。二分类报告的单类窗口 KS 为 0，AUC 留空。
  选模请保证验证折中好坏样本都有有效权重。单独调用排序指标时请显式指定分数方向。
* 多折验证请设置 ``cv``，独立验证集选参请用 ``cv=None`` 和 ``eval_set``。最后一组验证数据用于选参。
  更改训练数据、权重、搜索空间或训练工厂时请更换 ``study_name``。最终测试集单独保留。
* 天枢默认图片关闭背景网格，保留基准线和坐标刻度。可用 ``matplotlib.rc_context({"axes.grid": True})`` 临时启用网格。
  轻量制品会移除已知训练记录，第三方模型、自定义函数或依赖历史样本的估计器仍可能保留样本数据。

回归模型使用连续预测与回归指标。图模型使用图输入及目标掩码。各后端支持的损失、早停参数与限制见下方对应页面。

.. toctree::
   :maxdepth: 2

   classical_models
   boosting
   net
   graph
   model_rules
   scorecard
   calibration
   explainability
   losses
   tuning
