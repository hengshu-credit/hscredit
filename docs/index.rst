hscredit（衡枢真信）金融信贷风控 Python 工具箱
===============================================

.. raw:: html

   <div class="hs-home-hero">
     <p class="hs-home-hero__eyebrow">HENGSHU CREDIT · OPEN SOURCE RISK ENGINEERING</p>
     <div class="hs-home-hero__lockup">
       <span class="hs-home-hero__seal" aria-hidden="true">
         <img src="_static/hengshucredit_logo.svg" alt="" />
       </span>
       <div>
         <p class="hs-home-hero__motto">鉴真伪·斟信用·衡风险·枢定策</p>
         <p class="hs-home-hero__title">用 Python 开发信用评分卡</p>
         <p class="hs-home-hero__lead">从现金贷订单构造逾期标签，训练一张评分卡，再用留出的客户检查分值与 KS。</p>
       </div>
     </div>
     <div class="hs-home-hero__actions" aria-label="入门教程">
       <a class="hs-home-hero__action hs-home-hero__action--primary"
          href="articles/scorecard-quickstart.html">
         运行评分卡示例
       </a>
       <a class="hs-home-hero__action"
          href="installation.html">
         安装 hscredit
       </a>
     </div>
     <div class="hs-home-hero__track" aria-label="hscredit 核心能力">
       <span>数据探索</span><span>变量工程</span><span>风险建模</span><span>策略规则</span><span>报告交付</span>
     </div>
   </div>

**hscredit（衡枢真信）** 是面向金融信贷行业的量化分析工具箱，为风控策略分析人员与
模型人员提供覆盖 **数据探索、变量评估、分箱编码、特征筛选、评分卡建模、机器学习风控
模型、策略规则分析、模型监控与报告交付** 的全流程能力。

分箱、编码、筛选和学习模型遵循 scikit-learn 接口范式，
可嵌入 ``Pipeline``；所有面向用户的输出（列名、报告、图表、错误信息）均为 **中文**。

.. note::

   当前版本 |release|。基础安装包含 SHAP 与 PyArrow；Python 3.15 的约束分箱支持
   在缺少 OR-Tools 时使用候选搜索后端。Boosting、深度学习、调参、PMML 与数据库驱动
   按需安装，详见 :doc:`installation`。

按风控任务查找示例
------------------

* :doc:`逾期多少天算坏样本？ <overdue_labels>` 学习如何指定 MOB 和 DPD 阈值，以及如何处理灰样本。
* :ref:`如何查看分箱坏率和 IV？ <showcase-binning>` 比较单变量分箱、不同客群及二维交叉表。
* :doc:`模型上线后如何监控 PSI？ <articles/psi-monitoring>` 用两个月的订单找出额度占比变化最大的区间。
* :doc:`新策略会换进哪些客户？ <rule_swap_approval>` 比较新旧规则下的通过率、换入换出客群与风险差异。

按任务查找 Python 入口和指南，见 :doc:`overview`。

从现金贷数据集开始，按步骤查看分箱、评分卡建模和策略回测的代码与报告，见 :doc:`showcase`。

.. toctree::
   :maxdepth: 1
   :caption: 入门

   安装指南 <installation>
   功能与示例 <showcase>
   功能总览 <overview>
   金融信贷风控建模指南 <credit-risk-modeling-guide>
   项目路线图 <ROADMAP>
   风控平台 <platform>
   流程画布算子手册 <flow-operators/index>
   独立 Notebook 教程 <examples>

.. toctree::
   :maxdepth: 2
   :caption: 数据集

   现金贷数据集 <datasets>
   特征摘要报告 <dataset-summary>
   Notebook 演示字段集 <examples-dataset>

.. toctree::
   :maxdepth: 1
   :caption: 风控分析

   标签与灰样本 <overdue_labels>
   分析参数 <analysis_parameters>
   规则置换评估 <rule_swap_approval>
   手工树挖掘 <articles/manual_tree_rule_mining>
   多叉树编辑 <multiway_tree>

.. toctree::
   :maxdepth: 1
   :caption: 建模实践

   信用评分卡入门 <articles/scorecard-quickstart>
   跨月 PSI 监控 <articles/psi-monitoring>
   模型训练与保存 <articles/model-workflow>
   预训练与续训 <api/training_lifecycle>
   损失与评估 <articles/losses-guide>
   PyG 图学习 <articles/graph-learning-guide>
   超参数搜索 <articles/tuning-guide>
   模型解释 <articles/model-interpretability>
   报告与部署 <articles/report-resources-deployment>

.. toctree::
   :maxdepth: 2
   :caption: 工具与集成

   数据库接入 <database>
   并行计算 <parallelism>
   品牌色与语义配色 <brand-colors>
   Agent Skills <skills>

.. toctree::
   :maxdepth: 2
   :caption: 开发参考

   接口约定 <api/conventions>
   api/index

索引与检索
----------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
