图分类与回归模型
================

图模型接收节点特征与有向边索引，预测对象由任务决定。分类标签按零起始连续编号排列。
连续目标使用 ``objective="regression"``，由 ``predict`` 返回每个目标的预测值。

.. list-table::
   :header-rows: 1

   * - 任务
     - 同构图监督字段
     - 异构图监督字段
     - 一行预测的含义
   * - node
     - y
     - y_dict[target_type]
     - 目标类型的一个节点
   * - edge
     - edge_y、edge_label_index
     - edge_y_dict、edge_label_index_dict
     - 一条候选关系，按给定的边顺序
   * - subgraph
     - y、subgraph_batch 或 subgraph_index
     - y、subgraph_batch_dict
     - 一个分组的节点的读出表示
   * - graph
     - y、batch
     - y、batch_dict
     - 一个独立图

用法和数据来源见 :doc:`../articles/graph-learning-guide`。逐模型的固定验证集选参、训练、绘图与测试报告见
:download:`PyG 独立实验 Notebook <../../examples/06_graph_models.ipynb>`。

.. rubric:: 数据和类型转换

从订单表生成带时间权重的有向图见
:download:`订单节点与用户图 Notebook <../../examples/06_temporal_graph.ipynb>`。

.. autoclass:: hscredit.core.models.graph.TemporalGraphBuilder
   :members: fit, transform, fit_transform, validate_options

.. autoclass:: hscredit.core.models.graph.TemporalGraphData
   :members: time_masks

.. autoclass:: hscredit.core.models.graph.GraphData
   :members: num_nodes, num_edges, target_index, num_targets

.. autoclass:: hscredit.core.models.graph.HeteroGraphData
   :members: node_types, edge_types, num_nodes_dict

.. autofunction:: hscredit.core.models.graph.as_graph_data

.. autofunction:: hscredit.core.models.graph.from_pyg

.. autofunction:: hscredit.core.models.graph.to_pyg

.. rubric:: 训练、预测与评估

.. autoclass:: hscredit.core.models.graph.BaseGraphModel
   :members: fit, tune, predict, predict_proba, predict_score, transform, get_embeddings, get_target_embeddings, evaluate, score, get_native_model, get_task_head, get_model_info, get_feature_importances, get_params, set_params, plot_graph, plot_embeddings, model_report, generate_report

.. autoclass:: hscredit.core.models.graph.GraphModel
   :no-members:

``PyGGraphModel`` 是 ``GraphModel`` 的同义入口。
``GraphGPS`` 和 ``GraphSage`` 分别对应 ``GPS`` 和 ``GraphSAGE``。

.. rubric:: 具体学习器

.. autoclass:: hscredit.core.models.graph.GCN
   :no-members:

.. autoclass:: hscredit.core.models.graph.GraphSAGE
   :no-members:

.. autoclass:: hscredit.core.models.graph.GAT
   :no-members:

.. autoclass:: hscredit.core.models.graph.GATv2
   :no-members:

.. autoclass:: hscredit.core.models.graph.GraphTransformer
   :no-members:

.. autoclass:: hscredit.core.models.graph.GPS
   :no-members:

.. autoclass:: hscredit.core.models.graph.GIN
   :no-members:

.. autoclass:: hscredit.core.models.graph.GINE
   :no-members:

.. autoclass:: hscredit.core.models.graph.PNA
   :no-members:

.. autoclass:: hscredit.core.models.graph.GravNet
   :no-members:

.. autoclass:: hscredit.core.models.graph.SGC
   :no-members:

.. autoclass:: hscredit.core.models.graph.SGFormer
   :no-members:

.. autoclass:: hscredit.core.models.graph.Polynormer
   :no-members:

.. autoclass:: hscredit.core.models.graph.DUALFormer
   :no-members:

.. autoclass:: hscredit.core.models.graph.KAAGAT
   :no-members:

.. autoclass:: hscredit.core.models.graph.RelGNN
   :no-members:

.. autoclass:: hscredit.core.models.graph.WLKS
   :no-members:

.. autoclass:: hscredit.core.models.graph.HGT
   :no-members:

.. autoclass:: hscredit.core.models.graph.HAN
   :no-members:

.. rubric:: 可视化和模型报告

图结构可视化见 :func:`hscredit.core.viz.plot_graph`，学习到的表示可用
:func:`hscredit.core.viz.plot_embeddings` 投影。已拟合模型也可直接调用同名方法。

图模型复用 :class:`hscredit.report.ModelReport` 的评分分箱、变量与稳定性分析和 Excel 导出。
``get_metrics()`` 按统计项和数据集返回标准性能表。多分类可用 ``report_class`` 指定风控章节的正类，
用 ``get_graph_metrics()`` 和 ``get_class_metrics()`` 查看全类别效果。
``get_prediction_summary()`` 给出二分类命中、误报和漏判数量，多分类给出实际类别与预测类别的交叉计数。
``get_hard_samples()`` 在每个数据集中分别选取最多 5 个漏判、5 个误报。漏判按负类概率降序，误报按正类概率降序。
难样本工作表可按业务编号或图内索引定位节点、候选边、子图和整图。

.. autoclass:: hscredit.report.GraphModelReport
   :members: add_dataset, get_graph_metrics, get_class_metrics, get_temporal_summary, get_prediction_summary, get_hard_samples, get_prediction_details, get_eval_results, release_data

.. autoclass:: hscredit.report.GraphRegressionReport
   :members: get_graph_metrics, get_prediction_summary, get_hard_samples, get_prediction_details
