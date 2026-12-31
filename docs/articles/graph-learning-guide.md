# 图学习模型与 PyG

`hscredit.core.models.graph` 沿用 `net` 的模型生命周期，将图数据、PyG 消息传递编码器、任务头和训练目标分开。基础安装不导入 PyTorch 或 PyG。安装 `hscredit[graph]` 后，PyTorch Geometric 是唯一的图神经网络内核。

## 从订单表构造时序图

Web 工作台打开「流程画布」，新建画布后选择「订单节点预测」或「用户图预测」。选择分类或回归、时间字段、标签和特征。用户图还需指定用户标识。生成画布后可调整「表格转时序图」参数，再运行图目标划分、GCN 和图模型报告。已有的表格数据源也能直接连接[表格转时序图](../flow-operators/features.md)。

| 设置 | 实际选择 |
| --- | --- |
| `cutoff` | 只保留放款时间严格早于这个全局时点的订单。可对不同回溯订单分别调用 `builder.transform(orders, cutoff=t)`，独立重建当时的快照。 |
| `cutoff_col` | 目标订单自身用于预测。历史订单必须同时早于目标的放款时间和逐笔回溯时间。省略该列时，历史上界为目标放款时间。 |
| `freq` | 按日历周期序号计算差值，除以频率倍数取整，最小间隔为 1。权重等于间隔的倒数。默认 `D`，也可用 `6h`、`30min`、`W`、`M`。同日不同时间按天权重为 1，相隔三日为 1/3。相同时间戳没有先后关系，互不连边。 |
| `max_neighbors` | 默认使用全部可见历史。每层超过 500 万条边时，构图器在分配边数组前提示缩小快照或显式限制每个目标最近的邻居数。设上限不会抽掉目标节点。 |

**订单节点**按放款时间稳定排序。`edge_index` 从较早放款指向较晚放款，`edge_weight` 是逐边权重。`node_positions` 是原表的零起始行位置。

**用户图**按用户分组，以快照中该用户最后一笔放款的时间和标签为准，同一时刻并列时取原表最后一行。指定逐笔回溯时，用户池化仅纳入目标本身和该目标可见的历史。第一层在每位用户的订单之间传递消息，再按 `batch` 池化。第二层按各用户的目标放款时间构造 `user_edge_index` 和 `user_edge_weight`，对用户表示做带残差的加权图卷积。每个用户只输出一个结果。这个定义以当前快照为准，复贷可能改变用户的末笔订单。历史重放请逐个截止时点重新构图。

```python
from hscredit import GCN, TemporalGraphBuilder, auto_model_report

builder = TemporalGraphBuilder(
    features=["评分", "近半年申请次数"], target="首期逾期",
    time_col="放款时间", cutoff="2026-03-01", cutoff_col="回溯时间",
    user_col="客户编号", freq="D", max_neighbors=16,
)
graph = builder.fit_transform(orders)
train, valid, test = graph.time_masks()
model = GCN(task=graph.task, mode="transductive", max_epochs=20, random_state=42)
model.fit(graph, train_mask=train, val_mask=valid)
result = graph.target_frame.assign(逾期概率=model.predict_proba(graph)[:, 1])
masks = {"训练": train, "验证": valid, "测试": test}
report = auto_model_report(model, datasets=dict.fromkeys(masks, graph), target_masks=masks)
report.to_excel("用户图分类.xlsx", mode="strict")
```

移除 `user_col` 即预测订单节点。将目标改为连续值，设置 `GCN(task=graph.task, objective="regression")`，再用 `predict(graph)` 取预测值。回归验证搜索默认最小化 RMSE，也可指定 MSE、MAE 或最大化 R²。报告由 `auto_model_report` 自动分派。用 `get_temporal_summary()` 查看两层边数和分区规模，`get_prediction_details()` 可按源行号回查。

时序图使用 GCN，训练与预测均传入时间权重，禁止反向传递、缓存拓扑或跨目标批归一化。特征只选回溯时已知的数值，缺失填 0，类别须事先编码。训练、验证、测试按目标放款时间顺序划分，同一时刻不拆分。时间掩码无法推断贷后标签何时成熟，业务回测还须按表现期和可见日期排除未成熟标签。

完整四种任务及逐边校验见[时序图 Notebook](../../examples/06_temporal_graph.ipynb)。

## 自定义损失如何进入训练

传统模型的 `BaseLoss` 在概率空间实现 `gradient` 和 `hessian`。XGBoost、LightGBM、CatBoost 适配器负责把概率导数转换成各框架所需的原始分数梯度、曲率或负导数。

`net` 模型通过 `TorchLossAdapter` 将可分解的 `BaseLoss` 转成接收 logits 的逐样本 PyTorch 损失。训练层再统一应用样本权重、成员归约和自动微分。全量排序、依赖整体样本分布或绑定外部逐行数组的损失不会用于小批次训练。

图模型遵循同一边界。二分类支持 `BaseLoss`、内置损失名称、PyTorch `nn.Module` 和返回逐样本张量的可调用对象，多分类默认使用逐样本交叉熵。二分类的 `loss="brier_loss"` 直接优化概率均方误差；多分类的 `loss="multiclass_focal", loss_params={"gamma": 2}` 通过真实类别的 softmax 概率降低易例权重。取 gamma=0 时等价于交叉熵。带 `sample_weight` 时，自定义损失必须返回与目标等长的逐样本结果。

```python
from hscredit import GCN, GraphData, FocalLoss

graph = GraphData(
    x=node_features,
    edge_index=edge_index,
    y=node_labels,
    train_mask=train_mask,
    val_mask=valid_mask,
)
model = GCN(
    task="node",
    mode="deductive",  # transductive 的兼容别名
    loss=FocalLoss(alpha=0.75, gamma=2),
    max_epochs=50,
)
model.fit(graph)
probability = model.predict_proba(graph)
```

## 图数据和任务

`GraphData` 表示同构图，`HeteroGraphData` 表示带 canonical edge type 的异构图。PyG `Data` 和 `HeteroData` 可以通过 `from_pyg` 直接转换，也可以直接传入模型。

| `task` | 标签字段 | 表示方式 |
| --- | --- | --- |
| `node` | `y` 或异构图 `y_dict[node_type]` | 节点编码 |
| `edge` | `edge_y` 或异构图 `edge_y_dict[edge_type]` | 两端节点编码与可选边特征拼接 |
| `subgraph` | `y` | `subgraph_batch` 或重叠成员索引 `subgraph_index` |
| `graph` | `y` | `batch` 分组读出，支持 mean、sum 和 max |

同构子图的 `subgraph_index` 是两行整数，每列对应一个节点编号和一个子图编号。多个子图可引用同一节点。异构子图用 `subgraph_batch_dict` 指定各类型的分组。

同构任务使用 `train_mask`、`val_mask` 和 `test_mask`。异构节点任务使用对应的节点类型掩码，异构边任务通过 `target_edge_type` 选择关系。图级任务使用 `batch_dict`，单图省略批次字段即可。

## inductive 与 transductive

`mode="inductive"` 表示归纳设置，训练时传入开发图，推理时传入特征和关系模式一致的新图。`mode="transductive"` 表示直推设置，训练与预测共享可见拓扑，用互斥掩码选择监督目标。模式参数记录实验口径，可见节点、时间边界和消息边由数据划分决定。`deductive` 是本接口中 `transductive` 的兼容拼写。

单图直推时，未标注节点可以参与消息传递。训练、验证掩码之外允许保留 -1 或 NaN 标签。只有测试掩码时，自动划分从剩余目标中留出验证集。边分类对已给出的候选边打分；链接存在性实验应从消息边中移除留出的正边及其反向边，并在各分区独立准备负例。

## 模型入口

`GraphModel`/`PyGGraphModel` 是可配置入口。基础模型包括 `GCN`、`GraphSAGE`、`GAT`、`GATv2`、`GIN`、`GINE`、`PNA`、`GravNet` 和 `SGC`。Transformer 方向包括 `GraphTransformer`、`GPS`、`SGFormer`、`Polynormer` 和 `DUALFormer`。同构结构学习还提供 `KAAGAT` 与 `WLKS`。异构图包括 `HGT`、`HAN` 和 `RelGNN`。

算子特有参数通过 `operator_kwargs` 传入。例如 `GINE(operator_kwargs={"edge_dim": 8})` 声明边特征维度，`PNA(operator_kwargs={"aggregators": ["mean", "min", "max", "std"]})` 调整邻居聚合器，`GPS(operator_kwargs={"attn_type": "performer"})` 选择全局注意力实现。

`gradient_clip_norm` 在更新前裁剪梯度，`random_state` 同时固定留出、网络初始化和训练时的随机操作。子图和整图可选 `pooling="mean"`、`"sum"` 或 `"max"`；WLKS 使用结构直方图。`residual=True` 增加层间残差，`normalization="layer"` 或 `"batch"` 增加归一化，`input_dropout` 作用于节点输入，`label_smoothing` 用于多分类交叉熵，`class_weight` 用于类别不平衡。

```python
from hscredit import HGT, HeteroGraphData

model = HGT(
    target_type="客户",
    task="node",
    hidden_dim=128,
    num_layers=3,
    heads=4,
)
model.fit(hetero_graph)
embeddings = model.get_embeddings(hetero_graph)["客户"]
```

同一划分可比较局部注意力、图内全局注意力与线性注意力。`Polynormer(operator_kwargs={"global_attention": True})` 在 PyG 2.7 上启用全局阶段。各模型的原始算子、专属参数及最小示例见[图分类 API](../api/graph.rst)。

### 近期算法的任务和证据

| 学习器 | hscredit 中的计算 | 论文或公开竞赛证据 |
| --- | --- | --- |
| DUALFormer | 在同一图内学习特征通道注意力，再用 SGC、GCN 或 APPNP 传播；独立图分别计算注意力 | ICLR 2025，原文比较多种节点分类基准。[论文](https://openreview.net/forum?id=4v4RcAODj9) · [作者实现](https://github.com/JiamingZhuo/DUALFormer) |
| KAAGAT | 用各头独立的 KAN 样条网络为入边打分，支持节点、边和图级读出 | ICLR 2025。论文表 6 的 Cora 准确率为 83.80% ± 0.49%，同协议 GAT 为 82.76% ± 0.74%。论文另报告链接预测和整图分类。[论文](https://arxiv.org/html/2501.13456v1) · [作者实现](https://github.com/LuckyTiger123/KAA) |
| RelGNN | 对普通关系做单跳注意力；两条外键共享记录表时，先聚合到记录，再执行面向目标实体的注意力 | ICML 2025，作者在 RelBench 的关系型预测任务上验证复合路径。hscredit 接收预先构造的异构图，时间切分和实体特征由数据提供方准备。[论文](https://proceedings.mlr.press/v267/chen25ad.html) · [作者实现](https://github.com/snap-stanford/RelGNN) |
| WLKS | 子图内部与母图各做 1-WL 颜色细化，再拼接两个加权直方图。支持重叠子图和未见母图 | ICLR 2025 的 WLKS-{0,D} 核用于子图预测。hscredit 复用该核的显式特征，输出头采用可反向传播的稀疏投影，可选择 Brier 或 Focal；论文实验采用核分类器。[论文](https://openreview.net/forum?id=HZgZrtIreg) · [作者实现](https://dongkwan-kim.github.io/WLKS/) |

Kaggle 的公开频率证据可以限定到具体赛事。IceCube 团队总结的前十名中，八个方案公开，其中六个组合了 GNN 和 Transformer。比赛预测中微子方向；图分类模块中的局部与全局混合编码器可作为同类设计的分类基线。[IceCube 团队报告，第 19 页](https://events.icecube.wisc.edu/event/285/contributions/10821/attachments/8217/10821/11%20Meagher-Machine_Learning_In_IceCube-SCAP2025-1.pdf#page=19) · [第二名方案](https://github.com/DrHB/icecube-2nd-place)

### 固定留出的本地结果

MUTAG 的 188 个分子按类别留出训练 112、验证 38、测试 38。三个学习器均使用两层、16 维、均值读出、AdamW、二分类交叉熵、学习率候选 0.003 和 0.01、最多 65 轮、早停 10 轮和种子 42。按验证 LogLoss 选模后，同一测试集得到以下结果。[MUTAG 数据说明](https://chrsmrrs.github.io/datasets/docs/datasets/)

| 学习器 | 选中的学习率 | 验证 LogLoss | 测试准确率 |
| --- | ---: | ---: | ---: |
| GIN | 0.003 | 0.462 | 71.05%（27/38） |
| KAAGAT | 0.010 | 0.594 | 65.79%（25/38） |
| DUALFormer | 0.003 | 0.642 | 65.79%（25/38） |

Notebook 另演示各模型自己的损失和任务配置。例如 DUALFormer 在 Cora 的公开 1,000 个测试节点上得到 79.50% 准确率，RelGNN 在 87 名测试议员上得到 0.5816 AUC。金融关系图的表现须用其自身样本和可见时间边界单独评估。[逐模型实验及完整输出](../../examples/06_graph_models.ipynb)

## 图结构与嵌入可视化

模型和独立函数都提供可视化入口。默认后端是 pyecharts，返回对象可以在 Notebook 中直接显示，也可以渲染为带缩放、拖拽、悬停提示和工具栏的单文件 HTML。导出的 HTML 内嵌随包提供的 Apache ECharts 5.6，打开文件即可离线交互。Notebook 单元用独立 iframe 展示压缩页面，适用于支持 DecompressionStream 的现代浏览器。`matplotlib` 后端用于静态报告。

```python
from hscredit.core.viz import plot_embeddings

chart = model.plot_graph(graph, color_by="prediction", max_nodes=300)
chart.render("graph.html")

embedding_chart = plot_embeddings(model, graph, method="pca")
embedding_chart.render("embedding.html")
```

`plot_graph` 支持同构和异构关系，节点提示包含类型、度和可用的标签与预测。`plot_embeddings` 支持 PCA 和 t-SNE，可以通过 `labels` 指定散点着色。两种图的类别 0 使用主题蓝，类别 1 使用珊瑚红，缺失标签及连线使用中性灰。[hscredit 主题色卡](../assets/brand/hscredit-color-card.svg)

`get_target_embeddings` 一行对应一个预测目标。用 `model.plot_embeddings(graph, level="target", target_mask=test_mask)` 可只投影测试候选边或子图。使用 `level="encoder"` 可以按节点查看边任务的底层表示。

## 固定留出与模型报告

### 从 0.1.7 的网格搜索迁移

0.1.7 提供了同构与异构图容器、19 个图学习器，以及节点、边、子图与整图分类的训练和报告入口。该版本的 `tune` 已支持固定验证集上的网格搜索。当前版本继续支持原调用，也可以在相同的数据划分上选择 Optuna。[0.1.6 至 0.1.7 的提交](https://github.com/hengshu-credit/hscredit/compare/v0.1.6...v0.1.7)

安装 `pip install "hscredit[graph,tune]"` 后，下例对独立验证图比较学习率、层数与输入丢弃率。训练图和验证图的特征顺序须一致，二分类 AUC 选模要求验证图中两类均有正权重样本。

```python
from hscredit import GraphSAGE

best = GraphSAGE(
    random_state=42, max_epochs=80, early_stopping_rounds=8,
    early_stopping_min_delta=0.0001, gradient_clip_norm=1.0,
).tune(
    train, eval_set=valid, search_method="optuna", n_trials=20, metric="auc",
    search_space={
        "learning_rate": {"type": "float", "low": 0.001, "high": 0.02, "log": True},
        "num_layers": {"type": "int", "low": 1, "high": 3},
        "input_dropout": [0.0, 0.1, 0.2],
    },
)
print(best.best_params_, best.search_score_)
print(best.search_results_)
```

模型直接返回获选候选在早停后恢复的权重。每行搜索记录包含实际参数、验证得分、最佳轮次和训练轮数。并列时取最早完成的候选。Optuna 原生试验可从 `best.study_` 查看，采样器使用模型的 `random_state`。列表表示离散候选；Optuna 数值范围、步长与对数空间沿用 HSCredit 的搜索空间适配器。[Optuna TPE 采样器](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)

| 实验要比较什么 | 对应配置及解读 |
| --- | --- |
| 坏样本排序 | 二分类可按 `auc` 或 `ks` 最大化选模。AUC 固定使用类别 1 的概率，反向排序会得到低于 0.5 的值。 |
| 概率误差 | `log_loss` 和 `brier` 均取最小值。二分类 Brier 为正类概率与 0/1 标签的均方误差。验证权重使用 `validation_weight`。 |
| 少数类与整体分类 | 二分类 `f1` 只评估类别 1，`macro_f1` 对实际或预测出现的类别等权平均。各类样本数相差大时，可对照准确率和逐类混淆结果。 |
| 深度与正则化 | 在同一划分上比较层数、`residual`、`normalization` 和 `input_dropout`。用 `operator_kwargs__K` 只搜索 SGC 的传播步数，其他算子配置沿用模型初值。 |
| 早停与选模 | 早停监控验证损失。相对上次重置计数时的损失，累计下降超过 `early_stopping_min_delta` 才重置计数，最终恢复实际损失最低轮次；再用所选指标比较各候选。 |

有时间字段时，先按业务观察时点划分，再构造各分区中当时可见的消息边。选定参数后，在留出的测试图上只做一次最终评估。同图直推可改传互斥的 `train_mask` 和 `val_mask`；测试节点可以参与可见拓扑中的消息传递，测试标签不参与搜索。

### 导出固定留出报告

Python 与 Web 使用同一个固定留出搜索入口。下面的脚本演示一次独立图搜索，测试图始终留到生成报告时使用。

```python
from hscredit import GraphSAGE, GraphData, auto_model_report
import numpy as np

train = GraphData(np.eye(6), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1, 0, 1])
valid = GraphData(np.ones((4, 6)), [[0, 1], [1, 2]], y=[0, 1, 0, 1])
test = GraphData(np.ones((3, 6)), [[0], [1]], y=[1, 0, 1])
best = GraphSAGE(max_epochs=3, random_state=42, loss="brier_loss").tune(
    train, eval_set=valid, search_space={"hidden_dim": [4, 8]}, metric="log_loss"
)
print(best.search_results_, best.best_params_, best.search_score_)
report = auto_model_report(best, datasets={"训练": train, "验证": valid, "测试": test}, verbose=False)
report.to_excel("图模型报告.xlsx", max_n_bins=5, mode="strict")
```

同图训练按原始消息图推理，掩码决定训练、验证和测试报告中各有哪些监督目标。绘制分箱、Lift、KS/ROC 和评分稳定性时沿用 ML 与 net 的 `ModelReport`。默认按训练分区拟合评分与特征分箱，其他分区复用边界。第一份数据请放训练集，或使用原生的 `train` 键。用 `get_metrics()` 读取按“统计项 × 数据集”横向比较的表，用 `summary()` 读取多层表头的摘要。

```python
from hscredit import auto_model_report

report = auto_model_report(
    model, datasets={"训练": graph, "验证": graph, "测试": graph},
    target_masks={"训练": train_mask, "验证": valid_mask, "测试": test_mask},
    metrics=["accuracy", "f1", "logloss"], n_jobs=1, verbose=False,
)
print(report.get_metrics())
print(report.get_bin_table("测试", max_n_bins=5))
print(report.get_prediction_summary())
print(report.get_hard_samples("测试"))
result = report.to_excel("节点模型报告.xlsx", max_n_bins=5, mode="strict", return_result=True)
```

**工作簿章节。** 目录、基本信息、模型性能、入模变量分析、稳定性分析、模型参数、模型部署需求及训练与调参过程共用标准模板。图任务分析页展示各分区的预测表现。二分类按报告正类统计命中、漏判、误报和正确判负的数量，并列出正类概率范围。多分类按实际类别列出预测去向、样本数及其在该实际类别中的占比。固定验证集搜索返回的已拟合实例保有候选参数、验证得分和学习曲线。[模型报告 API](../api/report.rst)

**难样本。** 从图任务分析页可跳到节点、候选边、子图或整图的难样本。各分区分别取最多 5 个漏判和 5 个误报。实际为正、预测为负的样本按负类概率降序，实际为负、预测为正的样本按正类概率降序。概率相同时沿用原图目标顺序。多分类以 `report_class` 为正类，其余类别的概率合计为负类概率，预测类别沿用模型的最大概率判定。某一方向没有误判时，该方向为零条。仅提供类别或连续分数时，图任务分析页说明缺少概率的原因。传入 `loc_cols="订单号"` 可按订单号定位，候选边还会显示端点。

**变量与分数。** 节点任务默认展示目标类型的原始节点特征，边任务按候选边的顺序提取两端特征及对齐的边属性。子图、整图默认展示分类头实际接收的表示。其他任务也可指定 `feature_view="embedding"`，或用 `features` 选择分析字段。部署页说明线上所需的原始图输入。二分类默认使用类别 1 的概率；多分类用 `report_class` 指定正类，缺省为 0。标准风控章节使用该类概率和“属于该类”的二值标签，图任务附页使用完整的概率矩阵和模型的原始决策。图标签中的 -1 或 NaN 按缺失处理，先取掩码再执行标签策略。二分类沿用标准报告的缺失和剔灰配置，多分类可选择剔除缺失或报错。原生表格 SHAP 需要逐行扰动特征，图任务通过拓扑和表示图查看结构。

**业务字段。** `target_frames={"训练": train_info, "验证": valid_info, "测试": test_info}` 可携带订单编号、日期、分组、金额、目标或逾期字段。每份表按传入图的原始目标顺序排列，掩码会同步筛选标签、分数、权重和业务字段。例如 `report.to_excel(save, date="放款日", amount="放款金额", group="渠道", loc_cols="订单号")` 生成对应的分月、金额、分群和部署用例。实际样本统计与 `show_weighted_metrics=True` 的加权对照分列展示。`include_sample_records=False` 关闭部署样例和难样本，`with_plots` 控制评估配图与交互文件。

## Web 工作台

在「数据管理 → 导入数据集 → 图数据集」载入俱乐部示例或上传 UTF-8 JSON。点击「创建图建模流程」，画布会绑定当前图版本，并接好划分、搜索、训练和报告节点。搜索节点的 `candidates` 接受参数到候选列表的映射。训练节点按固定验证集选参，测试目标留给最终报告。运行完成后可以预览 Excel，下载模型、交互 HTML 和回放脚本。

图文件最外层提供 `task` 和 `graph`。可在同一层加入 `target_frame`，以列到数组的映射或记录列表提供逐目标金额、日期、分组、权重等业务字段。画布按划分同步选取这些行，并在部署样例中保留源数据目标编号。图报告节点可选择分析变量、正类、分箱方法和业务字段。同构图在 `graph` 中提供二维数值 `x` 和两行整数 `edge_index`。节点标签使用 `y`，边任务使用 `edge_y` 与可选的 `edge_label_index`，整图或子图使用 `y` 与 `batch` 或 `subgraph_batch`。下面的代码生成一份可导入的完整文件。

```python
import json
from pathlib import Path
from hscredit.web.graph_datasets import karate_dataset

Path("俱乐部.json").write_text(json.dumps(karate_dataset(), ensure_ascii=False), encoding="utf-8")
```

异构图使用 `x_dict` 和 `edge_index_dict`，关系键写作 `客户__使用__设备`。节点任务在顶层指定 `target_type`，标签写入 `graph.y_dict`。边任务在顶层指定 `target_edge_type=["客户","使用","设备"]`，监督对象使用 `edge_y_dict` 与可选的 `edge_label_index_dict`。整图和子图使用 `batch_dict` 或 `subgraph_batch_dict`。

划分节点的「按任务选择」对节点和边使用直推，对独立图使用归纳。归纳模式在每份分区内重排节点、消息边和候选边。子图提供父图编号时按父图整体留出；同一母图的重叠成员通过 `subgraph_index` 导入，默认直推。数据自带的训练、验证或测试掩码优先保留，缺少的分区从剩余目标划分。

当前训练和推理按传入的整张消息图执行。多个独立图可使用 PyG Batch 合并。完整的数据准备、选参、拟合、绘图与报告见 [19 个独立实验](../../examples/06_graph_models.ipynb)。公开基准的单次固定划分结果可在对应单元的测试报告中查看。[PyG 安装方式](https://pytorch-geometric.readthedocs.io/en/latest/notes/installation.html) · [异构图数据](https://pytorch-geometric.readthedocs.io/en/latest/tutorial/heterogeneous.html)
