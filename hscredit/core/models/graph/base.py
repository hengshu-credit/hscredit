"""同构与异构图分类模型的统一训练、任务头和生命周期。"""

from copy import deepcopy
from numbers import Integral, Real

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from ....exceptions import DependencyError, ValidationError
from .._lifecycle import record_training
from ..base import BaseRiskModel
from .data import GraphData, HeteroGraphData, _numpy_metadata, as_graph_data
from ._layers import build_heterogeneous_encoder, build_homogeneous_encoder


class BaseGraphModel(BaseRiskModel):
    """全批训练一个 PyG 编码器和一个线性分类头。图结构决定节点之间如何传播信息，task 决定哪些对象各贡献一行损失。

    **参数**

    :param architecture: 同构图编码器名称，如 graphsage（默认）、gine、gps、polynormer。异构图可用 hgt 或 han。
    :param task: node（默认）、edge、subgraph 或 graph。子图和整图对其所属节点做均值池化。
    :param graph_type: auto（默认）接受两种图容器，也可用 homogeneous 或 heterogeneous 校验输入类型。
    :param mode: inductive（默认）用于独立新图，transductive 用于同图留出，deductive 是后者的参数别名。数据划分和可见拓扑由调用者提供。
    :param hidden_dim: 节点表示宽度，默认 64。HGT、HAN 和 GPS 的多头宽度需整除 heads。
    :param num_layers: 外层编码层或模块数，默认 2。SGFormer 和 Polynormer 的内部深度另外由 operator_kwargs 指定。
    :param dropout: 编码层之间的丢弃概率，范围 [0, 1)，默认 0.1。部分注意力算子也使用该值。
    :param residual: 默认 False。开启后在输入与输出形状相同的层上添加残差。
    :param normalization: none（默认）、batch 或 layer。异构图按节点类型归一化。
    :param input_dropout: 输入特征或投影表示的丢弃概率，默认 0。
    :param heads: 注意力头数，默认 1。仅注意力架构使用。
    :param num_classes: 类别数量 C，默认 2，合法标签为 0 到 C-1。
    :param target_type: 异构节点分类的目标类型；只有一个带标签类型时可自动识别。无标签推理时可在构造器中固定。
    :param target_edge_type: 异构边分类的关系三元组。只有一种监督关系时可自动识别。
    :param learning_rate: 优化器学习率，须大于 0，默认 0.001。
    :param weight_decay: 优化器权重衰减，默认 0.00001。
    :param max_epochs: 最多训练轮数，默认 100。
    :param early_stopping_rounds: 验证损失连续未改善多少轮后早停，默认 20，None 关闭。
    :param validation_fraction: 缺少显式划分时，从至少五个目标中随机留出验证目标的比例，默认 0.2。0 表示全部用于训练。
    :param device: auto 优先使用 CUDA，也可指定 cpu 或 cuda:0。
    :param target: 兼容基础模型的目标名称配置。图训练读取图标签字段或 fit 的 y。
    :param eval_metric: 外部评估集的最终指标，可选 accuracy、f1，二分类另支持 auc。默认记录准确率，早停依据验证损失。
    :param random_state: 固定留出、网络初始化和训练 dropout 的随机种子。
    :param verbose: 是否逐轮输出中文损失，默认 False。
    :param history_policy: 训练历史保留策略，取 summary（默认）、diagnostics 或 full。
    :param max_history: 最多保留的训练修订数，默认 20。
    :param loss: None 使用二分类 BCE 或多分类交叉熵。也可指定损失名称、可分解的二分类 BaseLoss、PyTorch 损失模块或可微张量函数。
    :param loss_params: 传给损失名称、模块类或函数的参数。使用样本权重时须返回逐目标损失。
    :param label_smoothing: 内置多分类交叉熵的标签平滑系数，范围 [0, 1)，默认 0。
    :param class_weight: 长度 C 的正权重。内置 BCE 使用正负类权重比，内置多分类交叉熵使用逐类权重。
    :param optimizer: adamw（默认）、adam、sgd、rmsprop、adagrad 或适配普通 step() 的 PyTorch 优化器类。
    :param optimizer_params: 优化器额外参数，学习率和衰减分别使用 learning_rate 与 weight_decay。
    :param pooling: 子图、整图读出方式。mean 按节点平均，sum 保留规模效应，max 按通道取最大值。
    :param gradient_clip_norm: 可选的全局梯度 L2 范数上限，在每次优化器更新前裁剪。
    :param operator_kwargs: 编码器专属参数字典，例如 GINE 的 edge_dim、GPS 的 attn_type 或 GravNet 的 k。

    **属性**

    :ivar classes_: 概率的列顺序，从 0 到 num_classes-1。
    :ivar graph_type_: 拟合时实际使用的图类型。
    :ivar learning_mode_: 规范化后的学习模式。
    :ivar embedding_dim_: 节点或池化表示的宽度。
    :ivar train_mask_: 当前 fit 实际使用的训练目标掩码。
    :ivar loss_fn_: 实际训练使用的损失对象。
    :ivar optimizer_: 本次拟合为编码器和任务头创建的优化器。

    **输出结果**

    实例提供 fit、predict、predict_proba、get_embeddings 和 model_report。

    **参考引用**

    `PyG 神经网络 <https://pytorch-geometric.readthedocs.io/en/2.7.0/modules/nn.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import GraphSAGE
    >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
    >>> model.predict_proba(graph).shape
    (4, 2)
    """

    artifact_kind = "图风险模型"
    _supports_native_feature_importance = False
    is_graph_model = True

    def __init__(
        self,
        architecture="graphsage",
        task="node",
        graph_type="auto",
        mode="inductive",
        hidden_dim=64,
        num_layers=2,
        dropout=0.1,
        residual=False,
        normalization="none",
        input_dropout=0.0,
        heads=1,
        num_classes=2,
        target_type=None,
        target_edge_type=None,
        learning_rate=0.001,
        weight_decay=0.00001,
        max_epochs=100,
        early_stopping_rounds=20,
        validation_fraction=0.2,
        device="auto",
        target=None,
        eval_metric=None,
        random_state=None,
        verbose=False,
        history_policy="summary",
        max_history=20,
        loss=None,
        loss_params=None,
        label_smoothing=0.0,
        class_weight=None,
        optimizer="adamw",
        optimizer_params=None,
        operator_kwargs=None,
        gradient_clip_norm=None,
        pooling="mean",
    ):
        super().__init__(
            objective="binary" if int(num_classes) == 2 else "multiclass",
            eval_metric=eval_metric,
            target=target,
            early_stopping_rounds=early_stopping_rounds,
            validation_fraction=validation_fraction,
            random_state=random_state,
            n_jobs=1,
            verbose=verbose,
            history_policy=history_policy,
            max_history=max_history,
        )
        self.architecture = architecture
        self.task = task
        self.graph_type = graph_type
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.residual = residual
        self.normalization = normalization
        self.input_dropout = input_dropout
        self.heads = heads
        self.num_classes = num_classes
        self.target_type = target_type
        self.target_edge_type = target_edge_type
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.device = device
        self.loss = loss
        self.loss_params = loss_params
        self.label_smoothing = label_smoothing
        self.class_weight = class_weight
        self.optimizer = optimizer
        self.optimizer_params = optimizer_params
        self.operator_kwargs = operator_kwargs
        self.gradient_clip_norm = gradient_clip_norm
        self.pooling = pooling

    @property
    def _estimator_type(self):
        return "classifier"

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags

    _graph_parameters = (
        "architecture",
        "task",
        "graph_type",
        "mode",
        "hidden_dim",
        "num_layers",
        "dropout",
        "residual",
        "normalization",
        "input_dropout",
        "heads",
        "num_classes",
        "target_type",
        "target_edge_type",
        "learning_rate",
        "weight_decay",
        "max_epochs",
        "early_stopping_rounds",
        "validation_fraction",
        "device",
        "target",
        "eval_metric",
        "random_state",
        "verbose",
        "history_policy",
        "max_history",
        "loss",
        "loss_params",
        "label_smoothing",
        "class_weight",
        "optimizer",
        "optimizer_params",
        "operator_kwargs",
        "gradient_clip_norm",
        "pooling",
    )

    def get_params(self, deep=True):
        """读取构造参数，供 sklearn 克隆或显式参数搜索使用。

        **参数**

        :param deep: 默认 True，展开提供 get_params 的损失或优化器对象的嵌套参数。

        **输出结果**

        :return: 参数名到配置值的字典。

        **参考引用**

        :class:`~hscredit.core.models.graph.BaseGraphModel`。

        **参考样例**

        >>> from hscredit import GCN
        >>> GCN(hidden_dim=16).get_params()["hidden_dim"]
        16
        """
        params = {name: getattr(self, name, None) for name in self._graph_parameters}
        if deep:
            for name in ("loss", "optimizer"):
                value = params.get(name)
                if hasattr(value, "get_params"):
                    params.update({f"{name}__{key}": item for key, item in value.get_params().items()})
        return params

    def set_params(self, **params):
        """按参数名更新模型配置，可在下一次拟合前调整网络或训练方法。

        **参数**

        :param params: 构造参数关键字；带 set_params 的损失或优化器可用双下划线设置子参数。

        **输出结果**

        :return: 当前模型实例。

        **参考引用**

        :class:`~hscredit.core.models.graph.BaseGraphModel`。

        **参考样例**

        >>> from hscredit import GCN
        >>> model = GCN().set_params(hidden_dim=16, optimizer="sgd")
        """
        for name, value in params.items():
            root = name.split("__", 1)[0]
            if name in self._graph_parameters:
                setattr(self, name, value)
            elif root in {"loss", "optimizer"} and hasattr(getattr(self, root, None), "set_params"):
                getattr(self, root).set_params(**{name.split("__", 1)[1]: value})
            else:
                raise ValidationError(f"未知图模型参数: {name}")
        return self

    def _validate_options(self):
        if self.task not in {"node", "edge", "subgraph", "graph"}:
            raise ValidationError("task 必须为 node、edge、subgraph 或 graph")
        if self.graph_type not in {"auto", "homogeneous", "heterogeneous"}:
            raise ValidationError("graph_type 必须为 auto、homogeneous 或 heterogeneous")
        if self.mode not in {"inductive", "transductive", "deductive"}:
            raise ValidationError("mode 必须为 inductive、transductive 或 deductive")
        if isinstance(self.hidden_dim, bool) or not isinstance(self.hidden_dim, Integral) or self.hidden_dim < 1:
            raise ValidationError("hidden_dim 必须为正整数")
        if isinstance(self.num_layers, bool) or not isinstance(self.num_layers, Integral) or self.num_layers < 1:
            raise ValidationError("num_layers 必须为正整数")
        if isinstance(self.num_classes, bool) or not isinstance(self.num_classes, Integral) or self.num_classes < 2:
            raise ValidationError("num_classes 必须为不小于2的整数")
        if isinstance(self.heads, bool) or not isinstance(self.heads, Integral) or self.heads < 1:
            raise ValidationError("heads 必须为正整数")
        if not isinstance(self.dropout, Real) or not 0 <= self.dropout < 1:
            raise ValidationError("dropout 必须在 [0, 1) 范围内")
        if not isinstance(self.residual, (bool, np.bool_)):
            raise ValidationError("residual 必须为布尔值")
        if self.normalization not in {"none", "batch", "layer"}:
            raise ValidationError("normalization 必须为 none、batch 或 layer")
        if not isinstance(self.input_dropout, Real) or not 0 <= self.input_dropout < 1:
            raise ValidationError("input_dropout 必须在 [0, 1) 范围内")
        if not isinstance(self.label_smoothing, Real) or not 0 <= self.label_smoothing < 1:
            raise ValidationError("label_smoothing 必须在 [0, 1) 范围内")
        if self.class_weight is not None:
            weights = np.asarray(self.class_weight, dtype=float)
            if weights.shape != (self.num_classes,) or not np.isfinite(weights).all() or np.any(weights <= 0):
                raise ValidationError("class_weight 必须是长度为 num_classes 的正数数组")
        if not isinstance(self.learning_rate, Real) or not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValidationError("learning_rate 必须为正的有限数")
        if not isinstance(self.weight_decay, Real) or not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValidationError("weight_decay 必须为非负有限数")
        if isinstance(self.max_epochs, bool) or not isinstance(self.max_epochs, Integral) or self.max_epochs < 1:
            raise ValidationError("max_epochs 必须为正整数")
        if self.early_stopping_rounds is not None and (isinstance(self.early_stopping_rounds, bool) or not isinstance(self.early_stopping_rounds, Integral) or self.early_stopping_rounds < 1):
            raise ValidationError("early_stopping_rounds 必须为正整数或 None")
        if not isinstance(self.validation_fraction, Real) or not 0 <= self.validation_fraction < 1:
            raise ValidationError("validation_fraction 必须在 [0, 1) 范围内")
        if self.loss_params is not None and not isinstance(self.loss_params, dict):
            raise ValidationError("loss_params 必须是字典或 None")
        if self.operator_kwargs is not None and not isinstance(self.operator_kwargs, dict):
            raise ValidationError("operator_kwargs 必须是字典或 None")
        if self.pooling not in {"mean", "sum", "max"}:
            raise ValidationError("pooling 必须为 mean、sum 或 max")
        if self.gradient_clip_norm is not None and (not isinstance(self.gradient_clip_norm, Real) or not np.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0):
            raise ValidationError("gradient_clip_norm 必须为有限正数")
        if self.mode == "deductive":
            self.learning_mode_ = "transductive"
        else:
            self.learning_mode_ = self.mode
        self.objective_ = "binary" if self.num_classes == 2 else "multiclass"
        self.classes_ = np.arange(self.num_classes)

    @staticmethod
    def _to_tensor(value, *, dtype=None, device=None):
        import torch

        if value is None:
            return None
        if isinstance(value, dict):
            return {key: BaseGraphModel._to_tensor(item, dtype=dtype, device=device) for key, item in value.items()}
        if isinstance(value, torch.Tensor):
            result = value.to(device=device)
            return result if dtype is None else result.to(dtype=dtype)
        array = np.asarray(value)
        if dtype is None:
            return torch.as_tensor(array, device=device)
        return torch.as_tensor(array, dtype=dtype, device=device)

    def _prepare_graph(self, graph):
        """校验并转换图数据；具体框架只在数据转换或编码器构造时导入。"""
        graph = as_graph_data(graph)
        try:
            import torch
        except ImportError as exc:
            raise DependencyError('图模型训练需要 torch，请安装 pip install "hscredit[graph]"') from exc
        if self.graph_type == "homogeneous" and isinstance(graph, HeteroGraphData):
            raise ValidationError("graph_type='homogeneous' 不接受异构图")
        if self.graph_type == "heterogeneous" and isinstance(graph, GraphData):
            raise ValidationError("graph_type='heterogeneous' 需要 HeteroGraphData")
        if isinstance(graph, GraphData):
            x = self._to_tensor(graph.x, dtype=torch.float32)
            if x.ndim != 2 or x.shape[0] == 0 or not torch.isfinite(x).all():
                raise ValidationError("节点特征必须是非空且有限的二维数值矩阵")
            edge_index = self._to_tensor(graph.edge_index, dtype=torch.long)
            if edge_index.shape[0] != 2 or edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= x.shape[0]):
                raise ValidationError("edge_index 必须引用存在的节点")
            edge_attr = None if graph.edge_attr is None else self._to_tensor(graph.edge_attr, dtype=torch.float32)
            if edge_attr is not None and edge_attr.ndim == 1:
                edge_attr = edge_attr.unsqueeze(-1)
            return graph, {"x": x, "edge_index": edge_index, "edge_attr": edge_attr}
        x_dict = {name: self._to_tensor(value, dtype=torch.float32) for name, value in graph.x_dict.items()}
        if not any(value.size(0) for value in x_dict.values()) or any(value.ndim != 2 or value.shape[1] == 0 or not torch.isfinite(value).all() for value in x_dict.values()):
            raise ValidationError("异构图需要至少一个节点，每种类型须有有限的二维特征")
        edge_index_dict = {}
        for edge_type, value in graph.edge_index_dict.items():
            edge_index = self._to_tensor(value, dtype=torch.long)
            src_type, _, dst_type = edge_type
            if edge_index.shape[0] != 2 or edge_index.numel() and (edge_index.min() < 0 or edge_index[0].max() >= x_dict[src_type].shape[0] or edge_index[1].max() >= x_dict[dst_type].shape[0]):
                raise ValidationError(f"关系 {edge_type!r} 的 edge_index 引用了不存在的节点")
            edge_index_dict[edge_type] = edge_index
        edge_attr_dict = {edge_type: self._to_tensor(value, dtype=torch.float32) for edge_type, value in graph.edge_attr_dict.items()}
        for edge_type, value in edge_attr_dict.items():
            if value.ndim == 1:
                edge_attr_dict[edge_type] = value.unsqueeze(-1)
        return graph, {"x_dict": x_dict, "edge_index_dict": edge_index_dict, "edge_attr_dict": edge_attr_dict}

    def _target_type_for(self, graph):
        if isinstance(graph, GraphData):
            return None
        if self.task != "node":
            return None
        target_type = self.target_type or getattr(self, "target_type_", None)
        if target_type is not None:
            if target_type not in graph.x_dict:
                raise ValidationError(f"target_type {self.target_type!r} 不在异构图节点类型中")
            return target_type
        if graph.y_dict and len(graph.y_dict) == 1:
            return next(iter(graph.y_dict))
        raise ValidationError("异构节点任务需要显式 target_type 或只有一种带标签的节点类型")

    def _target_edge_type_for(self, graph):
        if isinstance(graph, GraphData):
            return None
        target_edge_type = self.target_edge_type or getattr(self, "target_edge_type_", None)
        if target_edge_type is not None:
            edge_type = HeteroGraphData._edge_type(target_edge_type)
            if edge_type not in graph.edge_index_dict:
                raise ValidationError(f"target_edge_type {edge_type!r} 不在异构图关系中")
            return edge_type
        candidates = graph.edge_label_index_dict or graph.edge_y_dict or {}
        if len(candidates) == 1:
            return next(iter(candidates))
        raise ValidationError("异构边任务需要显式 target_edge_type 或只有一种带标签的关系")

    def _raw_target_labels(self, graph, y):
        """按任务读取完整标签；训练与报告分别应用其掩码和有效标签策略。"""
        target_type = self._target_type_for(graph)
        if isinstance(graph, HeteroGraphData):
            if self.task == "node":
                labels = y if y is not None else (graph.y_dict or {}).get(target_type)
            elif self.task == "edge":
                edge_type = self._target_edge_type_for(graph)
                labels = y if y is not None else (graph.edge_y_dict or {}).get(edge_type)
            else:
                labels = y if y is not None else graph.y
        elif self.task == "edge":
            labels = y if y is not None else graph.edge_y
        else:
            labels = y if y is not None else graph.y
        if labels is None:
            raise ValidationError("图数据缺少监督标签，请通过 y 或数据对象的 y/edge_y/y_dict 提供")
        labels = _numpy_metadata(labels)
        if labels.ndim == 2 and labels.shape[1] == 1:
            labels = labels[:, 0]
        if labels.ndim != 1 or len(labels) != self._target_count(graph):
            raise ValidationError("监督标签必须是一维且与任务目标数量等长")
        return labels

    def _labels(self, graph, y, mask=None):
        labels = self._raw_target_labels(graph, y)
        selected = labels if mask is None else labels[mask]
        if selected.dtype.kind not in "biuf" or not np.isfinite(selected).all() or not np.equal(selected, np.floor(selected)).all() or np.any(selected < 0) or np.any(selected >= self.num_classes):
            raise ValidationError("选中目标的分类标签必须是 [0, num_classes) 范围内的有限整数")
        if mask is None:
            return selected.astype(np.int64)
        result = np.zeros(len(labels), dtype=np.int64)
        result[mask] = selected
        return result

    def _target_count(self, graph):
        if isinstance(graph, HeteroGraphData):
            if self.task == "node":
                return int(graph.x_dict[self._target_type_for(graph)].shape[0])
            if self.task == "edge":
                edge_type = self._target_edge_type_for(graph)
                index = (graph.edge_label_index_dict or {}).get(edge_type, graph.edge_index_dict[edge_type])
                return int(index.shape[1])
            batch_dict = graph.subgraph_batch_dict if self.task == "subgraph" else graph.batch_dict
            if not batch_dict:
                return 1
            return max((int(np.max(value)) + 1 for value in batch_dict.values() if len(value)), default=0)
        if self.task == "node":
            return graph.num_nodes
        if self.task == "edge":
            return graph.target_index.shape[1]
        if self.task == "subgraph" and graph.subgraph_index is not None:
            return int(graph.subgraph_index[1].max()) + 1
        index = graph.subgraph_batch if self.task == "subgraph" else graph.batch
        if index is None:
            return 1
        return int(np.max(index)) + 1 if len(index) else 0

    def _mask(self, graph, name, count, *, override=None):
        if override is not None:
            mask = _numpy_metadata(override).astype(bool, copy=False)
        elif isinstance(graph, HeteroGraphData):
            if self.task == "node":
                masks = getattr(graph, f"{name}_mask_dict") or {}
                mask = masks.get(self._target_type_for(graph))
            elif self.task == "edge":
                masks = getattr(graph, f"{name}_edge_mask_dict") or {}
                mask = masks.get(self._target_edge_type_for(graph))
            else:
                mask = getattr(graph, f"{name}_mask", None)
        else:
            mask = getattr(graph, f"{name}_mask")
        if mask is None:
            return None
        mask = _numpy_metadata(mask).astype(bool, copy=False)
        if mask.shape != (count,):
            raise ValidationError(f"{name}_mask 必须与任务目标数量等长")
        return mask

    def _partition(self, graph, train_mask, val_mask, external=False, seed=None):
        count = self._target_count(graph)
        train = self._mask(graph, "train", count, override=train_mask)
        valid = self._mask(graph, "val", count, override=val_mask)
        test = self._mask(graph, "test", count)
        available = np.ones(count, dtype=bool) if test is None else ~test
        if valid is not None and np.any(valid & ~available):
            raise ValidationError("val_mask 与 test_mask 的监督目标必须互斥")
        if valid is not None:
            available &= ~valid
        if train is None:
            train = available.copy()
            indices = np.flatnonzero(train)
            if valid is None and not external and self.validation_fraction > 0 and len(indices) >= 5:
                size = min(len(indices) - 1, max(1, round(len(indices) * self.validation_fraction)))
                chosen = np.random.default_rng(seed).choice(indices, size, replace=False)
                valid = np.zeros(count, dtype=bool)
                valid[chosen] = True
                train[chosen] = False
        elif np.any(train & ~available):
            raise ValidationError("train_mask 与 val_mask、test_mask 的监督目标必须互斥")
        if not train.any():
            raise ValidationError("train_mask 至少需要一个训练目标")
        return train, valid

    def _edge_head_attributes(self, graph, tensors, edge_type=None):
        """仅对齐同一批有序边的属性，独立候选关系仅使用两端的表示。"""
        import torch

        if edge_type is None:
            attributes, topology, targets = tensors["edge_attr"], tensors["edge_index"], graph.edge_label_index
        else:
            attributes = tensors["edge_attr_dict"].get(edge_type)
            topology = tensors["edge_index_dict"][edge_type]
            targets = (graph.edge_label_index_dict or {}).get(edge_type)
        if attributes is None or targets is None:
            return attributes
        targets = self._to_tensor(targets, dtype=torch.long, device=topology.device)
        return attributes if torch.equal(topology, targets) else None

    def _edge_representation(self, source, target, attributes):
        import torch

        parts = [source, target]
        if self.edge_attr_dim_:
            if attributes is None:
                attributes = source.new_zeros((len(source), self.edge_attr_dim_))
            elif attributes.shape != (len(source), self.edge_attr_dim_):
                raise ValidationError("推理边属性宽度与训练时不一致")
            parts.append(attributes)
        return torch.cat(parts, dim=-1)

    def _task_representation(self, graph, tensors, embeddings):
        import torch

        if isinstance(graph, HeteroGraphData):
            if self.task == "node":
                return embeddings[self._target_type_for(graph)]
            if self.task == "edge":
                edge_type = self._target_edge_type_for(graph)
                edge_index = (graph.edge_label_index_dict or {}).get(edge_type, graph.edge_index_dict[edge_type])
                edge_index = self._to_tensor(edge_index, dtype=torch.long, device=self.device_)
                source_type, _, target_type = edge_type
                source = embeddings[source_type][edge_index[0]]
                target = embeddings[target_type][edge_index[1]]
                edge_attr = self._edge_head_attributes(graph, tensors, edge_type)
                return self._edge_representation(source, target, edge_attr)
            batch_dict = graph.subgraph_batch_dict if self.task == "subgraph" else graph.batch_dict
            return self._pool_heterogeneous(embeddings, batch_dict)
        if self.task == "node":
            return embeddings
        if self.task == "edge":
            edge_index = self._to_tensor(graph.target_index, dtype=torch.long, device=self.device_)
            source, target = embeddings[edge_index[0]], embeddings[edge_index[1]]
            edge_attr = self._edge_head_attributes(graph, tensors)
            return self._edge_representation(source, target, edge_attr)
        if self.task == "subgraph" and graph.subgraph_index is not None:
            nodes, groups = self._to_tensor(graph.subgraph_index, dtype=torch.long, device=self.device_)
            return self._pool(embeddings[nodes], groups)
        group = graph.subgraph_batch if self.task == "subgraph" else graph.batch
        return self._pool(embeddings, group)

    def _pool(self, embeddings, group):
        from torch_geometric.utils import scatter

        index = embeddings.new_zeros(len(embeddings), dtype=self._torch_long()) if group is None else self._to_tensor(group, dtype=self._torch_long(), device=self.device_)
        return scatter(embeddings, index, dim=0, reduce=self.pooling)

    def _pool_heterogeneous(self, embeddings, batch_dict):
        import torch

        group = None if not batch_dict else torch.cat([self._to_tensor(batch_dict.get(k, np.zeros(len(value), dtype=np.int64)), dtype=torch.long, device=self.device_) for k, value in embeddings.items()])
        return self._pool(torch.cat(list(embeddings.values())), group)

    def _forward_logits(self, graph, tensors, *, target_embeddings=False):
        if self.architecture.lower() == "wlks":
            if "wl_features" not in tensors:
                tensors["wl_features"] = self._model.features(graph).to(self.device_)
            representation = self._model(tensors["wl_features"])
            return self._head(representation), representation
        if isinstance(graph, HeteroGraphData):
            embeddings = self._model(tensors["x_dict"], tensors["edge_index_dict"], tensors.get("edge_attr_dict"))
        else:
            group = graph.batch
            if group is None and self.task == "subgraph":
                group = graph.subgraph_batch
            batch = None if group is None else self._to_tensor(group, dtype=self._torch_long(), device=self.device_)
            x, edges = tensors["x"], tensors["edge_index"]
            if batch is not None and self.architecture.lower() in {"gps", "gravnet", "sgformer", "polynormer"} and (batch[1:] < batch[:-1]).any():
                order = batch.argsort(stable=True)
                inverse = order.argsort()
                embeddings = self._model(x[order], inverse[edges], tensors.get("edge_attr"), batch=batch[order])[inverse]
            else:
                embeddings = self._model(x, edges, tensors.get("edge_attr"), batch=batch)
        representation = self._task_representation(graph, tensors, embeddings)
        return self._head(representation), representation if target_embeddings else embeddings

    def _make_loss(self):
        from ..net._training import make_loss

        return make_loss(self, self.device_)

    def _loss_value(self, criterion, logits, labels, weight=None):
        import torch

        if self.num_classes == 2:
            expected = labels.float()
            values = criterion(logits.reshape(-1), expected.reshape(-1))
        else:
            values = criterion(logits, labels.long())
        if not isinstance(values, torch.Tensor):
            raise ValidationError("图模型损失必须返回 PyTorch 张量")
        if values.ndim > 0:
            if values.shape != labels.shape:
                raise ValidationError("逐目标损失形状必须为 (目标数,)")
            values = values.mean() if weight is None else (values * weight).sum() / weight.sum()
        elif weight is not None:
            raise ValidationError("带 sample_weight 的图模型自定义损失必须返回逐样本损失")
        if not torch.isfinite(values):
            raise ValidationError("图模型损失出现非有限值，请检查特征尺度或学习率")
        return values

    def _initialize_network(self, graph, tensors):
        import torch

        if self.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.device
        try:
            self.device_ = torch.device(device)
            torch.empty(0, device=self.device_)
        except (RuntimeError, ValueError, TypeError, AssertionError) as exc:
            raise ValidationError(f"无法使用训练设备 {device!r}") from exc
        if self.architecture.lower() == "wlks":
            if not isinstance(graph, GraphData) or self.task not in {"subgraph", "graph"}:
                raise ValidationError("WLKS 适用于同构图的子图或整图分类")
            from ._wlks import WLKernelEncoder

            self._model = WLKernelEncoder(graph, self.task, self.hidden_dim, self.num_layers, self.dropout, self.normalization, **(self.operator_kwargs or {})).to(self.device_)
            head_dim = self.hidden_dim
        elif isinstance(graph, GraphData):
            input_dim = int(tensors["x"].shape[1])
            operator_kwargs = dict(self.operator_kwargs or {})
            if self.architecture.lower() == "gine" and tensors.get("edge_attr") is not None:
                operator_kwargs.setdefault("edge_dim", int(tensors["edge_attr"].shape[-1]))
            if self.architecture.lower() == "gravnet":
                operator_kwargs["k"] = min(int(operator_kwargs.get("k", 8)), max(1, int(tensors["x"].shape[0]) - 1))
            degree_histogram = None
            if self.architecture.lower() == "pna":
                degree = torch.bincount(tensors["edge_index"][1], minlength=tensors["x"].shape[0])
                degree_histogram = torch.bincount(degree)
            self._model = build_homogeneous_encoder(
                self.architecture,
                input_dim,
                self.hidden_dim,
                self.num_layers,
                self.dropout,
                self.heads,
                operator_kwargs=operator_kwargs,
                degree_histogram=degree_histogram,
                residual=self.residual,
                normalization=self.normalization,
                input_dropout=self.input_dropout,
            ).to(self.device_)
            head_dim = self.hidden_dim
        else:
            if self.architecture.lower() not in {"hgt", "han", "relgnn"}:
                raise ValidationError("异构图 architecture 可选 hgt、han 或 relgnn")
            node_dims = {name: int(value.shape[1]) for name, value in tensors["x_dict"].items()}
            self._model = build_heterogeneous_encoder(
                node_dims,
                graph.node_types,
                graph.edge_types,
                self.hidden_dim,
                self.num_layers,
                self.dropout,
                self.heads,
                architecture=self.architecture,
                operator_kwargs=self.operator_kwargs,
                residual=self.residual,
                normalization=self.normalization,
                input_dropout=self.input_dropout,
            ).to(self.device_)
            head_dim = self.hidden_dim
        if self.task == "edge":
            edge_attr = self._edge_head_attributes(graph, tensors, self._target_edge_type_for(graph))
            self.edge_attr_dim_ = 0 if edge_attr is None else int(edge_attr.shape[-1])
            head_dim = self.hidden_dim * 2 + self.edge_attr_dim_
        output_dim = 1 if self.num_classes == 2 else self.num_classes
        try:
            self._head = torch.nn.Linear(head_dim, output_dim).to(self.device_)
            self.optimizer_ = self._make_optimizer()
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"图模型优化器参数无效: {exc}") from exc
        self.embedding_dim_ = self.hidden_dim
        self.native_params_ = {
            "architecture": self.architecture,
            "graph_type": "heterogeneous" if isinstance(graph, HeteroGraphData) else "homogeneous",
            "input_dim": head_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_classes": self.num_classes,
        }

    def _make_optimizer(self):
        from ..net._training import make_optimizer

        return make_optimizer(self, list(self._model.parameters()) + list(self._head.parameters()))

    @record_training
    def fit(self, graph, y=None, sample_weight=None, eval_set=None, train_mask=None, val_mask=None, *, eval_mask=None):
        """按任务目标训练分类器，为每个监督目标计算损失并按训练掩码归约。

        **参数**

        :param graph: :class:`~hscredit.core.models.graph.GraphData` 或 :class:`~hscredit.core.models.graph.HeteroGraphData`，也可传入 PyG 图。
        :param y: 可选，完整目标序列的一维整数标签。显式给出时优先于图内标签，包含掩码外的位置。
        :param sample_weight: 可选，按完整目标序列排列的非负有限权重，训练掩码内的权重之和须大于 0。
        :param eval_set: 可选的独立图、(图, y)、列表或具名字典。逐轮计算损失，并在恢复最优轮次后计算最终指标。
        :param train_mask: 可选，长度为目标数的训练掩码，覆盖图对象的训练掩码。
        :param val_mask: 可选，同图验证掩码，须与训练掩码互斥。早停优先监控该掩码，其次取首个外部评估集。
        :param eval_mask: 外部验证目标布尔向量，多份 eval_set 可提供按名称索引的掩码。

        **输出结果**

        :return: 已拟合的当前实例。训练曲线见 evals_result_。

        **参考引用**

        :class:`~hscredit.core.models.losses.TorchLossAdapter`、:meth:`~hscredit.core.models.graph.BaseGraphModel.predict_proba`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=2, validation_fraction=0)
        >>> trained = model.fit(graph, train_mask=[1, 1, 0, 0], val_mask=[0, 0, 1, 1])
        """
        self._validate_options()
        graph, tensors = self._prepare_graph(graph)
        import torch

        if self.random_state is None:
            return self._fit_prepared(graph, tensors, y, sample_weight, eval_set, train_mask, val_mask, eval_mask)
        with torch.random.fork_rng():
            torch.manual_seed(int(self.random_state))
            return self._fit_prepared(graph, tensors, y, sample_weight, eval_set, train_mask, val_mask, eval_mask)

    def _fit_prepared(self, graph, tensors, y, sample_weight, eval_set, train_mask, val_mask, eval_mask):
        self.target_type_ = None
        self.target_edge_type_ = None
        self.target_type_ = self._target_type_for(graph)
        if self.task == "edge" and isinstance(graph, HeteroGraphData):
            self.target_edge_type_ = self._target_edge_type_for(graph)
        external = self._normalise_eval_set(eval_set)
        train_mask, val_mask = self._partition(graph, train_mask, val_mask, bool(external), self.random_state)
        labels = self._labels(graph, y, train_mask if val_mask is None else train_mask | val_mask)
        count = len(labels)
        self.training_summary_["样本数"] = int(train_mask.sum())
        if sample_weight is None:
            weights = None
        else:
            weights = np.asarray(sample_weight, dtype=np.float32)
            if weights.shape != (count,) or not np.isfinite(weights).all() or np.any(weights < 0) or weights[train_mask].sum() <= 0:
                raise ValidationError("sample_weight 必须与任务目标等长、有限、非负且总和大于0")
            weights = self._to_tensor(weights, dtype=None)
        self._initialize_network(graph, tensors)
        # 初始化设备在构造网络后确定，输入张量也必须迁移到相同设备。
        tensors = {key: self._move_tensor(value) for key, value in tensors.items()}
        criterion = self._make_loss()
        if hasattr(criterion, "to"):
            criterion = criterion.to(self.device_)
        label_tensor = self._to_tensor(labels, dtype=self._torch_long(), device=self.device_)
        weight_tensor = None if weights is None else self._to_tensor(weights, dtype=self._torch_float(), device=self.device_)
        train_indices = self._to_tensor(np.flatnonzero(train_mask), dtype=self._torch_long(), device=self.device_)
        val_indices = None if val_mask is None or not val_mask.any() else self._to_tensor(np.flatnonzero(val_mask), dtype=self._torch_long(), device=self.device_)
        validation = []
        validation_targets = {}
        self._evals_result = {"train": {"损失": []}}
        for index, (name, (entry, target)) in enumerate(external):
            data, values = self._prepare_graph(entry)
            override = eval_mask[name] if isinstance(eval_mask, dict) else eval_mask
            mask = self._validation_targets(data, override)
            validation_targets[name] = mask
            actual = self._to_tensor(self._labels(data, target, mask)[mask], dtype=self._torch_long(), device=self.device_)
            selected = self._to_tensor(np.flatnonzero(mask), dtype=self._torch_long(), device=self.device_)
            key = f"validation_{index}"
            validation.append((key, data, self._move_tensor(values), selected, actual))
            self._evals_result[key] = {"损失": []}
        self.eval_names_ = [name for name, _ in external]
        best_state, best_loss, stale = None, np.inf, 0
        self.loss_fn_ = criterion
        for epoch in range(self.max_epochs):
            self._model.train()
            self._head.train()
            self.optimizer_.zero_grad()
            logits, _ = self._forward_logits(graph, tensors)
            loss = self._loss_value(criterion, logits[train_indices], label_tensor[train_indices], None if weight_tensor is None else weight_tensor[train_indices])
            loss.backward()
            if self.gradient_clip_norm is not None:
                from torch.nn.utils import clip_grad_norm_

                clip_grad_norm_([*self._model.parameters(), *self._head.parameters()], self.gradient_clip_norm, error_if_nonfinite=True)
            self.optimizer_.step()
            train_value = float(loss.detach().cpu())
            self._evals_result["train"]["损失"].append(train_value)
            self._model.eval()
            self._head.eval()
            monitored = None
            if val_indices is not None:
                with self._no_grad():
                    valid_logits, _ = self._forward_logits(graph, tensors)
                    monitored = float(self._loss_value(criterion, valid_logits[val_indices], label_tensor[val_indices]).detach().cpu())
                self._evals_result.setdefault("验证集", {"损失": []})["损失"].append(monitored)
            with self._no_grad():
                for key, data, values, selected, actual in validation:
                    output, _ = self._forward_logits(data, values)
                    value = float(self._loss_value(criterion, output[selected], actual).item())
                    self._evals_result[key]["损失"].append(value)
                    if monitored is None:
                        monitored = value
            if self.verbose:
                message = f"第 {epoch + 1} 轮，训练损失: {train_value:.6f}"
                if monitored is not None:
                    message += f"，验证损失: {monitored:.6f}"
                print(message)
            if monitored is not None and self.early_stopping_rounds is not None:
                if monitored < best_loss:
                    best_loss, stale = monitored, 0
                    best_state = self._snapshot_state()
                    self._best_iteration, self._best_score = epoch + 1, best_loss
                else:
                    stale += 1
                    if stale >= self.early_stopping_rounds:
                        break
            else:
                self._best_iteration, self._best_score = epoch + 1, train_value
        if best_state is not None:
            self._restore_state(best_state)
        self.graph_type_ = "heterogeneous" if isinstance(graph, HeteroGraphData) else "homogeneous"
        self.target_type_ = self._target_type_for(graph)
        self.train_mask_ = train_mask
        self.val_mask_ = val_mask
        self._fit_graph_schema(graph)
        self._is_fitted = True
        rows = []
        for name, (eval_graph, eval_y) in external:
            values = self.evaluate(eval_graph, eval_y, metrics=self.eval_metric or ["accuracy"], target_mask=validation_targets[name])
            rows.extend({"数据集": name, "指标": metric, "数值": value} for metric, value in values.items())
        self.eval_results_ = pd.DataFrame(rows, columns=["数据集", "指标", "数值"])
        return self

    def _validation_targets(self, graph, override):
        count = self._target_count(graph)
        mask = self._mask(graph, "val", count, override=override)
        test = self._mask(graph, "test", count)
        if mask is None:
            mask = np.ones(count, dtype=bool) if test is None else ~test
        if not mask.any() or (test is not None and np.any(mask & test)):
            raise ValidationError("外部验证集须有可用目标，并与 test_mask 互斥")
        return mask

    def tune(self, graph, y=None, *, search_space=None, metric="log_loss", train_mask=None, val_mask=None, eval_set=None, eval_mask=None, sample_weight=None, validation_weight=None):
        """在同一份验证目标上比较参数组合，返回已拟合的最佳模型。

        **参数**

        :param graph: 包含训练目标的同构图或异构图，支持原生 PyG 对象。
        :param y: 可选的显式训练标签。
        :param search_space: 参数名到非空候选序列的映射。空字典只训练当前配置。
        :param metric: log_loss 取最小值，accuracy 或 macro_f1 取最大值。
        :param train_mask: 只用这些位置计算梯度。数据自带的 test_mask 始终留给测试。
        :param val_mask: 同图验证目标。如果已有训练掩码，请同时指定验证目标或传入独立图。
        :param eval_set: 单份独立验证图或 (图, 标签)。与同图验证二选一。
        :param eval_mask: 从独立验证图中选择参与早停和打分的目标。
        :param sample_weight: 与训练图目标等长的逐样本权重。
        :param validation_weight: 与验证图目标等长的选模权重。同图默认复用 sample_weight。

        **输出结果**

        :return: 已拟合的最佳候选，best_params_ 和 search_score_ 对应固定验证指标，
            search_results_ 逐行保存每个组合的验证得分。各候选共用一次划分。

        **参考引用**

        :class:`sklearn.model_selection.ParameterGrid`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GCN, GraphData
        >>> g = GraphData(np.eye(6), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1, 0, 1])
        >>> best = GCN(max_epochs=1, random_state=3).tune(g, search_space={"hidden_dim": [4, 8]},
        ...     train_mask=[1, 1, 1, 1, 0, 0], val_mask=[0, 0, 0, 0, 1, 1])
        >>> len(best.search_results_)
        2
        """
        from sklearn.base import clone
        from sklearn.metrics import log_loss
        from sklearn.model_selection import ParameterGrid

        metric = str(metric).lower()
        if metric not in {"log_loss", "accuracy", "macro_f1"}:
            raise ValidationError("选模指标须为 log_loss、accuracy 或 macro_f1")
        space = {"learning_rate": [0.003, 0.01]} if search_space is None else search_space
        if not isinstance(space, dict) or set(space) & {"task", "num_classes", "target_type", "target_edge_type", "mode", "graph_type", "random_state", "validation_fraction"}:
            raise ValidationError("search_space 须为参数字典，各候选须使用相同的任务与划分")
        grid = ParameterGrid(space)
        template = clone(self)
        train_graph = as_graph_data(graph)
        template._validate_options()
        train, valid = template._partition(train_graph, train_mask, val_mask, eval_set is not None, self.random_state)
        valid_graph, valid_y = train_graph, y
        if eval_set is not None:
            if val_mask is not None or (valid is not None and valid.any()):
                raise ValidationError("搜索请选择同图 val_mask 或单份独立验证集")
            entries = template._normalise_eval_set(eval_set)
            if len(entries) != 1:
                raise ValidationError("图模型搜索需要一份固定的外部验证集")
            valid_graph, valid_y = entries[0][1]
            valid_graph = as_graph_data(valid_graph)
            if isinstance(train_graph, HeteroGraphData):
                template.target_type_ = template._target_type_for(train_graph)
                if self.task == "edge":
                    template.target_edge_type_ = template._target_edge_type_for(train_graph)
            selected = template._validation_targets(valid_graph, eval_mask)
        else:
            if eval_mask is not None or valid is None or not valid.any():
                raise ValidationError("搜索需要验证目标，请指定 val_mask、独立 eval_set 或启用自动留出")
            selected = valid
        truth = template._labels(valid_graph, valid_y, selected)[selected]
        weights = validation_weight if validation_weight is not None or eval_set is not None else sample_weight
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if weights.shape != selected.shape or not np.isfinite(weights).all() or (weights < 0).any() or weights[selected].sum() <= 0:
                raise ValidationError("选模权重须与验证目标等长、有限、非负且选中权重之和大于零")
            weights = weights[selected]
        rows, best, best_value = [], None, None
        for point in grid:
            model = clone(self).set_params(**point)
            model.fit(train_graph, y, sample_weight=sample_weight, train_mask=train, val_mask=valid, eval_set=eval_set, eval_mask=eval_mask)
            p = model.predict_proba(valid_graph)[selected].astype(float)
            if metric == "log_loss":
                score = log_loss(truth, p / p.sum(axis=1, keepdims=True), labels=model.classes_, sample_weight=weights)
            elif metric == "accuracy":
                score = accuracy_score(truth, p.argmax(axis=1), sample_weight=weights)
            else:
                score = f1_score(truth, p.argmax(axis=1), average="macro", sample_weight=weights, zero_division=0)
            score = float(score)
            if not np.isfinite(score):
                raise ValidationError("图模型验证指标必须为有限数")
            rows.append({**point, "指标": metric, "验证得分": score})
            if best is None or (score < best_value if metric == "log_loss" else score > best_value):
                best, best_value = model, score
                best.best_params_ = dict(point)
        best.search_results_ = pd.DataFrame(rows)
        best.search_score_ = best_value
        best.search_fit_revision_ = best.fit_revision_
        return best

    def _normalise_eval_set(self, eval_set):
        if eval_set is None:
            return []
        if isinstance(eval_set, dict) and "edge_index" not in eval_set and "edge_index_dict" not in eval_set:
            entries = list(eval_set.items())
        elif isinstance(eval_set, list):
            entries = [(f"验证集_{index}", value) for index, value in enumerate(eval_set)]
        else:
            entries = [("验证集", eval_set)]
        return [(str(name), entry if isinstance(entry, (list, tuple)) and len(entry) == 2 else (entry, None)) for name, entry in entries]

    def _fit_graph_schema(self, graph):
        self.n_features_in_ = sum(value.shape[1] for value in graph.x_dict.values()) if isinstance(graph, HeteroGraphData) else graph.x.shape[1]
        self.feature_names_in_ = np.asarray([f"节点特征_{index}" for index in range(self.n_features_in_)], dtype=object)

    def _move_tensor(self, value):
        if isinstance(value, dict):
            return {key: self._move_tensor(item) for key, item in value.items()}
        return value.to(self.device_) if hasattr(value, "to") else value

    @staticmethod
    def _torch_long():
        import torch

        return torch.long

    @staticmethod
    def _torch_float():
        import torch

        return torch.float32

    def _no_grad(self):
        import torch

        return torch.no_grad()

    def _snapshot_state(self):
        return {"model": {key: value.detach().cpu().clone() for key, value in self._model.state_dict().items()}, "head": {key: value.detach().cpu().clone() for key, value in self._head.state_dict().items()}}

    def _restore_state(self, state):
        self._model.load_state_dict(state["model"])
        self._head.load_state_dict(state["head"])

    def _inference(self, graph, *, target_embeddings=False):
        self._require_fitted()
        graph, tensors = self._prepare_graph(graph)
        tensors = {key: (None if value is None else self._to_tensor(value, dtype=None, device=self.device_)) for key, value in tensors.items()}
        self._model.eval()
        self._head.eval()
        with self._no_grad():
            logits, embeddings = self._forward_logits(graph, tensors, target_embeddings=target_embeddings)
        return graph, logits, embeddings

    def predict_proba(self, graph):
        """使用已训练的图编码器和任务头计算类别概率。

        **参数**

        :param graph: :class:`~hscredit.core.models.graph.GraphData` 或 :class:`~hscredit.core.models.graph.HeteroGraphData`，也可传入 PyG 图。 保持与训练图一致的特征宽度、关系定义和监督对象类型。

        **输出结果**

        :return: 浮点 ndarray，形状为 (目标数, num_classes)，列序见 classes_。二分类第 1 列为类别 1 的概率。

        **参考引用**

        :class:`~hscredit.core.models.graph.BaseGraphModel`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
        >>> np.testing.assert_allclose(model.predict_proba(graph).sum(axis=1), 1)
        """
        _, logits, _ = self._inference(graph)
        raw = logits.detach().cpu().numpy().astype(np.float64, copy=False)
        if self.num_classes == 2:
            positive = expit(raw.reshape(-1))
            return np.column_stack((1 - positive, positive))
        return softmax(raw, axis=1)

    def predict(self, graph):
        """取每个目标概率最大的类别。

        **参数**

        :param graph: 具有与训练相同特征结构的图，边任务按候选边顺序返回。

        **输出结果**

        :return: 形状 (目标数,) 的类别编号数组。

        **参考引用**

        :meth:`predict_proba`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
        >>> np.testing.assert_array_equal(model.predict(graph), model.predict_proba(graph).argmax(axis=1))
        """
        return self.classes_[np.argmax(self.predict_proba(graph), axis=1)]

    def transform(self, graph):
        """提取图编码器表示，供嵌入可视化或下游模型使用，get_embeddings 是同一入口。

        **参数**

        :param graph: :class:`~hscredit.core.models.graph.GraphData` 或 :class:`~hscredit.core.models.graph.HeteroGraphData`，也可传入 PyG 图。

        **输出结果**

        :return: 同构节点或边任务返回 (节点数, hidden_dim)，异构节点或边任务返回各类型节点矩阵字典。子图和整图任务返回 (组数, hidden_dim) 的池化表示，聚合方式由 pooling 决定。

        **参考引用**

        :func:`~hscredit.core.viz.plot_embeddings`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
        >>> model.transform(graph).shape
        (4, 8)
        """
        _, _, embeddings = self._inference(graph, target_embeddings=self.task in {"graph", "subgraph"})
        if isinstance(embeddings, dict):
            return {name: value.detach().cpu().numpy() for name, value in embeddings.items()}
        return embeddings.detach().cpu().numpy()

    get_embeddings = transform

    def get_target_embeddings(self, graph):
        """提取分类头实际使用的输入，顺序与 predict_proba 一致。

        **参数**

        :param graph: 同构或异构图，候选边通过 edge_label_index 或按关系的字典指定。

        **输出结果**

        :return: (目标数, 表示宽度) 的 NumPy 数组。边按源、目的拼接；图和子图按 pooling 读出。

        **参考引用**

        :meth:`~hscredit.core.models.graph.BaseGraphModel.predict_proba`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData, GraphSAGE
        >>> g = GraphData(np.eye(3), [[0, 1], [1, 2]], edge_y=[0, 1])
        >>> model = GraphSAGE(task="edge", hidden_dim=4, max_epochs=1).fit(g)
        >>> model.get_target_embeddings(g).shape
        (2, 8)
        """
        _, _, values = self._inference(graph, target_embeddings=True)
        return values.detach().cpu().numpy()

    def evaluate(self, graph, y=None, sample_weight=None, metrics=None, *, target_mask=None):
        """计算给定图全部监督目标的分类表现。

        **参数**

        :param graph: :class:`~hscredit.core.models.graph.GraphData` 或 :class:`~hscredit.core.models.graph.HeteroGraphData`，也可传入 PyG 图。
        :param y: 显式评估标签，省略时从图的对应任务标签字段读取。
        :param sample_weight: 可选，与目标数等长的评估权重。
        :param metrics: accuracy、f1、auc 的名称或列表。二分类默认 accuracy 和 auc，多分类默认 accuracy 和宏平均 f1。
        :param target_mask: 可选，只评估掩码选中的监督目标。

        **输出结果**

        :return: 指标名称到浮点数的字典。按掩码评估可在图报告中传 target_masks。

        **参考引用**

        :func:`~hscredit.report.auto_model_report`、:class:`~hscredit.report.GraphModelReport`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
        >>> metrics = model.evaluate(graph, metrics=["accuracy", "f1"])
        >>> sorted(metrics)
        ['F1', '准确率']
        """
        self._require_fitted()
        data = as_graph_data(graph)
        mask = np.ones(self._target_count(data), dtype=bool) if target_mask is None else self._mask(data, "评估", self._target_count(data), override=target_mask)
        if not mask.any():
            raise ValidationError("评估至少需要一个目标")
        labels = self._labels(data, y, mask)[mask]
        probabilities = self.predict_proba(data)[mask]
        predictions = np.argmax(probabilities, axis=1)
        weights = None if sample_weight is None else np.asarray(sample_weight)[mask]
        if metrics is None:
            metrics = ["accuracy", "auc" if self.num_classes == 2 else "f1"]
        requested = [metrics] if isinstance(metrics, str) else list(metrics)
        result = {}
        for metric in requested:
            name = str(metric).lower()
            if name == "accuracy":
                result["准确率"] = float(accuracy_score(labels, predictions, sample_weight=weights))
            elif name == "f1":
                result["F1"] = float(f1_score(labels, predictions, average="binary" if self.num_classes == 2 else "macro", sample_weight=weights, zero_division=0))
            elif name == "auc":
                if self.num_classes != 2:
                    raise ValidationError("多分类图任务请使用 accuracy 或 f1，AUC 目前仅支持二分类")
                result["AUC"] = float(roc_auc_score(labels, probabilities[:, 1], sample_weight=weights))
            else:
                raise ValidationError(f"不支持的图模型评估指标: {metric!r}")
        return result

    def score(self, graph, y=None, sample_weight=None):
        """按 sklearn 分类评分惯例计算准确率。

        **参数**

        :param graph: 待评估图。
        :param y: 可选，完整目标标签。
        :param sample_weight: 可选，按目标排列的评估权重。

        **输出结果**

        :return: float，预测正确的目标比例。

        **参考引用**

        :meth:`evaluate`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
        >>> assert model.score(graph) == model.evaluate(graph)["准确率"]
        """
        return self.evaluate(graph, y, sample_weight, metrics="accuracy")["准确率"]

    def predict_score(self, graph):
        """将类别 1 的概率线性映射为 0 到 1000 的分数，分数越高表示预测风险越低。

        **参数**

        :param graph: 输入二分类图模型的图对象。

        **输出结果**

        :return: 一维浮点数组，计算式为 1000 × (1 − P(y=1))。多分类模型调用时抛出 ValidationError。

        **参考引用**

        :meth:`predict_proba`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
        >>> np.testing.assert_allclose(model.predict_score(graph), 1000 * (1 - model.predict_proba(graph)[:, 1]))
        """
        if self.num_classes != 2:
            raise ValidationError("多分类图模型不提供风险评分")
        return 1000.0 * (1.0 - self.predict_proba(graph)[:, 1])

    def get_native_model(self):
        """读取实际执行消息传递的 PyTorch 编码器。

        **参数**

        无。

        **输出结果**

        :return: 已训练的 torch.nn.Module。分类头通过 get_task_head 获取。

        **参考引用**

        `PyG 神经网络 <https://pytorch-geometric.readthedocs.io/en/2.7.0/modules/nn.html>`_。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
        >>> encoder = model.get_native_model()
        """
        self._require_fitted()
        return self._model

    def get_task_head(self):
        """读取节点、候选边或池化表示后的线性分类层。

        **参数**

        无。

        **输出结果**

        :return: torch.nn.Linear；二分类输出一个 logit，多分类输出 C 个 logits。

        **参考引用**

        :meth:`transform`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
        >>> model.get_task_head().out_features
        1
        """
        self._require_fitted()
        return self._head

    def get_feature_importances(self, importance_type="message_passing"):
        """查询树模型重要性协议时给出图模型适用的分析入口。

        **参数**

        :param importance_type: 保留的兼容参数。

        **输出结果**

        :raises ValidationError: 图编码器没有树增益统计。可调用 plot_embeddings 检查学到的表示。

        **参考引用**

        :func:`~hscredit.core.viz.plot_embeddings`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
        >>> chart = model.plot_embeddings(graph)
        """
        self._require_fitted()
        raise ValidationError("图模型不提供树增益特征重要性，请使用节点表示、边遮蔽或置换重要性分析")

    def plot_graph(self, graph, *, color_by=None, backend="pyecharts", **kwargs):
        """绘制图拓扑，节点任务默认按预测类别着色，其他任务默认按节点类型着色。

        **参数**

        :param graph: 待展示的同构或异构图。
        :param color_by: prediction、label、type 或 none。监督着色用于节点分类，异构预测映射到目标节点类型。
        :param backend: pyecharts（默认）或 matplotlib。
        :param kwargs: 传给独立绘图函数的参数，如 max_nodes、figsize 和 save。

        **输出结果**

        :return: pyecharts Graph 或 Matplotlib Figure。

        **参考引用**

        :func:`~hscredit.core.viz.plot_graph`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
        >>> chart = model.plot_graph(graph, color_by="prediction", max_nodes=40)
        """
        from ...viz import plot_graph as render_graph

        data = as_graph_data(graph)
        color_by = color_by or ("prediction" if self.task == "node" else "type")
        if self.task != "node" and color_by in {"prediction", "label"}:
            raise ValidationError("拓扑点对应节点，仅节点分类可按监督目标着色；其他任务可选 type 或 none")
        predictions = None
        if color_by == "prediction":
            values = self.predict(data)
            predictions = {self._target_type_for(data): values} if isinstance(data, HeteroGraphData) else values
        return render_graph(data, color_by=color_by, predictions=predictions, backend=backend, **kwargs)

    def plot_embeddings(self, graph, *, method="pca", backend="pyecharts", **kwargs):
        """将模型表示投影到二维平面。

        **参数**

        :param graph: 与已训练编码器兼容的图。
        :param method: pca（默认）或 tsne。
        :param backend: pyecharts（默认）或 matplotlib。
        :param kwargs: 绘图尺寸、labels、save 等，见同名独立绘图函数。

        **输出结果**

        :return: 交互式 Scatter 或静态 Figure。

        **参考引用**

        :func:`~hscredit.core.viz.plot_embeddings`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
        >>> chart = model.plot_embeddings(graph, method="pca")
        """
        from ...viz import plot_embeddings as render_embeddings

        return render_embeddings(self, graph, method=method, backend=backend, **kwargs)

    def get_model_info(self):
        """读取已拟合图模型的结构与训练元信息。

        **参数**

        无。

        **输出结果**

        :return: 含模型类型、图类型、任务、学习模式、嵌入维度、最佳轮次及参数的字典。

        **参考引用**

        :class:`~hscredit.core.models.graph.BaseGraphModel`。

        **参考样例**

        >>> import numpy as np
        >>> from hscredit import GraphData
        >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
        >>> from hscredit import GraphSAGE
        >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
        >>> model.get_model_info()["任务类型"]
        'node'
        """
        self._require_fitted()
        return {
            "模型类型": type(self).__name__,
            "图类型": self.graph_type_,
            "任务类型": self.task,
            "学习模式": self.learning_mode_,
            "目标节点类型": self.target_type_,
            "节点特征数": self.n_features_in_,
            "嵌入维度": self.embedding_dim_,
            "最佳迭代": self.best_iteration_,
            "参数": self.get_params(),
        }


__all__ = ["BaseGraphModel"]
