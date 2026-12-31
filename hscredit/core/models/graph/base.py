"""同构与异构图分类及回归模型的统一训练、任务头和生命周期。"""

from copy import deepcopy
from numbers import Integral, Real

import numpy as np
import pandas as pd
from scipy.special import expit, softmax

from ....exceptions import DependencyError, ValidationError
from .._contracts import validate_sample_weight
from .._lifecycle import record_training
from ..base import BaseRiskModel
from .data import GraphData, HeteroGraphData, _normalise_mask, _numpy_metadata, as_graph_data
from .temporal import TemporalGraphData
from ._layers import build_heterogeneous_encoder, build_homogeneous_encoder
from ._metrics import GRAPH_METRIC_NAMES, GRAPH_REGRESSION_METRIC_NAMES, graph_metric_value, normalize_graph_metric


class BaseGraphModel(BaseRiskModel):
    """全批训练一个 PyG 编码器和一个线性预测头。task 选择监督对象，objective 选择分类或回归。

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
    :param objective: 默认按 num_classes 选择 binary 或 multiclass；regression 预测连续目标。
    :param num_classes: 分类类别数量 C，默认 2，合法标签为 0 到 C-1。回归输出始终为一维。
    :param target_type: 异构节点分类的目标类型；只有一个带标签类型时可自动识别。无标签推理时可在构造器中固定。
    :param target_edge_type: 异构边分类的关系三元组。只有一种监督关系时可自动识别。
    :param learning_rate: 优化器学习率，须大于 0，默认 0.001。
    :param weight_decay: 优化器权重衰减，默认 0.00001。
    :param max_epochs: 最多训练轮数，默认 100。
    :param early_stopping_rounds: 验证损失连续未改善多少轮后早停，默认 20，None 关闭。
    :param early_stopping_min_delta: 重置早停计数所需的验证损失降幅，默认 0。最终恢复实际验证损失最低的轮次。
    :param validation_fraction: 缺少显式划分时，从至少五个目标中留出验证目标的比例，默认 0.2。0 表示全部用于训练。
        时序图选取末段时间且不拆分同一时点，普通图随机留出。
    :param device: auto 优先使用 CUDA，也可指定 cpu 或 cuda:0。
    :param target: 兼容基础模型的目标名称配置。图训练读取图标签字段或 fit 的 y。
    :param eval_metric: 外部评估集指标。分类支持 accuracy（默认）、f1、macro_f1、log_loss、brier，二分类另支持 auc 和 ks。
        回归支持 rmse（默认）、mse、mae 和 r2。早停依据验证损失。
    :param random_state: 固定留出、网络初始化和训练 dropout 的随机种子。
    :param verbose: 是否逐轮输出中文损失，默认 False。
    :param history_policy: 训练历史保留策略，取 summary（默认）、diagnostics 或 full。
    :param max_history: 最多保留的训练修订数，默认 20。
    :param loss: 默认使用二分类 BCE、多分类交叉熵或回归均方误差。回归可选 mse、mae、huber。
        也可指定损失名称、可分解的二分类 BaseLoss、PyTorch 损失模块或可微张量函数。
    :param loss_params: 传给损失名称、模块类或函数的参数。使用样本权重时须返回逐目标损失。
    :param label_smoothing: 内置多分类交叉熵的标签平滑系数，范围 [0, 1)，默认 0。
    :param class_weight: 长度 C 的正权重。内置 BCE 使用正负类权重比，内置多分类交叉熵使用逐类权重。
    :param optimizer: adamw（默认）、adam、sgd、rmsprop、adagrad 或适配普通 step() 的 PyTorch 优化器类。
    :param optimizer_params: 优化器额外参数，学习率和衰减分别使用 learning_rate 与 weight_decay。
    :param pooling: 子图、整图读出方式。mean 按节点平均，sum 保留规模效应，max 按通道取最大值。
    :param gradient_clip_norm: 可选的全局梯度 L2 范数上限，在每次优化器更新前裁剪。
    :param operator_kwargs: 编码器专属参数字典，例如 GINE 的 edge_dim、GPS 的 attn_type 或 GravNet 的 k。

    **属性**

    :ivar objective_: 拟合使用的 binary、multiclass 或 regression。
    :ivar classes_: 分类概率的列顺序，从 0 到 num_classes-1。回归模型没有此属性。
    :ivar graph_type_: 拟合时实际使用的图类型。
    :ivar learning_mode_: 规范化后的学习模式。
    :ivar embedding_dim_: 节点或池化表示的宽度。
    :ivar train_mask_: 当前 fit 实际使用的训练目标掩码。
    :ivar loss_fn_: 实际训练使用的损失对象。
    :ivar optimizer_: 本次拟合为编码器和任务头创建的优化器。

    **输出结果**

    实例提供 fit、predict、get_embeddings 和 model_report。分类任务另可调用 predict_proba。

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
    _parameter_dicts = ("operator_kwargs", "optimizer_params", "loss_params")
    is_graph_model = True
    early_stopping_min_delta = 0.0  # 兼容缺少此实例属性的旧模型。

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
        early_stopping_min_delta=0.0,
        objective=None,
    ):
        super().__init__(
            objective=objective if objective is not None else ("binary" if num_classes == 2 else "multiclass"),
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
        self.early_stopping_min_delta = early_stopping_min_delta

    @property
    def _estimator_type(self):
        return "regressor" if self.objective == "regression" else "classifier"

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = self._estimator_type
        if tags.estimator_type == "regressor":
            from sklearn.utils import RegressorTags

            tags.classifier_tags = None
            tags.regressor_tags = RegressorTags()
        return tags

    _graph_parameters = (
        "architecture",
        "task",
        "objective",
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
        "early_stopping_min_delta",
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

        :param deep: 默认 True，展开算子、损失与优化器参数，供嵌套参数搜索使用。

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
            for name in self._parameter_dicts:
                values = params[name]
                if isinstance(values, dict):
                    params.update({f"{name}__{key}": item for key, item in values.items()})
            for name in ("loss", "optimizer"):
                value = params.get(name)
                if hasattr(value, "get_params"):
                    params.update({f"{name}__{key}": item for key, item in value.get_params().items()})
        return params

    def set_params(self, **params):
        """按参数名更新模型配置，可在下一次拟合前调整网络或训练方法。

        **参数**

        :param params: 构造参数关键字。使用 operator_kwargs__K、loss_params__gamma 等名称时只替换该配置项。

        **输出结果**

        :return: 当前模型实例。

        **参考引用**

        :class:`~hscredit.core.models.graph.BaseGraphModel`。

        **参考样例**

        >>> from hscredit import GCN
        >>> model = GCN().set_params(hidden_dim=16, optimizer="sgd")
        """
        nested = {}
        for name, value in params.items():
            root, separator, key = name.partition("__")
            if root not in self._graph_parameters or (separator and not key):
                raise ValidationError(f"未知图模型参数: {name}")
            if separator:
                nested.setdefault(root, {})[key] = value
            else:
                setattr(self, root, value)
        # 保留旧接口仅更新 num_classes 即可切换二分类与多分类的行为。
        infer_objective = "num_classes" in params and "objective" not in params and self.objective != "regression"
        if self.objective is None or infer_objective:
            self.objective = "binary" if self.num_classes == 2 else "multiclass"
        # 与 sklearn 的顺序一致，先替换整组配置，再覆盖其中的子参数。
        for root, updates in nested.items():
            current = getattr(self, root)
            if root in self._parameter_dicts and (current is None or isinstance(current, dict)):
                setattr(self, root, {**(current or {}), **updates})
            elif root in {"loss", "optimizer"} and hasattr(current, "set_params"):
                current.set_params(**updates)
            else:
                raise ValidationError(f"图模型参数 {root!r} 不支持子参数")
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
        if self.objective not in {"binary", "multiclass", "regression"}:
            raise ValidationError("objective 必须为 binary、multiclass 或 regression")
        if isinstance(self.num_classes, bool) or not isinstance(self.num_classes, Integral) or self.num_classes < 1:
            raise ValidationError("num_classes 必须为正整数")
        if self.objective == "binary" and self.num_classes != 2:
            raise ValidationError("二分类的 num_classes 必须为 2")
        if self.objective == "multiclass" and self.num_classes < 3:
            raise ValidationError("多分类的 num_classes 必须为不小于 3 的整数")
        if self.objective == "regression" and (self.class_weight is not None or self.label_smoothing):
            raise ValidationError("图回归不支持 class_weight 或 label_smoothing")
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
        delta = self.early_stopping_min_delta
        if isinstance(delta, bool) or not isinstance(delta, Real) or not np.isfinite(delta) or delta < 0:
            raise ValidationError("early_stopping_min_delta 必须为非负有限数")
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
        self.objective_ = self.objective
        if self.objective_ == "regression":
            self.__dict__.pop("classes_", None)
        else:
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
        # pandas 的只读视图和逆序切片不能安全地与 PyTorch 共享底层内存。
        if not array.flags.writeable or any(stride < 0 for stride in array.strides):
            array = array.copy()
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
            tensors = {"x": x, "edge_index": edge_index, "edge_attr": edge_attr}
            if isinstance(graph, TemporalGraphData):
                if self.architecture.lower() != "gcn" or self.task != graph.task:
                    raise ValidationError(f"时序图请使用 GCN(task='{graph.task}')，以保留有向时间权重")
                options = self.operator_kwargs or {}
                if self.normalization == "batch" or options.get("cached") or options.get("flow", "source_to_target") != "source_to_target":
                    raise ValidationError("时序图不能使用批归一化、缓存拓扑或反向消息传递")
                if graph.task == "graph":
                    tensors["user_edges"] = self._to_tensor(graph.user_edge_index, dtype=torch.long)
                    tensors["user_weights"] = self._to_tensor(graph.user_edge_weight, dtype=torch.float32)
            return graph, tensors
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
        dtype = np.float64 if self.objective == "regression" else np.int64
        if self.objective == "regression":
            if selected.dtype.kind == "O":
                # 只转换已选标签，留出位置含 None 或 pd.NA 时整列可能是 object。
                try:
                    selected = selected.astype(dtype)
                except (ValueError, TypeError) as exc:
                    raise ValidationError("选中目标的回归标签必须是有限数值") from exc
            if selected.dtype.kind not in "biuf" or not np.isfinite(selected).all():
                raise ValidationError("选中目标的回归标签必须是有限数值")
        elif selected.dtype.kind not in "biuf" or not np.isfinite(selected).all() or not np.equal(selected, np.floor(selected)).all() or np.any(selected < 0) or np.any(selected >= self.num_classes):
            raise ValidationError("选中目标的分类标签必须是 [0, num_classes) 范围内的有限整数")
        if mask is None:
            return selected.astype(dtype)
        result = np.zeros(len(labels), dtype=dtype)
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
            mask = override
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
        return _normalise_mask(mask, count, f"{name}_mask")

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
                if isinstance(graph, TemporalGraphData):
                    times = graph.target_frame["目标时间"].iloc[indices]
                    chosen = indices[(times >= times.iloc[-size]).to_numpy()]
                    if len(chosen) == len(indices):
                        raise ValidationError("时序图自动验证需要不同的目标时间，请显式指定掩码或关闭自动验证")
                else:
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
        pooled = self._pool(embeddings, group)
        if isinstance(graph, TemporalGraphData):
            # 用户内订单先池化，再沿独立的用户级时序边传播。残差保留用户自身表示。
            return pooled + self._model.user_conv(pooled, tensors["user_edges"], tensors["user_weights"])
        return pooled

    def _pool(self, embeddings, group):
        from torch_geometric.utils import scatter

        index = embeddings.new_zeros(len(embeddings), dtype=self._torch_long()) if group is None else self._to_tensor(group, dtype=self._torch_long(), device=self.device_)
        return scatter(embeddings, index, dim=0, reduce=self.pooling)

    def _pool_heterogeneous(self, embeddings, batch_dict):
        import torch

        group = None if not batch_dict else torch.cat([self._to_tensor(batch_dict.get(k, np.zeros(len(value), dtype=np.int64)), dtype=torch.long, device=self.device_) for k, value in embeddings.items()])
        return self._pool(torch.cat(list(embeddings.values())), group)

    def _forward_logits(self, graph, tensors, *, target_embeddings=False):
        if getattr(self._model, "temporal_features", None) != getattr(graph, "feature_names", None):
            raise ValidationError("时序图类型或特征顺序与训练时不一致")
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

        if self.objective_ != "multiclass":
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
                raise ValidationError("WLKS 适用于同构图的子图或整图任务")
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
            if isinstance(graph, TemporalGraphData):
                self._model.temporal_features = graph.feature_names
                if graph.task == "graph":
                    from torch_geometric.nn import GCNConv

                    self._model.user_conv = GCNConv(self.hidden_dim, self.hidden_dim).to(self.device_)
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
        output_dim = self.num_classes if self.objective_ == "multiclass" else 1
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
            "objective": self.objective_,
            "output_dim": output_dim,
            **({"num_classes": self.num_classes} if self.objective_ != "regression" else {}),
        }

    def _make_optimizer(self):
        from ..net._training import make_optimizer

        return make_optimizer(self, list(self._model.parameters()) + list(self._head.parameters()))

    @record_training
    def fit(self, graph, y=None, sample_weight=None, eval_set=None, train_mask=None, val_mask=None, *, eval_mask=None):
        """按任务训练图模型，为每个监督目标计算损失并按训练掩码归约。

        **参数**

        :param graph: :class:`~hscredit.core.models.graph.GraphData` 或 :class:`~hscredit.core.models.graph.HeteroGraphData`，也可传入 PyG 图。
        :param y: 可选，一维整数类别或连续回归标签。显式给出时优先于图内标签，包含掩码外的位置。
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
        label_dtype = self._torch_float() if self.objective_ == "regression" else self._torch_long()
        label_tensor = self._to_tensor(labels, dtype=label_dtype, device=self.device_)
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
            actual = self._to_tensor(self._labels(data, target, mask)[mask], dtype=label_dtype, device=self.device_)
            selected = self._to_tensor(np.flatnonzero(mask), dtype=self._torch_long(), device=self.device_)
            key = f"validation_{index}"
            validation.append((key, data, self._move_tensor(values), selected, actual))
            self._evals_result[key] = {"损失": []}
        self.eval_names_ = [name for name, _ in external]
        best_state, best_loss, patience_loss, stale = None, np.inf, np.inf, 0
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
                    best_loss = monitored
                    best_state = self._snapshot_state()
                    self._best_iteration, self._best_score = epoch + 1, best_loss
                # 小幅改善仍保存权重，累计降幅超过阈值才重新计算耐心轮数。
                if patience_loss - monitored > self.early_stopping_min_delta:
                    patience_loss, stale = monitored, 0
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
        default_metric = "rmse" if self.objective_ == "regression" else "accuracy"
        for name, (eval_graph, eval_y) in external:
            values = self.evaluate(
                eval_graph,
                eval_y,
                metrics=self.eval_metric or default_metric,
                target_mask=validation_targets[name],
            )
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

    def tune(
        self,
        graph,
        y=None,
        *,
        search_space=None,
        search_method="grid",
        n_trials=None,
        metric=None,
        train_mask=None,
        val_mask=None,
        eval_set=None,
        eval_mask=None,
        sample_weight=None,
        validation_weight=None,
    ):
        """在同一份验证目标上比较参数组合，返回已拟合的最佳模型。

        **参数**

        :param graph: 包含训练目标的同构图或异构图，支持原生 PyG 对象。
        :param y: 可选的显式训练标签。
        :param search_space: 网格使用候选序列，Optuna 复用 ModelTuner 的搜索空间格式。空字典只训练当前配置一次。
        :param search_method: grid（默认）遍历网格，optuna 通过 TPE 采样；两者共享同一验证分区。
        :param n_trials: Optuna 试验预算，默认 20。网格搜索由参数组合数决定。
        :param metric: 默认或 auto 时分类使用 log_loss，回归使用 rmse。log_loss、brier、mse、rmse、mae 取最小值。
            accuracy、f1、macro_f1、二分类的 auc、ks 以及回归的 r2 取最大值。
        :param train_mask: 只用这些位置计算梯度。数据自带的 test_mask 始终留给测试。
        :param val_mask: 同图验证目标。如果已有训练掩码，请同时指定验证目标或传入独立图。
        :param eval_set: 单份独立验证图或 (图, 标签)。与同图验证二选一。
        :param eval_mask: 从独立验证图中选择参与早停和打分的目标。
        :param sample_weight: 与训练图目标等长的逐样本权重。
        :param validation_weight: 与验证图目标等长的选模权重。同图默认复用 sample_weight。

        **输出结果**

        :return: 已拟合的最佳候选，best_params_ 和 search_score_ 对应固定验证指标，
            search_results_ 逐行保存实际参数、验证得分和训练轮次。Optuna 的原生 Study 见 study_。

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
        from ._search import tune_graph

        return tune_graph(
            self,
            graph,
            y,
            search_space=search_space,
            search_method=search_method,
            n_trials=n_trials,
            metric=metric,
            train_mask=train_mask,
            val_mask=val_mask,
            eval_set=eval_set,
            eval_mask=eval_mask,
            sample_weight=sample_weight,
            validation_weight=validation_weight,
        )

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
        names = graph.feature_names if isinstance(graph, TemporalGraphData) else None
        self.feature_names_in_ = np.asarray(names or [f"节点特征_{i}" for i in range(self.n_features_in_)], dtype=object)
        self._prediction_config_ = self._prediction_config()

    def _prediction_config(self):
        return (self.architecture, self.task, self.num_classes, self.pooling, self.target_type, self.target_edge_type)

    def _require_fitted(self):
        super()._require_fitted()
        if self.objective != self.objective_:
            raise ValidationError("图模型 objective 已改变，请重新训练模型")
        if getattr(self, "_prediction_config_", None) is not None and self._prediction_config_ != self._prediction_config():
            raise ValidationError("图模型的架构、任务、类别数、池化方式或目标类型已改变，请重新训练模型")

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
        if self.objective == "regression":
            self._require_fitted()
            raise ValidationError("图回归不提供分类概率，请使用 predict 获取预测值")
        _, logits, _ = self._inference(graph)
        raw = logits.detach().cpu().numpy().astype(np.float64, copy=False)
        if self.num_classes == 2:
            positive = expit(raw.reshape(-1))
            return np.column_stack((1 - positive, positive))
        return softmax(raw, axis=1)

    def predict(self, graph):
        """分类取每个目标概率最大的类别，回归返回线性预测头输出的连续值。

        **参数**

        :param graph: 具有与训练相同特征结构的图，边任务按候选边顺序返回。

        **输出结果**

        :return: 形状 (目标数,) 的类别编号或连续预测值数组。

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
        if self.objective == "regression":
            _, values, _ = self._inference(graph)
            return values.detach().cpu().numpy().reshape(-1).astype(np.float64, copy=False)
        probabilities = self.predict_proba(graph)
        return self.classes_[np.argmax(probabilities, axis=1)]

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
        """提取预测头实际使用的输入，顺序与 predict 一致。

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
        """计算给定图监督目标的分类或回归表现。

        **参数**

        :param graph: :class:`~hscredit.core.models.graph.GraphData` 或 :class:`~hscredit.core.models.graph.HeteroGraphData`，也可传入 PyG 图。
        :param y: 显式评估标签，省略时从图的对应任务标签字段读取。
        :param sample_weight: 可选，与目标数等长的评估权重。
        :param metrics: 指标名称或列表。支持 accuracy、f1、macro_f1、log_loss（别名 logloss）和 brier。
            二分类另支持 auc 和 ks，默认计算 accuracy 和 auc。AUC 固定按类别 1 的概率排序，需两个类别均有正权重；
            单类 KS 为 0。多分类默认计算 accuracy 和 f1。f1 在二分类取正类 F1，多分类取宏平均。
            macro_f1 始终取宏平均。二分类 Brier 为正类概率均方误差，多分类按行累加各类别平方误差后求均值。
            回归默认计算 mse、rmse、mae 和 r2。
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
        regression = self.objective == "regression"
        names = GRAPH_REGRESSION_METRIC_NAMES if regression else GRAPH_METRIC_NAMES
        prediction = self.predict(data)[mask] if regression else self.predict_proba(data)[mask]
        weights = validate_sample_weight(sample_weight, len(mask))
        if weights is not None:
            weights = weights[mask]
        if metrics is None:
            metrics = list(names) if regression else ["accuracy", "auc" if self.num_classes == 2 else "f1"]
        requested = [metrics] if isinstance(metrics, str) else list(metrics)
        result = {}
        for metric in requested:
            name = normalize_graph_metric(metric, objective=self.objective)
            result[names[name]] = graph_metric_value(name, labels, prediction, weights)
        return result

    def score(self, graph, y=None, sample_weight=None):
        """按 sklearn 约定计算分类准确率或回归决定系数。

        **参数**

        :param graph: 待评估图。
        :param y: 可选，完整目标标签。
        :param sample_weight: 可选，按目标排列的评估权重。

        **输出结果**

        :return: float，分类准确率或回归 R²。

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
        if self.objective == "regression":
            return self.evaluate(graph, y, sample_weight, metrics="r2")["决定系数"]
        return self.evaluate(graph, y, sample_weight, metrics="accuracy")["准确率"]

    def predict_score(self, graph):
        """将类别 1 的概率线性映射为 0 到 1000 的分数，分数越高表示预测风险越低。

        **参数**

        :param graph: 输入二分类图模型的图对象。

        **输出结果**

        :return: 一维浮点数组，计算式为 1000 × (1 − P(y=1))。多分类和回归模型调用时抛出 ValidationError。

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
        if self.objective == "regression":
            raise ValidationError("图回归不提供风险评分，请使用 predict 获取预测值")
        if self.num_classes != 2:
            raise ValidationError("多分类图模型不提供风险评分")
        return 1000.0 * (1.0 - self.predict_proba(graph)[:, 1])

    def get_native_model(self):
        """读取实际执行消息传递的 PyTorch 编码器。

        **参数**

        无。

        **输出结果**

        :return: 已训练的 torch.nn.Module。预测头通过 get_task_head 获取。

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
        """读取节点、候选边或池化表示后的线性预测层。

        **参数**

        无。

        **输出结果**

        :return: torch.nn.Linear。二分类输出一个 logit，多分类输出 C 个 logits，回归输出一个连续值。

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
            "预测类型": {"regression": "回归", "binary": "二分类", "multiclass": "多分类"}[self.objective_],
            "学习模式": self.learning_mode_,
            "目标节点类型": self.target_type_,
            "节点特征数": self.n_features_in_,
            "嵌入维度": self.embedding_dim_,
            "最佳迭代": self.best_iteration_,
            "参数": self.get_params(),
        }


__all__ = ["BaseGraphModel"]
