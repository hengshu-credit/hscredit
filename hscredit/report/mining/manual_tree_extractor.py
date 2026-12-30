"""人工决策树提取器.

提供决策树规则挖掘的核心工具集，支持：
- **DecisionTreeAnalyzer**：标准 sklearn 决策树训练、结构导出、规则提取与指标评估
- **ManualTreeExtractor**：人工干预决策树节点分裂（业务经验注入模型）

**参考样例**

>>> # DecisionTreeAnalyzer：训练决策树并评估
>>> from hscredit.report.mining import DecisionTreeAnalyzer
>>> analyzer = DecisionTreeAnalyzer(target='target', features=['age', 'income'])
>>> analyzer.fit(df_train)
>>> metrics = analyzer.evaluate(df_test_list=[('测试', df_test)], metric_type='ks')
>>> print(metrics)

>>> # ManualTreeExtractor：人工分裂
>>> from hscredit.report.mining import ManualTreeExtractor
>>> ext = ManualTreeExtractor(target='target')
>>> ext.fit(df, features=['age', 'income'])
>>> ext.manual_split(df, feature='age', threshold=35)
>>> print(ext.get_rule_table())
"""

from hscredit.utils.arguments import analysis_inputs

from ...utils.targets import TargetInput, bind_targets

import copy
import pickle
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from openpyxl.worksheet.worksheet import Worksheet
import sklearn
from packaging.version import Version
from sklearn.tree import DecisionTreeClassifier, export_graphviz

from ...core.binning.spec import field_expression, value_expression
from ...utils.overdue import validate_overdue_operator
from ...core.rules.rule import Rule
from ...core.rules.expr_optimizer import optimize_expr
from ...exceptions import InputValidationError
from ...utils.pandas_extensions import style_rule_table
from ...utils.parallel import (
    ParallelizableMixin,
    _current_parallel_budget,
    parallel_execute,
    resolve_n_jobs,
)
from .base import (
    FeatureNames,
    _mining_workload,
    check_features_valid,
    format_feature_context,
    normalize_feature_names,
    resolve_feature_map,
)


def _effective_nested_n_jobs(n_jobs):
    """在活跃父预算中限制内部显式并发，根调用保留公开配置。"""
    budget = _current_parallel_budget()
    if budget.depth == 0:
        return n_jobs
    if n_jobs is None or n_jobs in (1, 1.0):
        return 1
    resolved = resolve_n_jobs(n_jobs, available_budget=budget.available) or 1
    return min(resolved, budget.available)


def _commit_transactional_state(instance, working, parameter_names):
    """提交临时拟合状态，并将显式构造参数重新绑定到调用方原始对象。"""
    parameter_references = {name: getattr(instance, name) for name in parameter_names}
    instance.__dict__.clear()
    instance.__dict__.update(working.__dict__)
    for name, value in parameter_references.items():
        setattr(instance, name, value)


def _tree_metric_dataset_worker(task):
    """计算一个独立数据集的树模型指标。"""
    analyzer, name, data, metric_type, top_rate = task
    if analyzer.target not in data.columns:
        raise ValueError(f"测试集 '{name}' 缺少目标列: {analyzer.target}")
    probability = analyzer.predict_proba(data)[:, 1]
    value = analyzer._calc_metric(
        probability,
        data[analyzer.target].values,
        metric_type,
        top_rate,
    )
    return name, value


def _node_hit_worker(task):
    """计算一个独立节点规则在单个数据集上的命中报告。"""
    node_id, is_leaf, rule, data, target, overdue, dpds, del_grey, kwargs = task
    table = rule.report(
        data,
        target=target,
        overdue=overdue,
        dpds=dpds,
        del_grey=del_grey,
        desc=rule.description,
        **kwargs,
    )
    is_multi = isinstance(table.columns, pd.MultiIndex)
    group = "分箱详情" if is_multi else None
    bin_col = (group, "分箱") if is_multi else "分箱"
    node_col = (group, "节点编号") if is_multi else "节点编号"
    leaf_col = (group, "是否叶子") if is_multi else "是否叶子"
    hit = table[table[bin_col] == "命中"].copy()
    hit[node_col] = node_id
    hit[leaf_col] = "是" if is_leaf else "否"
    front_cols = [node_col, leaf_col]
    other_cols = [column for column in hit.columns if column not in front_cols]
    return hit[front_cols + other_cols]


def _tree_report_dataset_worker(task):
    """计算一个独立数据集的整棵树节点报告。"""
    analyzer, data, target, overdue, dpds, del_grey, leaf_only, feature_map, kwargs = task
    return analyzer._report_one_dataset(
        data,
        target=target,
        overdue=overdue,
        dpds=dpds,
        del_grey=del_grey,
        leaf_only=leaf_only,
        feature_map=feature_map,
        report_kwargs=kwargs,
    )


def _sklearn_supports_native_missing() -> bool:
    """判断当前 sklearn 版本是否支持决策树原生缺失值（>= 1.3）。

    sklearn 1.3 起 DecisionTree 支持训练/预测含缺失值的数据，并在 ``tree_`` 上
    暴露 ``missing_go_to_left`` 记录缺失样本的路由方向；旧版本不支持，含缺失数据
    需先填充（通过 ``missing`` 参数指定等价填充数值）。
    """
    return Version(sklearn.__version__) >= Version("1.3")


# 当前 sklearn 是否支持决策树原生缺失值（模块加载时计算一次）
_SKLEARN_NATIVE_MISSING = _sklearn_supports_native_missing()

# ============================================================================
# 指标计算 — 优先使用 hscredit.core.metrics 中的统一实现
# ============================================================================

from ...core.metrics import ks as _ks
from ...core.metrics import auc as _auc
from ...core.metrics import badrate as _badrate


def _lift_local(y_true, y_score, n_bins=10):
    """LIFT 计算：取 top-n% 中的坏样本率相对总体坏样本率的倍数。

    :param y_true: 真实标签数组
    :param y_score: 预测分数（分数越高越"坏"）
    :param n_bins: 取最高分样本的比例分母，默认 10 即 top 10%
    :return: LIFT 值
    """
    df = pd.DataFrame({"y": y_true, "s": y_score}).sort_values("s", ascending=False)
    top_n = max(1, int(len(df) * n_bins / 100))
    top_bad_rate = df.head(top_n)["y"].mean()
    overall_bad_rate = df["y"].mean()
    return float(top_bad_rate / overall_bad_rate) if overall_bad_rate > 0 else 0.0


def _lift_table_local(y_true, y_score, n_bins=10):
    """LIFT 表格：按分数分箱计算各箱的坏账率和 LIFT 值。

    :param y_true: 真实标签数组
    :param y_score: 预测分数
    :param n_bins: 分箱数，默认 10
    :return: 含 LIFT 值的 DataFrame
    """
    df = pd.DataFrame({"y": y_true, "s": y_score})
    df["bin"] = pd.qcut(df["s"], n_bins, labels=False, duplicates="drop")
    result = df.groupby("bin").agg(y=("y", "mean"), count=("y", "count"))
    result["lift"] = result["y"] / df["y"].mean()
    return result.reset_index()


# ============================================================================
# 决策树工具函数
# ============================================================================


def _tree_feature_values(feat: pd.DataFrame, missing: Optional[float]) -> np.ndarray:
    """训练和预测统一将可空列中的 pd.NA 转为 sklearn 可以识别的 NaN。"""
    if missing is not None:
        return feat.fillna(missing).to_numpy()
    values = feat.to_numpy()
    # 可空数值列和普通数值列混用时，pandas 会返回含 pd.NA 的 object 矩阵。
    if values.dtype == object:
        return np.where(pd.isna(values), np.nan, values)
    return values


def _prepare_training_features(data: pd.DataFrame, feature_list: List[str], missing: Optional[float], owner: str) -> np.ndarray:
    """根据 sklearn 版本与 missing 参数准备训练特征矩阵。

    - 指定 ``missing`` ：将缺失等价为该数值后训练（任意 sklearn 版本均可）；

    - 未指定且 sklearn 支持原生缺失（>=1.3）：保留缺失，交由决策树原生处理；

    - 未指定且旧版 sklearn 且数据含缺失：抛出明确提示，引导设置 ``missing`` 。

    :param data: 训练数据（已过滤目标缺失）
    :param feature_list: 特征列
    :param missing: 缺失等价填充数值，None 表示按 sklearn 版本自动处理
    :param owner: 调用方名称（用于错误信息）
    :return: 训练特征矩阵 ndarray
    :raises InputValidationError: 旧版 sklearn 且含缺失但未指定 missing 时
    """
    feat = data[feature_list]
    if missing is None and not _SKLEARN_NATIVE_MISSING and feat.isna().any().any():
        raise InputValidationError(f"{owner}：训练数据包含缺失值，当前 sklearn 版本（{sklearn.__version__} < 1.3）" "不支持决策树原生缺失值；请在初始化时传入 missing 指定缺失值的等价填充数值" "（例如 missing=-999）")
    return _tree_feature_values(feat, missing)


def _resolve_fit_data(
    X: Union[pd.DataFrame, np.ndarray],
    y: Optional[Union[pd.Series, np.ndarray, List]] = None,
    features: FeatureNames = None,
    target: Optional[TargetInput] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """统一解析 sklearn 风格 (X, y) 与 scorecardpipeline 风格 (df) 两种调用方式。

    - ``y`` 不为 None：sklearn 风格， ``X`` 为特征矩阵（DataFrame 或 ndarray），
      ``y`` 为目标变量，目标列由 ``y`` 提供；

    - ``y`` 为 None：scorecardpipeline 风格， ``X`` 为含目标列的 DataFrame，从中提取目标。

    :param X: 特征矩阵或含目标列的 DataFrame
    :param y: 目标变量（可选）；传入时优先按 sklearn 风格解析
    :param features: 特征名列表（可选）。未指定时：scorecardpipeline 风格取除目标外的
        数值列；sklearn 风格的 DataFrame 取全部列，ndarray 取 ``feature_0`` 等默认名

    :param target: 目标列名
    :return: ``(含目标列的 DataFrame, 特征名列表)``
    :raises InputValidationError: 入参不满足任一风格时
    """
    selected = normalize_feature_names(features, "features")
    if y is not None:
        # sklearn 风格：X=特征，y=标签
        if isinstance(X, pd.DataFrame):
            data = X.copy()
            inferred = [c for c in data.columns if c != target]
        else:
            arr = np.asarray(X)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            inferred = selected if selected is not None else [f"feature_{i}" for i in range(arr.shape[1])]
            if len(inferred) != arr.shape[1]:
                raise InputValidationError("ndarray 输入无法按字段名选择子集；features 数量必须与特征列数一致")
            data = pd.DataFrame(arr, columns=inferred)
        y_arr = np.asarray(y.values if isinstance(y, pd.Series) else y).ravel()
        if len(y_arr) != len(data):
            raise InputValidationError(f"特征与标签数量不匹配：{len(data)} != {len(y_arr)}")
        data = data.copy()
        data[target] = y_arr
        feats = selected if selected is not None else inferred
    else:
        # scorecardpipeline 风格：X=含目标列的 DataFrame
        if not isinstance(X, pd.DataFrame):
            raise InputValidationError("未传入 y 时按 scorecardpipeline 风格解析：X 需为包含目标列的 DataFrame；" "若按 sklearn 风格请同时传入 y")
        if target not in X.columns:
            raise InputValidationError(f"目标列 '{target}' 未在数据中找到；请传入 y（sklearn 风格）" f"或在 DataFrame 中包含 '{target}' 列（scorecardpipeline 风格）")
        data = X
        if selected is not None:
            feats = selected
        else:
            feats = [c for c in X.columns if c != target and pd.api.types.is_numeric_dtype(X[c])]
    if target in feats:
        raise ValueError(f"目标列 '{target}' 不能作为特征")
    check_features_valid(data.drop(columns=[target], errors="ignore"), feats)
    return data, feats


def _binary_rule_expression(rule_list: List) -> str:
    """将二叉树路径转换为原始字段上的 pandas 表达式。"""
    parts = []
    for item in rule_list:
        feature, operator, threshold = item[:3]
        name = field_expression(feature)
        include_missing = len(item) > 3 and item[3]
        # sklearn 用正无穷阈值将非缺失值和缺失值分开。
        if threshold == np.inf and operator == ">":
            # 祖先节点可能已排除该字段的缺失值，此时缺失分支为空。
            condition = f"({name}.isna())" if include_missing else f"({name}.isna() & {name}.notna())"
        elif threshold == np.inf and operator == "<=" and not include_missing:
            condition = f"({name}.notna())"
        else:
            condition = f"({name} {operator} {value_expression(float(threshold))})"
            if include_missing:
                condition = f"({condition} | ({name}.isna()))"
        parts.append(condition)
    return optimize_expr(" & ".join(parts) or "True")


def _binary_rule_text(rule_list: List) -> str:
    """将二叉树路径写成业务条件，缺失判断不显示内部切点。"""
    parts = []
    for item in rule_list:
        feature, operator, threshold = item[:3]
        include_missing = len(item) > 3 and item[3]
        if threshold == np.inf and operator == ">":
            parts.append(f"{feature} 缺失" if include_missing else f"{feature} 无可命中值")
        elif threshold == np.inf and operator == "<=" and not include_missing:
            parts.append(f"{feature} 非缺失")
        else:
            cut = f"{threshold:.4f}" if isinstance(threshold, float) else str(threshold)
            parts.append(f"{feature} {operator} {cut}" + ("(含缺失)" if include_missing else ""))
    return " 且 ".join(parts) or "空规则"


def _rule_generator(clf, feature_name_list: List[str], missing: Optional[float] = None) -> pd.DataFrame:
    """从训练好的决策树（或模拟树对象）提取规则 DataFrame。

    遍历每个非根节点，根据其父节点路径构建分裂条件。

    :param clf: 已训练的 sklearn 决策树分类器，或包含 tree_ 属性的模拟对象
    :param feature_name_list: 特征名列表
    :param missing: 缺失值的等价填充数值（可选），按 sklearn 版本自动适配：

        - ``None`` （默认）：从 ``tree_.missing_go_to_left`` 读取自动学习或人工指定的
          缺失方向，旧模型未记录方向时默认走右侧。

        - 数值：将缺失等价为该数值参与比较（如训练前已将缺失填充为 -999，则传入
          ``missing=-999`` ），按该数值是否满足各分裂条件决定缺失样本流向，
          适用于不支持原生缺失的旧版 sklearn。

    :return: 规则 DataFrame，含列：
        node / if_leaf / rule_list / node_path / node_samples / node_value / impurity

    .. note::
        路径记录各字段的缺失路由，生成规则时使用 ``特征.isna()`` 匹配缺失样本。
    """
    children_left = list(clf.tree_.children_left)
    children_right = list(clf.tree_.children_right)
    feature = list(clf.tree_.feature)
    threshold = list(clf.tree_.threshold)
    node_samples = list(clf.tree_.n_node_samples)
    node_values = list(clf.tree_.value)
    node_impurity = list(clf.tree_.impurity)
    # 缺失值路由方向：1=缺失走左子节点(<=)，0=缺失走右子节点(>)。
    # 人工分裂记录的路由与本地 sklearn 版本无关。
    if missing is None:
        missing_go_to_left = list(getattr(clf.tree_, "missing_go_to_left", []))
    else:
        missing_go_to_left = []
    if len(missing_go_to_left) < len(feature):
        missing_go_to_left = missing_go_to_left + [0] * (len(feature) - len(missing_go_to_left))

    def _edge_includes_nan(node: int, operator: str) -> bool:
        """判断该分裂边方向上缺失样本是否随之流动。

        指定 missing 时按"缺失等价为该数值"判断（数值是否满足该边条件）；
        否则按决策树的缺失值路由方向（missing_go_to_left）判断。
        """
        if missing is not None:
            return (missing <= threshold[node]) if operator == "<=" else (missing > threshold[node])
        return (missing_go_to_left[node] == 1) if operator == "<=" else (missing_go_to_left[node] == 0)

    def _find_father_path(node: int, father_path: List[str] = None) -> List[str]:
        """递归查找从根节点到目标节点的路径描述。"""
        if father_path is None:
            father_path = []
        if node in children_left:
            father_node = children_left.index(node)
            node_path = f"{father_node},<="
        elif node in children_right:
            father_node = children_right.index(node)
            node_path = f"{father_node},>"
        else:
            father_node = 0
            node_path = "None"
        path = copy.copy(father_path)
        path.append(node_path)
        if father_node > 0:
            return _find_father_path(node=father_node, father_path=path)
        return path

    def _father_path_to_rule(father_path: List[str]) -> Tuple[List[str], List]:
        """将路径描述转换为特征分裂规则列表。

        对同一特征的多个条件取交集（合并 max/min 阈值），并按缺失值路由方向
        标记是否需要纳入缺失样本（特征级别取交集：仅当该特征所有相关分裂节点的
        缺失值都沿当前路径方向流动时，缺失样本才会到达当前节点）。
        返回 (路径ID列表, 规则列表[[特征名, 操作符, 阈值, 是否含缺失], ...])
        """
        edges = []
        # 特征级"缺失是否随路径流动"标记：对该特征的所有边取逻辑与
        nan_follows_feat: Dict[str, bool] = {}
        for node_tmp in father_path:
            node = int(node_tmp.split(",")[0])
            operator = node_tmp.split(",")[1]
            feat = feature_name_list[feature[node]]
            edges.append([feat, operator, threshold[node]])
            # 该边方向上缺失样本是否随之流动（按 missing 或 missing_go_to_left 判定）
            nan_follows_feat[feat] = nan_follows_feat.get(feat, True) and _edge_includes_nan(node, operator)

        # 按特征聚合：同一特征的多个条件取交集
        rule_df = pd.DataFrame(edges, columns=["feature_name", "operator", "threshold"])
        grouped = rule_df.groupby(["feature_name", "operator"], observed=True).agg({"threshold": ["max", "min"]})
        final_rule = []
        for idx in grouped.index:
            feat = idx[0]
            thres = grouped.loc[idx, ("threshold", "min")] if idx[1] == "<=" else grouped.loc[idx, ("threshold", "max")]
            final_rule.append([feat, idx[1], thres, nan_follows_feat.get(feat, False)])
        return father_path, final_rule

    result = {
        "node": [],
        "if_leaf": [],
        "rule_list": [],
        "node_path": [],
        "node_samples": [],
        "node_value": [],
        "impurity": [],
    }

    for i in range(1, len(feature)):
        result["node"].append(i)
        result["if_leaf"].append(True if feature[i] == -2 else False)
        father_path = _find_father_path(i)
        rule_path, final_rule = _father_path_to_rule(father_path)
        result["rule_list"].append(final_rule)
        result["node_path"].append(rule_path)
        result["node_samples"].append(node_samples[i])

        # node_value 格式：(n_samples, n_classes) 的比例值
        # 兼容 numpy array（sklearn 原始）和 Python list（手动构造）
        n = node_samples[i]
        raw_val = node_values[i]
        if hasattr(raw_val[0], "tolist"):
            vals = [round(v * n) for v in raw_val[0].tolist()]
        else:
            vals = [round(v * n) for v in raw_val[0]]
        result["node_value"].append(vals)
        result["impurity"].append(node_impurity[i])

    return pd.DataFrame(result)


def _export_dot_data(
    clf,
    feature_list: List[str],
    class_names: Optional[List[str]] = None,
    out_file: Optional[str] = None,
    max_depth: Optional[int] = None,
    filled: bool = True,
    node_ids: bool = True,
    proportion: bool = True,
    precision: int = 3,
) -> str:
    """导出决策树为 DOT 格式字符串。

    :param clf: 决策树分类器
    :param feature_list: 特征名列表
    :param class_names: 类别名列表
    :param out_file: 输出 .dot 文件路径（可选）
    :param max_depth: 最大显示深度
    :param filled: 是否填充颜色
    :param node_ids: 是否显示节点 ID
    :param proportion: 是否显示样本比例
    :param precision: 数值精度
    :return: DOT 格式字符串
    """
    dot_data = export_graphviz(
        decision_tree=clf,
        feature_names=feature_list,
        class_names=class_names,
        out_file=out_file,
        max_depth=max_depth,
        label="all",
        filled=filled,
        leaves_parallel=True,
        impurity=True,
        node_ids=node_ids,
        proportion=proportion,
        rotate=False,
        rounded=True,
        special_characters=True,
        precision=precision,
    )
    if out_file is not None:
        with open(out_file, "r") as f:
            return f.read()
    return dot_data


# ============================================================================
# 树结构节点操作
# ============================================================================


def _add_nodes_to_tree(
    node: int,
    split_list_left: List[int],
    split_list_right: List[int],
    feature: List[int],
    threshold: List[float],
    node_samples: List[int],
    node_values: List,
    node_impurity: List[float],
    split_list_left_new: List[int],
    split_list_right_new: List[int],
    feature_new: List[int],
    threshold_new: List[float],
    node_samples_new: List[int],
    node_values_new: List,
    node_impurity_new: List[float],
    missing_go_to_left: Optional[List[int]] = None,
    missing_go_to_left_new: Optional[List[int]] = None,
) -> Tuple[List, List, List, List, List, List, List, List]:
    """向现有树结构的指定节点插入一棵子树。

    用于在决策树中指定节点处插入新的分裂分支。
    新子树的节点 ID 会自动偏移以避免与原树冲突。

    :param node: 目标节点 ID（插入位置）
    :param split_list_left: 原树左子节点列表
    :param split_list_right: 原树右子节点列表
    :param feature: 原树分裂特征列表
    :param threshold: 原树分裂阈值列表
    :param node_samples: 原树节点样本数列表
    :param node_values: 原树节点值列表
    :param node_impurity: 原树节点不纯度列表
    :param split_list_left_new: 新子树左子节点列表
    :param split_list_right_new: 新子树右子节点列表
    :param feature_new: 新子树分裂特征列表
    :param threshold_new: 新子树分裂阈值列表
    :param node_samples_new: 新子树节点样本数列表
    :param node_values_new: 新子树节点值列表
    :param node_impurity_new: 新子树节点不纯度列表
    :param missing_go_to_left: 原树缺失值路由方向列表
    :param missing_go_to_left_new: 新子树缺失值路由方向列表
    :return: 更新后的树结构元组
    """
    split_list_left_new = list(split_list_left_new)
    split_list_right_new = list(split_list_right_new)
    feature_new = list(feature_new)
    threshold_new = list(threshold_new)
    node_samples_new = list(node_samples_new)
    node_values_new = list(node_values_new)
    node_impurity_new = list(node_impurity_new)
    if missing_go_to_left is None:
        missing_go_to_left = [0] * len(feature)
    if missing_go_to_left_new is None:
        missing_go_to_left_new = [0] * len(feature_new)
    missing_go_to_left_new = list(missing_go_to_left_new)

    if node == 0:
        return (
            split_list_left_new,
            split_list_right_new,
            feature_new,
            threshold_new,
            node_samples_new,
            node_values_new,
            node_impurity_new,
            missing_go_to_left_new,
        )

    # 为避免节点 ID 冲突，将新子树节点 ID 偏移
    add_n = len(feature) - 1
    split_list_left_new = [i + add_n if i != -1 else i for i in split_list_left_new]
    split_list_right_new = [i + add_n if i != -1 else i for i in split_list_right_new]

    # 替换目标节点
    split_list_left[node] = split_list_left_new[0]
    split_list_right[node] = split_list_right_new[0]
    feature[node] = feature_new[0]
    threshold[node] = threshold_new[0]
    node_samples[node] = node_samples_new[0]
    node_values[node] = node_values_new[0]
    node_impurity[node] = node_impurity_new[0]
    missing_go_to_left[node] = missing_go_to_left_new[0]

    # 追加新子树剩余节点
    split_list_left += split_list_left_new[1:]
    split_list_right += split_list_right_new[1:]
    feature += feature_new[1:]
    threshold += threshold_new[1:]
    node_samples += node_samples_new[1:]
    node_values += node_values_new[1:]
    node_impurity += node_impurity_new[1:]
    missing_go_to_left += missing_go_to_left_new[1:]

    return (
        split_list_left,
        split_list_right,
        feature,
        threshold,
        node_samples,
        node_values,
        node_impurity,
        missing_go_to_left,
    )


def _delete_nodes(
    node: int,
    split_list_left: List[int],
    split_list_right: List[int],
    feature: List[int],
    threshold: List[float],
    node_samples: List[int],
    node_values: List,
    node_impurity: List[float],
    missing_go_to_left: Optional[List[int]] = None,
) -> Tuple[List, List, List, List, List, List, List, List]:
    """删除树中指定节点及其所有子节点，将该节点变为叶子节点。

    :param node: 待删除节点 ID
    :param split_list_left: 左子节点列表
    :param split_list_right: 右子节点列表
    :param feature: 分裂特征列表
    :param threshold: 分裂阈值列表
    :param node_samples: 节点样本数列表
    :param node_values: 节点值列表
    :param node_impurity: 节点不纯度列表
    :param missing_go_to_left: 缺失值路由方向列表
    :return: 更新后的树结构元组
    """
    snd = node
    if missing_go_to_left is None:
        missing_go_to_left = [0] * len(feature)

    def _del_children_iter(start_node: int, left_list: List[int], right_list: List[int]) -> Tuple[List[int], List[int]]:
        """递归删除子树：将左右子节点指针置为 -1。"""
        left_list = list(left_list)
        right_list = list(right_list)

        next_node = left_list[start_node]
        if next_node != -1:
            if start_node == snd:
                left_list[start_node] = -1
            else:
                left_list[start_node] = 0
            left_list, right_list = _del_children_iter(next_node, left_list, right_list)
        else:
            if start_node == snd:
                left_list[start_node] = -1
            else:
                left_list[start_node] = 0

        next_node = right_list[start_node]
        if next_node != -1:
            if start_node == snd:
                right_list[start_node] = -1
            else:
                right_list[start_node] = 0
            left_list, right_list = _del_children_iter(next_node, left_list, right_list)
        else:
            if start_node == snd:
                right_list[start_node] = -1
            else:
                right_list[start_node] = 0

        return left_list, right_list

    def _remap_nodes(node_list: List[int]) -> Tuple[Dict[int, int], List[int]]:
        """重新编号节点，构建节点 ID 映射。

        返回 (ID映射字典, 被删除节点列表)。
        """
        remap: Dict[int, int] = {i: i for i in range(len(node_list))}
        remap[-1] = -1
        removed: List[int] = []
        for i, v in enumerate(node_list):
            if v == 0:
                removed.append(i)
                for j in remap:
                    if i < j:
                        remap[j] = remap[j] - 1
        return remap, removed

    split_list_left, split_list_right = _del_children_iter(node, split_list_left, split_list_right)
    node_map, _ = _remap_nodes(split_list_left)

    split_left_new: List[int] = []
    split_right_new: List[int] = []
    feat_new: List[int] = []
    thresh_new: List[float] = []
    n_samples_new: List[int] = []
    val_new: List = []
    impur_new: List[float] = []
    mgl_new: List[int] = []

    for a, b, c, d, f, g, h, k, m in zip(
        split_list_left,
        split_list_right,
        feature,
        threshold,
        node_samples,
        node_values,
        node_impurity,
        missing_go_to_left,
        list(range(len(split_list_left))),
    ):
        if a == 0 and b == 0:
            continue
        elif a * b == 0:
            raise ValueError(f"树结构异常，请检查节点 {m} 的输入")
        split_left_new.append(node_map[a])
        split_right_new.append(node_map[b])
        if m == node:
            feat_new.append(-2)
            thresh_new.append(-2.0)
        else:
            feat_new.append(c)
            thresh_new.append(d)
        n_samples_new.append(f)
        val_new.append(g)
        impur_new.append(h)
        mgl_new.append(k)

    return (
        split_left_new,
        split_right_new,
        feat_new,
        thresh_new,
        n_samples_new,
        val_new,
        impur_new,
        mgl_new,
    )


# ============================================================================
# 辅助函数
# ============================================================================


def _find_subtree_node_ids(tree_info, root_node: int) -> List[int]:
    """返回以 root_node 为根的子树中所有节点 ID（包括根节点及所有后代）。

    :param tree_info: 树信息对象（_TreeInfo 或含 children_left/children_right 的对象）
    :param root_node: 子树根节点 ID
    :return: 节点 ID 列表
    """
    result = [root_node]
    stack = [root_node]
    while stack:
        node = stack.pop()
        left = tree_info.children_left[node]
        right = tree_info.children_right[node]
        for child in (left, right):
            if child != -1:
                result.append(child)
                stack.append(child)
    return result


def _node_hit_report(
    df_rules: pd.DataFrame,
    format_rule,
    data: pd.DataFrame,
    target: str,
    overdue: Optional[Union[str, List[str]]],
    dpds: Optional[Union[int, List[int]]],
    del_grey: bool,
    leaf_only: bool,
    feature_map: Optional[Dict[str, str]] = None,
    n_jobs=-1,
    parallel_backend=None,
    parallel_config=None,
    adjusted_nodes=None,
    *,
    handle_missing_target="drop",
    **kwargs: Any,
) -> pd.DataFrame:
    """对单个数据集，汇总每个节点规则  :meth:`Rule.report`  中"命中"分箱的结果行。

    供  :class:`DecisionTreeAnalyzer`  和  :class:`ManualTreeExtractor`  的 ``report()`` 方法共用。

    :param df_rules: 规则 DataFrame（含 node / if_leaf / rule_list 列）
    :param format_rule: 将 rule_list 解析为  :class:`Rule`  对象的函数（空规则返回 None）
    :param data: 待评估数据集
    :param target: 目标变量列名
    :param overdue: 逾期天数字段名，参考  :meth:`Rule.report`
    :param dpds: 逾期定义方式，参考  :meth:`Rule.report`
    :param del_grey: 是否按 overdue_operator 对应区间剔除灰样本； ``<`` 、 ``<=`` 下不剔除。
    :param leaf_only: 是否仅评估叶子节点
    :return: 各节点效果评估 DataFrame

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
    """
    data, target = bind_targets(
        data,
        target,
        overdue,
        dpds,
        del_grey,
        kwargs.get("overdue_operator", ">"),
        handle_missing_target=handle_missing_target,
    )
    overdue, dpds = None, None
    # 二叉树内部路径表通常不含根节点，公开的全节点报告仍应保留总体基准。
    if 0 not in df_rules["node"].values:
        root = pd.DataFrame([{"node": 0, "if_leaf": df_rules.empty, "rule_list": []}])
        df_rules = pd.concat([root, df_rules], ignore_index=True)
    rules_df = df_rules.loc[df_rules["if_leaf"].astype(bool)] if leaf_only else df_rules

    tasks = []
    labels = []
    for _, row in rules_df.iterrows():
        node_id = int(row["node"])
        is_leaf = bool(row["if_leaf"])
        rule_list = row["rule_list"]

        rule = format_rule(rule_list)
        if rule is None:
            rule = Rule(expr="True", name="空规则", description="空规则")
        rule.n_jobs = 1 if n_jobs is None or n_jobs in (1, 1.0) else -1
        rule.parallel_backend = parallel_backend
        rule.parallel_config = parallel_config
        tasks.append(
            (
                node_id,
                is_leaf,
                rule,
                data,
                target,
                overdue,
                dpds,
                del_grey,
                dict(kwargs),
            )
        )
        labels.append(f"节点 {node_id}")

    hit_frames = parallel_execute(
        _node_hit_worker,
        tasks,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        task_labels=labels,
        default_backend="threading",
        has_parallel_children=len(target) > 1,
        workload=_mining_workload(
            data,
            len(tasks),
            operation="决策树节点规则报告",
            cost_per_item=12.0,
            has_parallel_children=len(target) > 1,
        ),
    )

    if not hit_frames:
        return pd.DataFrame()

    result = pd.concat(hit_frames, ignore_index=True)
    sort_col = ("分箱详情", "节点编号") if isinstance(result.columns, pd.MultiIndex) else "节点编号"
    adjusted_col = ("分箱详情", "是否调整") if isinstance(result.columns, pd.MultiIndex) else "是否调整"
    result.insert(2, adjusted_col, np.where(result[sort_col].isin(adjusted_nodes or ()), "是", "否"))
    resolved_map = resolve_feature_map(feature_map)
    if resolved_map is not None:
        node_context = {}
        for _, row in rules_df.iterrows():
            used_features = [condition[0] for condition in row["rule_list"]]
            node_context[int(row["node"])] = format_feature_context(used_features, resolved_map)
        field_col = ("分箱详情", "入参字段") if isinstance(result.columns, pd.MultiIndex) else "入参字段"
        meaning_col = ("分箱详情", "字段含义") if isinstance(result.columns, pd.MultiIndex) else "字段含义"
        result[field_col] = result[sort_col].map(lambda node: node_context.get(int(node), ("", ""))[0])
        result[meaning_col] = result[sort_col].map(lambda node: node_context.get(int(node), ("", ""))[1])
    return result.sort_values(sort_col).reset_index(drop=True)


# ============================================================================
# 树信息内部类（封装 sklearn 树结构的原始数组）
# ============================================================================


class _TreeInfo:
    """封装决策树原始结构数据的内部类。

    模拟 sklearn 的 tree_ 属性，方便手动构建和操作树结构，
    同时兼容 sklearn 原生的 tree_ 数组格式。
    """

    def __init__(self, feature_list: List[str], n_classes: int):
        self.children_left: List[int] = []
        self.children_right: List[int] = []
        self.feature: List[int] = []
        self.threshold: List[float] = []
        self.feature_names = list(feature_list)
        self.n_features_in_ = len(feature_list)
        self.n_node_samples: List[int] = []
        self.value: List = []
        self.impurity: List[float] = []
        # 缺失值路由方向：每节点 1=缺失走左(<=)，0=缺失走右(>)
        self.missing_go_to_left: List[int] = []
        self.n_outputs = 1
        self.n_classes = n_classes


class _SimTree:
    """模拟 sklearn tree_ 对象的简易封装。

    用于将 _TreeInfo 结构适配为 _rule_generator 可识别的格式。
    """

    def __init__(
        self,
        children_left: List[int],
        children_right: List[int],
        feature: List[int],
        threshold: List[float],
        n_node_samples: List[int],
        value: List,
        impurity: List[float],
        missing_go_to_left: Optional[List[int]] = None,
    ):
        # 将自身作为 .tree_ 属性暴露，兼容 _rule_generator(clf.tree_) 的访问方式
        self.tree_ = self
        self.children_left = children_left
        self.children_right = children_right
        self.feature = feature
        self.threshold = threshold
        self.n_node_samples = n_node_samples
        self.value = value
        self.impurity = impurity
        # 缺失值路由方向，缺省按 0（缺失走右，与 pandas eval 行为一致）
        self.missing_go_to_left = list(missing_go_to_left) if missing_go_to_left is not None else [0] * len(feature)


# ============================================================================
# DecisionTreeAnalyzer：标准 sklearn 决策树分析器
# ============================================================================


class DecisionTreeAnalyzer(ParallelizableMixin):
    """sklearn 决策树分析器。

    在标准 sklearn DecisionTreeClassifier 基础上，提供决策树训练、
    结构导出、规则提取、节点规则评估和 AUC / KS / LIFT 等模型指标计算。

    **参数**

    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]

    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :type n_jobs: Optional[Union[int, float]]

    :param missing: 缺失值的等价填充数值（可选），按 sklearn 版本自动适配缺失处理。
        ``None`` （默认）时：新版 sklearn（>=1.3）按决策树学到的缺失值路由方向处理；
        旧版 sklearn 无原生缺失支持，含缺失数据需传入本参数。传入数值时，训练/预测/
        规则评估均将缺失等价为该数值，使规则命中样本数与决策树节点样本数完全一致，
        并兼容不支持原生缺失的旧版 sklearn（例如训练前已将缺失填充为 -999，则传入
        ``missing=-999`` ）。

    :type missing: Optional[float]

    :param target: 默认值为 ``'target'`` 。目标变量列名（0=好样本，1=坏样本）
    :type target: str
    :param features: 特征名或特征名列表（默认自动从数据中推断数值列）
    :type features: FeatureNames
    :param feature_map: 默认值为 ``None`` 。字段名到字段含义的映射，用于节点规则报告展示
    :type feature_map: Optional[Dict[str, str]]
    :param tree_params: 决策树参数字典，默认值如下：

    ::

        ============ ================================
        参数          默认值
        ============ ================================
        criterion     'gini'
        splitter      'best'
        max_depth     2
        min_samples_split  2
        min_samples_leaf   1
        random_state  0
        ============ ================================


    :type tree_params: Optional[Dict[str, Any]]

    **参考样例**

    >>> from hscredit.report.mining import DecisionTreeAnalyzer
    >>> analyzer = DecisionTreeAnalyzer(target='target', features=['age', 'income'])
    >>> analyzer.fit(df_train)
    >>> # 在测试集上评估
    >>> metrics = analyzer.evaluate([('测试集', df_test)], metric_type='ks')
    >>> print(metrics)
    >>> # 获取规则表
    >>> rules = analyzer.get_rules()
    >>> print(rules)
    >>> # 导出树图
    >>> analyzer.export_tree('tree.dot')

    :param kwargs: 传给内部决策树模型的扩展配置。
    """

    def __init__(
        self,
        target: str = "target",
        features: FeatureNames = None,
        tree_params: Optional[Dict[str, Any]] = None,
        missing: Optional[float] = None,
        n_jobs: Optional[Union[int, float]] = -1,
        parallel_backend: Optional[str] = None,
        parallel_config: Optional[Dict[str, Any]] = None,
        feature_map: Optional[Dict[str, str]] = None,
        rule_filter=None,
        **kwargs: Any,
    ):
        """初始化决策树训练器。

        :param target: 目标变量列名（0=好样本，1=坏样本）
        :param features: 默认 None 自动推断数值特征；支持字符串或一维 list、tuple、ndarray、Index；fit 的显式值优先。
        :param tree_params: 决策树参数字典，默认值如下：

            ============ ================================
            参数          默认值
            ============ ================================
            criterion     'gini'
            splitter      'best'
            max_depth     2
            min_samples_split  2
            min_samples_leaf   1
            random_state  0
            ============ ================================

        :param missing: 缺失值的等价填充数值（可选），按 sklearn 版本自动适配缺失处理。
            ``None`` （默认）时：新版 sklearn（>=1.3）按决策树学到的缺失值路由方向处理；
            旧版 sklearn 无原生缺失支持，含缺失数据需传入本参数。传入数值时，训练/预测/
            规则评估均将缺失等价为该数值，使规则命中样本数与决策树节点样本数完全一致，
            并兼容不支持原生缺失的旧版 sklearn（例如训练前已将缺失填充为 -999，则传入
            ``missing=-999`` ）。

        :param n_jobs: 并行总预算，默认 -1 自动调度；1 或 None 串行，正整数为 worker 上限，
            (0, 1) 浮点数为物理核比例。规则评估及 Excel 数据集计算、特征分箱共用该预算。
        :param parallel_backend: 默认 None 自动选择；loky 为多进程，threading 为多线程。
        :param parallel_config: 默认 None；复用 hscredit 并行配置，如 batch_size、pre_dispatch、
            max_nbytes、inner_max_num_threads；不能在字典中重复指定 n_jobs 或 backend。
        :param feature_map: 默认 None；字段名到业务含义的映射，report/get_rule_table 的显式值优先。
        :param rule_filter: 默认 None 不筛选；显式字典配置 leaf_only、metric（默认 lift）、
            threshold（默认 1）、operator（默认 >=）、min_samples 和 max_samples；metric 仅支持 lift、badrate。
            样本量整数为个数、[0, 1] 浮点数为比例；仅按训练集订单口径筛选报告规则。
            badrate 的 threshold > 1 按坏样本个数筛选，<= 1 按坏样本率筛选（1 表示 100%）；operator 保持生效。
        :param kwargs: sklearn DecisionTreeClassifier 的其他参数，直接透传给底层分类器。
            例如：`ccp_alpha=0.01`、`class_weight='balanced'`、`min_weight_fraction_leaf=0.1` 等。
        """
        self.target = target
        self.features = features
        self.tree_params = tree_params
        self.missing = missing
        self.n_jobs = n_jobs
        self.parallel_backend = parallel_backend
        self.parallel_config = parallel_config
        self.feature_map = feature_map
        from ._rule_filter import normalize_rule_filter

        normalize_rule_filter(rule_filter)
        self.rule_filter = rule_filter
        self._sklearn_kwargs: Dict[str, Any] = kwargs
        self.features_: List[str] = []

        # 默认树参数
        self._default_params = {
            "criterion": "gini",
            "splitter": "best",
            "max_depth": 2,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "min_weight_fraction_leaf": 0.0,
            "max_features": None,
            "random_state": 0,
            "max_leaf_nodes": None,
            "min_impurity_decrease": 0.0,
            "class_weight": None,
            "ccp_alpha": 0.0,
        }

        # 内部状态
        self.clf: Optional[DecisionTreeClassifier] = None
        self._data: Optional[pd.DataFrame] = None
        self._df_rules: Optional[pd.DataFrame] = None
        self._is_fitted: bool = False
        self._dot_data: Optional[str] = None
        self.__tree_info_cache: Optional[_TreeInfo] = None
        self.edit_history_ = []
        self._manual_split_nodes: set = set()  # 兼容 tree_viz._extract_tree_from_mte()

    @property
    def _tree_info(self) -> _TreeInfo:
        """提供 _TreeInfo 接口代理，兼容 tree_viz 等工具的 _tree_info 访问模式。

        注意：DecisionTreeAnalyzer 底层是 sklearn 树，不支持 manual_split 干预。
        """
        self._check_fitted()
        if self.__tree_info_cache is None:
            n_classes = getattr(self.clf, "n_classes_", getattr(self.clf.tree_, "n_classes", 2))
            n_classes = int(np.asarray(n_classes).ravel()[0])
            self.__tree_info_cache = _TreeInfo(
                self.features_,
                n_classes,
            )
            tree = self.clf.tree_
            self.__tree_info_cache.children_left = list(tree.children_left)
            self.__tree_info_cache.children_right = list(tree.children_right)
            self.__tree_info_cache.feature = list(tree.feature)
            self.__tree_info_cache.threshold = list(tree.threshold)
            self.__tree_info_cache.n_node_samples = list(tree.n_node_samples)
            self.__tree_info_cache.value = [list(v) for v in tree.value]
            self.__tree_info_cache.impurity = list(tree.impurity)
            self.__tree_info_cache.missing_go_to_left = list(getattr(tree, "missing_go_to_left", [0] * len(tree.feature)))
        return self.__tree_info_cache

    # -------------------------------------------------------------------------
    # 训练
    # -------------------------------------------------------------------------

    @analysis_inputs("X", roles=())
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[Union[pd.Series, np.ndarray]] = None,
        features: FeatureNames = None,
        tree_params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> "DecisionTreeAnalyzer":
        """在临时副本中训练，并在全部成功后提交拟合状态。

        :param tree_params: 本次训练的决策树参数字典，用于更新实例树配置。 默认 ``None``。
        :param kwargs: 本次训练的扩展树参数。
        :param X: 训练 DataFrame，包含候选特征；未单独传入 y 时需包含目标列。
        :param y: 与训练样本对齐的标签；None 时从构造参数 target 指定的列读取。 默认 ``None``。
        :param features: 用于树训练的特征名序列；None 使用符合输入约定的特征列。 默认 ``None``。
        :return: 拟合后的分析器自身。
        """
        resolved_feature_names = features
        working = copy.deepcopy(self)
        working._fit_inplace(
            X,
            y,
            features=resolved_feature_names,
            tree_params=tree_params,
            **kwargs,
        )
        _commit_transactional_state(
            self,
            working,
            (
                "target",
                "features",
                "tree_params",
                "missing",
                "n_jobs",
                "parallel_backend",
                "parallel_config",
                "feature_map",
            ),
        )
        return self

    def _fit_inplace(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[Union[pd.Series, np.ndarray]] = None,
        features: FeatureNames = None,
        tree_params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> "DecisionTreeAnalyzer":
        """训练决策树。

        支持两种 API 风格：

        - **sklearn 风格** ： ``fit(X, y)`` ， ``X`` 为特征矩阵（DataFrame/ndarray）， ``y`` 为标签；

        - **scorecardpipeline 风格** ： ``fit(df, features=[...])`` ， ``df`` 含目标列，
          目标列名由初始化 ``target`` 指定。

        :param X: 特征矩阵（sklearn 风格）或含目标列的 DataFrame（scorecardpipeline 风格）
        :param y: 目标变量（可选）；传入时按 sklearn 风格解析，优先于 ``X`` 中的目标列
        :param features: 特征名或特征名列表（默认：scorecardpipeline 风格取除 target 外的数值列，
            未指定时回退到构造参数 ``features`` ）

        :param tree_params: 决策树参数字典（与构造参数合并，覆盖默认参数）
        :param kwargs: sklearn DecisionTreeClassifier 的其他参数，直接透传给底层分类器。
            优先级最高，会覆盖默认参数、tree_params 和构造参数中的同名值。

        :return: self

        **参考样例**

        >>> # scorecardpipeline 风格
        >>> analyzer = DecisionTreeAnalyzer(target='target')
        >>> analyzer.fit(df_train, features=['age', 'income', 'loan'])
        >>> # sklearn 风格
        >>> DecisionTreeAnalyzer(target='target').fit(X_train, y_train)
        >>> # 使用 ccp_alpha 后剪枝
        >>> DecisionTreeAnalyzer(target='target').fit(df_train, ccp_alpha=0.01)
        """
        self._parallel_execute(
            _tree_metric_dataset_worker,
            [],
            default_backend="threading",
            workload=_mining_workload(None, 0, operation="决策树并行配置校验"),
        )
        # 解析双 API：sklearn 风格 (X, y) 或 scorecardpipeline 风格 (df)
        resolved_features = features if features is not None else self.features
        df, self.features_ = _resolve_fit_data(X, y, resolved_features, self.target)

        # 过滤缺失数据
        self._data = df.loc[df[self.target].notna()].copy()

        # 合并参数：默认参数 → 构造参数 → 调用参数 → kwargs（优先级最高）
        params = {**self._default_params, **(self.tree_params or {})}
        if tree_params:
            params = {**params, **tree_params}
        params = {**params, **self._sklearn_kwargs, **kwargs}

        # 训练（按 sklearn 版本与 missing 自动处理缺失：指定 missing 则等价填充，
        # 新版 sklearn 原生支持缺失，旧版含缺失且未指定 missing 时给出明确提示）
        self.clf = DecisionTreeClassifier(**params)
        X = _prepare_training_features(self._data, self.features_, self.missing, "DecisionTreeAnalyzer")
        y = self._data[self.target].values
        self.clf.fit(X, y)

        self._is_fitted = True
        self.__tree_info_cache = None
        self._df_rules = _rule_generator(self.clf, self.features_, missing=self.missing)
        return self

    # -------------------------------------------------------------------------
    # 预测
    # -------------------------------------------------------------------------

    def predict(self, df: Optional[pd.DataFrame] = None) -> np.ndarray:
        """预测类别标签。

        :param df: 待预测数据（默认使用训练数据）
        :type df: Optional[pd.DataFrame]
        :return: 预测结果数组
        """
        self._check_fitted()
        data = df if df is not None else self._data
        return self.clf.predict(_tree_feature_values(data[self.features_], self.missing))

    def predict_proba(self, df: Optional[pd.DataFrame] = None) -> np.ndarray:
        """预测类别概率。

        :param df: 待预测数据（默认使用训练数据）
        :type df: Optional[pd.DataFrame]
        :return: 类别概率数组，形状 (n_samples, n_classes)
        """
        self._check_fitted()
        data = df if df is not None else self._data
        return self.clf.predict_proba(_tree_feature_values(data[self.features_], self.missing))

    def apply(self, df: Optional[pd.DataFrame] = None) -> np.ndarray:
        """返回每个样本所属叶子节点的编号。

        :param df: 待评估数据（默认使用训练数据）
        :type df: Optional[pd.DataFrame]
        :return: 叶子节点编号数组

        **参考样例**

        >>> leaf_ids = fitter.apply(df_test)
        >>> print(f"测试集样本分布在 {len(set(leaf_ids))} 个叶子节点")
        """
        self._check_fitted()
        data = df if df is not None else self._data
        return self.clf.apply(_tree_feature_values(data[self.features_], self.missing))

    # -------------------------------------------------------------------------
    # 评估
    # -------------------------------------------------------------------------

    def evaluate(
        self,
        test_data_list: List[Tuple[str, pd.DataFrame]],
        metric_type: str = "auc",
        top_rate: float = 0.1,
    ) -> List[Tuple[str, float]]:
        """评估模型性能。

        支持多种评估指标，计算训练集及多个测试集的指标值。

        :param test_data_list: 测试数据集列表，元素为 (数据集名称, DataFrame)
        :type test_data_list: List[Tuple[str, pd.DataFrame]]
        :param metric_type: 默认值为 ``'auc'`` 。评估指标类型

            .. list-table::
                :header-rows: 1

                * - 类型
                  - 说明
                * - ``'auc'``
                  - ROC AUC 分数（使用 predict_proba 的正类概率）
                * - ``'ks'``
                  - KS 统计量
                * - ``'lift'``
                  - top 客群的 LIFT 值
                * - ``'top'``
                  - top 客群坏样本率（与 lift 等价）

        :type metric_type: str

        :param top_rate: lift/top 指标计算时取 top 的比例（默认 10%）
        :type top_rate: float
        :return: 评估结果列表，元素为 (数据集名称, 指标值)

        **参考样例**

        >>> metrics = fitter.evaluate([('测试集', df_test)], metric_type='ks')
        >>> for name, value in metrics:
        ...     print(f'{name}: {value:.4f}')
        """
        self._check_fitted()
        if metric_type not in ("auc", "ks", "lift", "top"):
            raise ValueError(f"不支持的指标类型: {metric_type}，可选值: auc/ks/lift/top")

        datasets = [("训练集", self._data)] + list(test_data_list)
        tasks = [(self, name, data, metric_type, top_rate) for name, data in datasets]
        return self._parallel_execute(
            _tree_metric_dataset_worker,
            tasks,
            task_labels=[name for name, _ in datasets],
            default_backend="threading",
            has_parallel_children=False,
            workload=_mining_workload(
                self._data,
                len(tasks),
                operation="决策树数据集指标评估",
                cost_per_item=10.0,
            ),
        )

    def _calc_metric(
        self,
        y_prob: np.ndarray,
        y_true: np.ndarray,
        metric_type: str,
        top_rate: float,
    ) -> float:
        """计算单条数据的指定指标。"""
        if metric_type == "auc":
            return _auc(y_true, y_prob)
        elif metric_type == "ks":
            return _ks(y_true, y_prob)
        elif metric_type in ("lift", "top"):
            return _lift_local(y_true, y_prob, n_bins=int(top_rate * 100))

    def report(
        self,
        datasets: Optional[Union[pd.DataFrame, List[pd.DataFrame], Tuple[pd.DataFrame, ...], Dict[Any, pd.DataFrame]]] = None,
        target: Optional[TargetInput] = None,
        overdue: Optional[Union[str, List[str]]] = None,
        dpds: Optional[Union[int, float, List[Union[int, float]]]] = None,
        del_grey: bool = False,
        leaf_only: bool = False,
        feature_map: Optional[Dict[str, str]] = None,
        *,
        overdue_operator: str = ">",
        save=None,
        sheet="组合策略汇总",
        amount=None,
        date=None,
        freq="M",
        project_desc=None,
        data_source=None,
        long_format=True,
        methods=("quantile", "uniform", "tree"),
        bin_params=None,
        group=None,
        apply_rule_filter=True,
        handle_missing_target="drop",
        **kwargs: Any,
    ) -> Union[pd.DataFrame, List[pd.DataFrame], Dict[Any, pd.DataFrame]]:
        """在新数据集上评估决策树各节点规则的效果。

        对每个节点（含分裂节点和叶子节点），将其规则路径解析为  :class:`Rule`  对象，
        直接调用  :meth:`Rule.report`  计算统计指标，取其中"命中"分箱对应的结果行汇总，
        得到各节点在新数据上的效果报告。

        **参数**

        :param apply_rule_filter: 默认 True；应用初始化配置的规则筛选，False 返回完整规则。
        :param group: 默认 None；样本分布的分组字段或字段列表，可与 date 同时使用。
        :param methods: 默认等频、等距、决策树三种方法；用于规则特征分箱效果页。
        :param bin_params: 默认 None；复用 feature_binning_summary 的公共或按方法配置参数。
        :param long_format: 默认 True 按标签返回长表，False 保留多标签宽表；同样控制 Excel 展示。
        :param date: 默认 None；日期字段，输出与模型报告同口径的样本时间分布。
        :param freq: 默认 'M'；日期统计频率。
        :param project_desc: 默认 None；项目目标和取样逻辑说明。
        :param data_source: 默认 None；数据来源说明。
        :param save: 默认 None；文件路径或 hscredit ExcelWriter；传入 writer 时仅写入，不保存或关闭。在单页输出基本信息、预测性能、挖掘摘要及各数据集的树图与规则表；传入 amount 时同时输出订单和金额口径。
        :param sheet: 默认“组合策略汇总”；工作表名称或 openpyxl Worksheet，名称最长 24 字符。
        :param amount: 默认 None；金额列名。Excel 报告要求训练数据及各评估数据集均包含该列；
            同时展示订单/金额口径，返回值为金额口径规则表。仅返回规则表时也支持 Rule.report 的一维金额数据。
        :param datasets: 默认 None 使用训练数据； 待评估数据集，支持单个 DataFrame、DataFrame 列表、
            或 ``{名称: DataFrame}`` 字典；返回结果类型与输入保持一致

        :type datasets: pandas.DataFrame or list or tuple or dict or None
        :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
            或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
            callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
            None 且未指定逾期模式时沿用拟合时的 ``self.target``。
        :type target: Optional[TargetInput]
        :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
            与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
        :type overdue: Optional[Union[str, List[str]]]
        :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
            必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
        :type dpds: Optional[Union[int, float, List[Union[int, float]]]]
        :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
            逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
            ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
            默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
        :type del_grey: bool
        :param leaf_only: 是否仅评估叶子节点，默认 False（评估所有节点）
        :type leaf_only: bool
        :param feature_map: 默认值为 ``None`` 。字段名到字段含义的映射，显式传入时覆盖构造参数
        :type feature_map: Optional[Dict[str, str]]
        :param kwargs: 其余传递给  :meth:`Rule.report`  的参数（如 ``amount`` 、 ``margins`` ）
        :return: 各节点效果评估表（DataFrame），结构与输入一致：
            单个 DataFrame 输入返回单个 DataFrame，列表输入返回 DataFrame 列表，
            字典输入返回 ``{名称: DataFrame}`` 字典

        **参考样例**

        >>> result = fitter.report(df_test, target='target')
        >>> results = fitter.report([df_test1, df_test2], target='target')
        >>> results = fitter.report({'测试集1': df_test1, '测试集2': df_test2}, target='target')
        >>> # 多标签（逾期天数）联合分析
        >>> result = fitter.report(df_test, overdue=['MOB1'], dpds=[7, 3, 0])

        :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
            满足比较条件记为坏样本(1)，否则为好样本(0)。
            ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
            ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

        :type overdue_operator: str

        :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
        """
        from ._tree_report import reject_legacy_tree_keywords

        reject_legacy_tree_keywords(kwargs)
        kwargs["amount"] = amount
        validate_overdue_operator(overdue_operator)
        kwargs["overdue_operator"] = overdue_operator
        self._check_fitted()
        datasets = self._data if datasets is None else datasets
        if save is not None or isinstance(sheet, Worksheet):
            from ._tree_report import tree_report_excel

            kwargs.pop("overdue_operator", None)
            return tree_report_excel(
                self,
                datasets,
                target=target,
                overdue=overdue,
                dpds=dpds,
                del_grey=del_grey,
                leaf_only=leaf_only,
                feature_map=feature_map,
                overdue_operator=overdue_operator,
                save=save,
                sheet=sheet,
                date=date,
                freq=freq,
                project_desc=project_desc,
                data_source=data_source,
                long_format=long_format,
                methods=methods,
                bin_params=bin_params,
                group=group,
                apply_rule_filter=apply_rule_filter,
                **kwargs,
                handle_missing_target=handle_missing_target,
            )
        if datasets is None:
            raise InputValidationError("report 需要数据集，请传入 datasets 或先 fit 训练数据")

        if isinstance(datasets, dict):
            names = list(datasets)
            data_values = list(datasets.values())
        elif isinstance(datasets, (list, tuple)):
            names = None
            data_values = list(datasets)
        else:
            names = None
            data_values = [datasets]

        resolved_feature_map = resolve_feature_map(self.feature_map, feature_map)
        tasks = [
            (
                self,
                data,
                target if target is not None else (self.target if overdue is None else None),
                overdue,
                dpds,
                del_grey,
                leaf_only,
                resolved_feature_map,
                dict(kwargs),
            )
            for data in data_values
        ]
        results = self._parallel_execute(
            _tree_report_dataset_worker,
            tasks,
            task_labels=names if names is not None else list(range(len(tasks))),
            default_backend="threading",
            has_parallel_children=True,
            workload=_mining_workload(
                max(data_values, key=len, default=None),
                len(tasks),
                operation="决策树多数据集报告",
                cost_per_item=16.0,
                has_parallel_children=True,
            ),
        )
        result = dict(zip(names, results)) if isinstance(datasets, dict) else (results if isinstance(datasets, (list, tuple)) else results[0])

        from ._tree_report import format_rule_tables

        from ._rule_filter import filter_rule_tables

        return format_rule_tables(filter_rule_tables(self, result, apply_rule_filter), long_format)

    def _report_one_dataset(
        self,
        data,
        *,
        target,
        overdue,
        dpds,
        del_grey,
        leaf_only,
        feature_map,
        report_kwargs,
        handle_missing_target="drop",
    ):
        """计算单个数据集的节点报告，供模块级 worker 调用。
        :param handle_missing_target: 缺失标签策略：drop 剔除（默认）、positive 归正、negative 归负、raise 报错；与 del_grey 独立。
        """
        return _node_hit_report(
            self._df_rules,
            self._format_rule,
            data,
            target=target,
            overdue=overdue,
            dpds=dpds,
            del_grey=del_grey,
            leaf_only=leaf_only,
            feature_map=feature_map,
            adjusted_nodes=self._manual_split_nodes,
            n_jobs=_effective_nested_n_jobs(self.n_jobs),
            parallel_backend=self.parallel_backend,
            parallel_config=self.parallel_config,
            **report_kwargs,
            handle_missing_target=handle_missing_target,
        )

    def get_leaf_node_ids(self) -> List[int]:
        """获取所有叶子节点的 ID 列表。"""
        self._check_fitted()
        return self._df_rules.loc[self._df_rules["if_leaf"].astype(bool), "node"].tolist() or [0]

    # -------------------------------------------------------------------------
    # 规则提取
    # -------------------------------------------------------------------------

    def get_rules(self, leaf_only: bool = True) -> List[Rule]:
        """将树的叶子节点转换为 Rule 对象列表。

        :param leaf_only: 默认 True 仅返回叶节点；False 返回包括根节点的全部路径规则。
        :return: Rule 对象列表，每个 Rule 对应一个叶子节点

        **参考样例**

        >>> rules = fitter.get_rules()
        >>> for rule in rules:
        ...     report = rule.report(df_test, target='target')
        """
        self._check_fitted()
        rules: List[Rule] = []
        if 0 not in self._df_rules["node"].values and (not leaf_only or self._df_rules.empty):
            rules.append(Rule("True", name="DecisionTree_N0", description="全部样本"))
        leaf_rules = self._df_rules[self._df_rules["if_leaf"]] if leaf_only else self._df_rules
        for _, row in leaf_rules.iterrows():
            rule = self._format_rule(row["rule_list"])
            if rule is None:
                rule = Rule("True", description="全部样本")
            rule.name = f"DecisionTree_N{int(row['node'])}"
            rules.append(rule)
        return rules

    def get_rule_table(
        self,
        datasets: Optional[Union[pd.DataFrame, List[pd.DataFrame], Tuple[pd.DataFrame, ...], Dict[Any, pd.DataFrame]]] = None,
        target: Optional[TargetInput] = None,
        overdue: Optional[Union[str, List[str]]] = None,
        dpds: Optional[Union[int, float, List[Union[int, float]]]] = None,
        del_grey: bool = False,
        leaf_only: bool = False,
        *,
        overdue_operator: str = ">",
        long_format=True,
        amount=None,
        feature_map=None,
        apply_rule_filter=True,
        handle_missing_target="drop",
        **kwargs: Any,
    ) -> Union[pd.DataFrame, List[pd.DataFrame], Dict[Any, pd.DataFrame]]:
        """获取决策树所有节点（分裂节点+叶子节点）的规则效果表。

        从每个节点提取规则路径，解析为  :class:`Rule`  对象后调用  :meth:`Rule.report`
        在数据集上计算命中效果，取其中"命中"分箱对应的结果行汇总。各节点统计口径
        与  :meth:`report`  完全一致（均基于规则在数据集上的真实命中情况计算，而非
        读取决策树内部存储的节点样本统计），便于与人工分裂结果横向对比。

        **参数**

        :param apply_rule_filter: 默认 True；按初始化配置在训练集筛选，False 返回完整规则。
        :param amount: 默认 None；金额列名或一维金额数据，传给 report，口径保持一致。
        :param feature_map: 默认 None 沿用构造配置；本次字段含义映射，显式值优先。
        :param long_format: 默认 True 按标签返回长表，False 保留原多标签宽表。
        :param datasets: DataFrame、表格列表/元组或名称到 DataFrame 的字典；默认 None 使用保存的训练数据。
        :type datasets: Optional[Union[pd.DataFrame, List[pd.DataFrame], Tuple[pd.DataFrame, ...], Dict[Any, pd.DataFrame]]]
        :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
            或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
            callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
            None 且未指定逾期模式时沿用拟合时的 ``self.target``。
        :type target: Optional[TargetInput]
        :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
            与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
        :type overdue: Optional[Union[str, List[str]]]
        :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
            必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
        :type dpds: Optional[Union[int, float, List[Union[int, float]]]]
        :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
            逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
            ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
            默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
        :type del_grey: bool
        :param leaf_only: 是否仅返回叶子节点，默认 False
        :type leaf_only: bool
        :param kwargs: 其余传递给  :meth:`Rule.report`  的参数（如 ``amount`` 、 ``margins`` ）
        :return: 规则效果表，列结构与  :meth:`report`  一致（节点编号、是否叶子、
            指标含义、组合策略、是否调整、分箱、样本总数、样本占比、好样本数、
            坏样本数、坏样本率、LIFT值、坏账改善、风险拒绝比等）

        **参考样例**

        >>> table = fitter.get_rule_table()            # 在训练数据上评估
        >>> table = fitter.get_rule_table(df_test)     # 在新数据上评估

        :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
            满足比较条件记为坏样本(1)，否则为好样本(0)。
            ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
            ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

        :type overdue_operator: str

        :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
        """
        from ._tree_report import reject_legacy_tree_keywords

        reject_legacy_tree_keywords(kwargs)
        validate_overdue_operator(overdue_operator)
        kwargs["overdue_operator"] = overdue_operator
        self._check_fitted()
        data = datasets if datasets is not None else self._data
        if data is None:
            raise InputValidationError("get_rule_table 需要数据集计算规则效果：请传入 datasets 参数，" "或先通过 fit() 提供训练数据")
        return self.report(
            data,
            target=target,
            overdue=overdue,
            dpds=dpds,
            del_grey=del_grey,
            leaf_only=leaf_only,
            long_format=long_format,
            amount=amount,
            feature_map=feature_map,
            apply_rule_filter=apply_rule_filter,
            **kwargs,
            handle_missing_target=handle_missing_target,
        )

    _rule_list_to_text = staticmethod(_binary_rule_text)
    _rule_to_expr = staticmethod(_binary_rule_expression)

    def _format_rule(self, rule_list: List) -> Optional[Rule]:
        """将规则列表解析为  :class:`Rule`  对象。

        - ``expr`` ：pandas eval 表达式（用于 predict / report 等规则评估）

        - ``name`` / ``description`` ：可读的中文规则串（用于表格展示）

        根节点对应的空规则返回 None。

        :param rule_list: 规则列表，元素为 ``[特征名, 操作符, 阈值, 是否含缺失]``
            （第 4 个元素标记该条件是否需纳入缺失样本，由决策树缺失值路由方向决定）

        :return: 解析得到的 Rule 对象；空规则返回 None
        """
        if not rule_list:
            return None
        text = self._rule_list_to_text(rule_list)
        expr = self._rule_to_expr(rule_list)
        return Rule(expr=expr, name=text, description=text)

    # -------------------------------------------------------------------------
    # 可视化与导出
    # -------------------------------------------------------------------------

    def export_tree(
        self,
        out_file: Optional[str] = None,
        max_depth: Optional[int] = None,
        class_names: Optional[List[str]] = None,
    ) -> str:
        """导出决策树为 DOT 格式。

        :param out_file: 默认值为 ``None`` 。输出 .dot 文件路径（可选，指定时同时写入文件）
        :type out_file: Optional[str]
        :param max_depth: 默认值为 ``None`` 。最大显示深度（None=全部显示）
        :type max_depth: Optional[int]
        :param class_names: 类别名列表，默认 ['好', '坏']
        :type class_names: Optional[List[str]]
        :return: DOT 格式字符串

        **参考样例**

        >>> dot = fitter.export_tree('tree.dot')
        >>> with open('tree.dot') as f:
        ...     print(f.read())
        """
        self._check_fitted()
        if class_names is None:
            class_names = ["好", "坏"]
        return _export_dot_data(
            self.clf,
            self.features_,
            class_names=class_names,
            out_file=out_file,
            max_depth=max_depth,
        )

    def plot(
        self,
        backend: str = "matplotlib",
        save: Optional[str] = None,
        title: str = "",
        **kwargs: Any,
    ) -> Any:
        """绘制当前决策树结构。

        :param backend: 默认值为 ``'matplotlib'`` 。渲染后端，可选 ``matplotlib`` / ``pyecharts`` / ``graphviz``
        :type backend: str
        :param save: 默认值为 ``None`` 。保存路径（可选）
        :type save: Optional[str]
        :param title: 默认值为 ``''`` 。图表标题
        :type title: str
        :param kwargs: 其余参数透传给  :func:`hscredit.core.viz.plot_tree`
        :return: matplotlib Figure / pyecharts Chart / graphviz Source

        **参考样例**

        >>> analyzer = DecisionTreeAnalyzer(target='target').fit(df, features=['age', 'income'])
        >>> fig = analyzer.plot()
        >>> analyzer.plot(backend='graphviz', save='tree.pdf')
        """
        self._check_fitted()
        from ...core.viz.tree_plots import plot_tree

        kwargs.setdefault("feature_names", self.features_)
        return plot_tree(self, backend=backend, save=save, title=title, **kwargs)

    def save(
        self,
        file_path: str,
        include_data: bool = True,
    ) -> None:
        """将决策树保存为 pickle 文件。

        :param file_path: 保存路径
        :type file_path: str
        :param include_data: 是否包含训练数据（默认 True，保存后可直接 load 并 evaluate）
        :type include_data: bool

        **参考样例**

        >>> fitter.save('dt_model.pkl')
        """
        self._check_fitted()
        payload = {
            "clf": self.clf,
            "features": self.features_,
            "target": self.target,
            "tree_params": self.tree_params,
            "missing": self.missing,
            "feature_map": self.feature_map,
        }
        if include_data and self._data is not None:
            payload["_data"] = self._data
        with open(file_path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, file_path: str) -> "DecisionTreeAnalyzer":
        """从 pickle 文件加载决策树。

        :param file_path: 模型文件路径
        :type file_path: str
        :return: 加载后的 DecisionTreeAnalyzer 实例

        **参考样例**

        >>> analyzer2 = DecisionTreeAnalyzer.load('dt_model.pkl')
        """
        with open(file_path, "rb") as f:
            payload = pickle.load(f)
        instance = cls(
            target=payload["target"],
            features=payload.get("features", payload.get("feature_list")),
            tree_params=payload["tree_params"],
            missing=payload.get("missing"),
            feature_map=payload.get("feature_map"),
        )
        instance.clf = payload["clf"]
        instance.features_ = list(payload.get("features", payload.get("feature_list", [])))
        instance._is_fitted = True
        if "_data" in payload:
            instance._data = payload["_data"]
        instance.__tree_info_cache = None
        instance._df_rules = _rule_generator(instance.clf, instance.features_, missing=instance.missing)
        return instance

    # -------------------------------------------------------------------------
    # 辅助方法
    # -------------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """检查是否已训练。"""
        if not self._is_fitted:
            raise RuntimeError("请先调用 fit() 方法训练决策树")

    def __repr__(self) -> str:
        if self._is_fitted:
            n_leaves = int(self._df_rules["if_leaf"].sum()) if self._df_rules is not None else 0
            return f"DecisionTreeAnalyzer(target='{self.target}', " f"features={self.features_}, " f"leaves={n_leaves})"
        return "DecisionTreeAnalyzer(not fitted)"


# ============================================================================
# ManualTreeExtractor：人工干预决策树节点分裂
# ============================================================================


class ManualTreeExtractor(ParallelizableMixin):
    """人工决策树提取器。

    支持对 sklearn 决策树进行 **人工指定分裂节点** 后重新训练，
    适合将业务经验注入数据驱动模型。

    核心流程：

    1. 用数据训练一棵基础决策树（或直接指定特征/阈值）

    2. 人工在指定节点分裂（manual_split），指定特征和阈值

    3. 获取规则表或在新数据集上评估效果

    **参数**

    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]

    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :type n_jobs: Optional[Union[int, float]]

    :param target: 目标变量列名（坏样本标签，0=好，1=坏），默认 'target'
    :type target: str
    :param max_depth: 树的最大深度，默认 2
    :type max_depth: int
    :param min_samples_split: 分裂节点最小样本数，默认 10
    :type min_samples_split: int
    :param min_samples_leaf: 叶子节点最小样本数，默认 5
    :type min_samples_leaf: int
    :param random_state: 随机种子，默认 0
    :type random_state: int
    :param features: 参与建树的字段名或字段名列表，默认None（自动推断数值字段）
    :type features: FeatureNames
    :param feature_map: 默认值为 ``None`` 。字段名到字段含义的映射，用于节点规则报告展示
    :type feature_map: Optional[Dict[str, str]]
    :param missing: 默认值为 ``None`` 。缺失值的等价填充数值（可选），参考  :class:`DecisionTreeAnalyzer`
    :type missing: Optional[float]

    **参考样例**

    >>> from hscredit.report.mining import ManualTreeExtractor
    >>> ext = ManualTreeExtractor(target='target', max_depth=2)
    >>> ext.fit(df, features=['age', 'income'])
    >>> # 人工分裂：指定在某节点用某特征+阈值分裂
    >>> ext.manual_split(df_sub, feature='age', threshold=35, node=1)
    >>> # 获取规则表
    >>> print(ext.get_rule_table())
    >>> # 在新数据上评估
    >>> print(ext.report(df_test))
    >>> # 获取 Rule 对象
    >>> rules = ext.get_rules()

    :param kwargs: 透传给 sklearn DecisionTreeClassifier 的扩展配置，例如 criterion、class_weight、ccp_alpha。
    """

    def __init__(
        self,
        target: str = "target",
        max_depth: int = 2,
        min_samples_split: int = 10,
        min_samples_leaf: int = 5,
        random_state: int = 0,
        missing: Optional[float] = None,
        n_jobs: Optional[Union[int, float]] = -1,
        parallel_backend: Optional[str] = None,
        parallel_config: Optional[Dict[str, Any]] = None,
        features: FeatureNames = None,
        feature_map: Optional[Dict[str, str]] = None,
        rule_filter=None,
        **kwargs: Any,
    ):
        """初始化人工决策树提取器。

        :param target: 目标变量列名（坏样本标签，0=好，1=坏），默认 'target'
        :param max_depth: 树的最大深度，默认 2
        :param min_samples_split: 分裂节点最小样本数，默认 10
        :param min_samples_leaf: 叶子节点最小样本数，默认 5
        :param random_state: 随机种子，默认 0
        :param missing: 缺失值的等价填充数值（可选），按 sklearn 版本自动适配缺失处理。
            ``None`` （默认）时：新版 sklearn（>=1.3）按决策树学到的缺失值路由方向处理；
            旧版 sklearn 无原生缺失支持，含缺失数据需传入本参数。传入数值时，训练/分裂/
            规则评估均将缺失等价为该数值，使规则命中样本数与决策树节点样本数完全一致，
            并兼容不支持原生缺失的旧版 sklearn。

        :param n_jobs: 并行总预算，默认 -1 自动调度；1 或 None 串行，正整数为 worker 上限，
            (0, 1) 浮点数为物理核比例。规则评估及 Excel 数据集计算、特征分箱共用该预算。
        :param parallel_backend: 默认 None 自动选择；loky 为多进程，threading 为多线程。
        :param parallel_config: 默认 None；复用 hscredit 并行配置，如 batch_size、pre_dispatch、
            max_nbytes、inner_max_num_threads；不能在字典中重复指定 n_jobs 或 backend。
        :param feature_map: 默认 None；字段名到业务含义的映射，report/get_rule_table 的显式值优先。
        :param features: 默认 None 自动推断数值特征；支持字符串或由字符串组成的一维 list、tuple、ndarray、Index。
            fit 的显式 features 优先，字段不得包含 target。
        :param rule_filter: 默认 None 不筛选；显式字典配置 leaf_only、metric（默认 lift）、
            threshold（默认 1）、operator（默认 >=）、min_samples 和 max_samples；metric 仅支持 lift、badrate。
            样本量整数为个数、[0, 1] 浮点数为比例；仅按训练集订单口径筛选报告规则。
            badrate 的 threshold > 1 按坏样本个数筛选，<= 1 按坏样本率筛选（1 表示 100%）；operator 保持生效。
        :param kwargs: sklearn DecisionTreeClassifier 的其他参数，直接透传给底层分类器。
            例如：`ccp_alpha=0.01`、`class_weight='balanced'`、`criterion='entropy'` 等。
        """
        self.target = target
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.missing = missing
        self.n_jobs = n_jobs
        self.parallel_backend = parallel_backend
        self.parallel_config = parallel_config
        self.features = features
        self.feature_map = feature_map
        from ._rule_filter import normalize_rule_filter

        normalize_rule_filter(rule_filter)
        self.rule_filter = rule_filter
        self._sklearn_kwargs: Dict[str, Any] = kwargs

        # 内部状态
        self._data: Optional[pd.DataFrame] = None
        self._feature_list: List[str] = []
        self._n_total_samples: int = 0
        self._overall_badrate: float = 0.0
        self._tree_info: Optional[_TreeInfo] = None
        self._df_rules: Optional[pd.DataFrame] = None
        self._is_fitted: bool = False
        self._sklearn_clf: Optional[DecisionTreeClassifier] = None
        # 追踪经 manual_split 人工修改过的节点 ID
        self.edit_history_ = []
        self._manual_split_nodes: set = set()

    @classmethod
    def from_sklearn(
        cls,
        clf: DecisionTreeClassifier,
        features: Optional[List[str]] = None,
        target: Optional[TargetInput] = None,
        missing: Optional[float] = None,
        feature_map: Optional[Dict[str, str]] = None,
    ) -> "ManualTreeExtractor":
        """从已训练的 sklearn DecisionTreeClassifier 创建 ManualTreeExtractor。

        适用于想先训练好树结构，再进行人工干预分裂的场景。

        **参数**

        :param clf: 已训练的 sklearn DecisionTreeClassifier
        :type clf: DecisionTreeClassifier
        :param features: 特征名列表（默认从 clf.feature_names_in_ 推断）
        :type features: Optional[List[str]]
        :param target: 目标变量名（仅用于存储，不参与训练），默认 'target'
        :type target: Optional[TargetInput]
        :param missing: 默认值为 ``None`` 。缺失值的等价填充数值（可选），参考  :class:`DecisionTreeAnalyzer`
        :type missing: Optional[float]
        :return: ManualTreeExtractor 实例（已 fitted 状态）

        **参考样例**

        >>> from sklearn.tree import DecisionTreeClassifier
        >>> from hscredit.report.mining import ManualTreeExtractor
        >>> clf = DecisionTreeClassifier(max_depth=3, random_state=42)
        >>> clf.fit(X, y)
        >>> mte = ManualTreeExtractor.from_sklearn(clf, features=features)
        >>> mte.manual_split(df, feature='age', threshold=35, node=1)

        :param feature_map: 原始特征名到业务展示名称的映射；不改变规则使用的字段名。 默认 ``None``。
        """
        if features is None:
            features = list(getattr(clf, "feature_names_in_", []))

        n_classes = clf.tree_.n_classes_[0] if hasattr(clf.tree_, "n_classes_") else 2
        instance = cls(
            target=target,
            max_depth=clf.max_depth,
            random_state=getattr(clf, "random_state", 0),
            missing=missing,
            features=features,
            feature_map=feature_map,
        )
        instance._feature_list = list(features)
        instance._n_total_samples = int(clf.tree_.n_node_samples[0]) if clf.tree_.n_node_samples.size > 0 else 0
        instance._data = None
        instance._overall_badrate = 0.0
        instance._tree_info = _TreeInfo(features, n_classes)
        instance.edit_history_ = []
        instance._manual_split_nodes = set()
        instance._is_fitted = True
        instance._sklearn_clf = clf
        instance._sync_from_sklearn()
        instance._generate_rules()
        return instance

    # -------------------------------------------------------------------------
    # fit / 自动建树
    # -------------------------------------------------------------------------

    @analysis_inputs("X", roles=())
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[Union[pd.Series, np.ndarray]] = None,
        features: FeatureNames = None,
        max_depth: Optional[int] = None,
        min_samples_split: Optional[int] = None,
        min_samples_leaf: Optional[int] = None,
        **kwargs: Any,
    ) -> "ManualTreeExtractor":
        """串行构建临时树，全部成功后原子提交拟合状态。

        :param max_depth: 本次拟合的树最大深度，None 沿用实例配置。 默认 ``None``。
        :param min_samples_split: 分裂节点所需最小样本数或占比，None 沿用实例配置。 默认 ``None``。
        :param min_samples_leaf: 叶子节点最小样本数或占比，None 沿用实例配置。 默认 ``None``。
        :param kwargs: 传给内部决策树的其他训练配置。
        :param X: 训练 DataFrame，包含候选特征；未单独传入 y 时需包含目标列。
        :param y: 与训练样本对齐的标签；None 时从构造参数 target 指定的列读取。 默认 ``None``。
        :param features: 用于树训练的特征名序列；None 使用符合输入约定的特征列。 默认 ``None``。
        :return: 拟合后的提取器自身。
        """
        resolved_feature_names = features
        working = copy.deepcopy(self)
        working._fit_inplace(
            X,
            y,
            features=resolved_feature_names,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            **kwargs,
        )
        _commit_transactional_state(
            self,
            working,
            (
                "target",
                "max_depth",
                "min_samples_split",
                "min_samples_leaf",
                "random_state",
                "missing",
                "n_jobs",
                "parallel_backend",
                "parallel_config",
                "features",
                "feature_map",
            ),
        )
        return self

    def _fit_inplace(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[Union[pd.Series, np.ndarray]] = None,
        features: FeatureNames = None,
        max_depth: Optional[int] = None,
        min_samples_split: Optional[int] = None,
        min_samples_leaf: Optional[int] = None,
        **kwargs: Any,
    ) -> "ManualTreeExtractor":
        """训练基础决策树。

        使用数据训练一棵标准 sklearn 决策树。后续可通过 manual_split
        在指定节点人工干预分裂。支持两种 API 风格：

        - **sklearn 风格** ： ``fit(X, y)`` ， ``X`` 为特征矩阵（DataFrame/ndarray）， ``y`` 为标签；

        - **scorecardpipeline 风格** ： ``fit(df, features=[...])`` ， ``df`` 含目标列，
          目标列名由初始化 ``target`` 指定。

        **参数**

        :param X: 特征矩阵（sklearn 风格）或含目标列的 DataFrame（scorecardpipeline 风格）
        :param y: 目标变量（可选）；传入时按 sklearn 风格解析，优先于 ``X`` 中的目标列
        :param features: 特征名或特征名列表（默认回退到构造参数 ``features`` ，
            两者均未传入时使用除 target 外的所有数值列）

        :param max_depth: 树最大深度（覆盖构造参数）
        :param min_samples_split: 分裂最小样本数（覆盖构造参数）
        :param min_samples_leaf: 叶子最小样本数（覆盖构造参数）
        :param kwargs: sklearn DecisionTreeClassifier 的其他参数，直接透传给底层分类器。
            优先级最高，会覆盖默认参数和构造参数中的同名值。

        :return: self

        **参考样例**

        >>> # scorecardpipeline 风格
        >>> ext = ManualTreeExtractor(target='target')
        >>> ext.fit(df, features=['age', 'income', 'loan_amount'])
        >>> # sklearn 风格
        >>> ManualTreeExtractor(target='target').fit(X_train, y_train)
        >>> # 使用熵作为分裂准则 + ccp_alpha 后剪枝
        >>> ManualTreeExtractor(target='target').fit(
        ...     df, features=['age', 'income'], criterion='entropy'
        ... )
        """
        self._parallel_execute(
            _tree_metric_dataset_worker,
            [],
            default_backend="threading",
            workload=_mining_workload(None, 0, operation="人工决策树并行配置校验"),
        )
        # 解析双 API：sklearn 风格 (X, y) 或 scorecardpipeline 风格 (df)
        resolved_features = features if features is not None else self.features
        df, self._feature_list = _resolve_fit_data(X, y, resolved_features, self.target)

        # 过滤缺失数据
        self._data = df.loc[df[self.target].notna()].copy()
        self._n_total_samples = len(self._data)
        self._overall_badrate = self._data[self.target].mean()

        # 初始化树结构
        n_classes = int(self._data[self.target].nunique())
        self._tree_info = _TreeInfo(self._feature_list, n_classes)

        # 重置人工修改节点记录
        self.edit_history_ = []
        self._manual_split_nodes = set()

        # 训练 sklearn 决策树（优先级：kwargs > self._sklearn_kwargs > 显式参数 > 默认值）
        tree_params: Dict[str, Any] = {
            "criterion": "gini",
            "splitter": "best",
            "max_depth": max_depth if max_depth is not None else self.max_depth,
            "min_samples_split": (min_samples_split if min_samples_split is not None else self.min_samples_split),
            "min_samples_leaf": (min_samples_leaf if min_samples_leaf is not None else self.min_samples_leaf),
            "random_state": self.random_state,
            "class_weight": None,
            "ccp_alpha": 0.0,
        }
        # 合并 kwargs（构造参数 > 调用参数）
        tree_params = {**tree_params, **self._sklearn_kwargs, **kwargs}
        self._sklearn_clf = DecisionTreeClassifier(**tree_params)
        # 按 sklearn 版本与 missing 自动处理缺失（指定 missing 则等价填充，新版原生支持，
        # 旧版含缺失且未指定 missing 时给出明确提示）
        X = _prepare_training_features(self._data, self._feature_list, self.missing, "ManualTreeExtractor")
        y = self._data[self.target].values
        self._sklearn_clf.fit(X, y)

        # 同步树结构到 _tree_info
        self._sync_from_sklearn()

        self._is_fitted = True
        self._generate_rules()
        return self

    def _sync_from_sklearn(self) -> None:
        """将 sklearn 训练结果同步到内部 _tree_info。"""
        if self._sklearn_clf is None:
            return
        tree = self._sklearn_clf.tree_
        self._tree_info.children_left = list(tree.children_left)
        self._tree_info.children_right = list(tree.children_right)
        self._tree_info.feature = list(tree.feature)
        self._tree_info.threshold = list(tree.threshold)
        self._tree_info.n_node_samples = list(tree.n_node_samples)
        self._tree_info.value = [list(v) for v in tree.value]
        self._tree_info.impurity = list(tree.impurity)
        self._tree_info.missing_go_to_left = list(getattr(tree, "missing_go_to_left", [0] * len(tree.feature)))

    # -------------------------------------------------------------------------
    # 树操作：人工分裂 / 删除节点
    # -------------------------------------------------------------------------

    def manual_split(
        self,
        data: pd.DataFrame,
        feature: Optional[str] = None,
        threshold: Optional[float] = None,
        node: int = 0,
        *,
        missing_left: Optional[bool] = None,
        missing_separate: bool = False,
    ) -> "ManualTreeExtractor":
        """在指定节点人工分裂。

        在 node 位置按 feature 和 threshold 进行分裂。
        仅区分缺失与非缺失时，指定 feature 和 missing_separate=True，省略 threshold。
        其他情况下，若 threshold 为 None，则用决策树自动计算最优分裂点；同时省略 feature 时从全部拟合字段中择优。
        支持链式调用。

        **参数**

        :param data: 用于计算分裂阈值的数据集（需包含分裂特征与目标列）。可直接传入
            原始训练数据，方法会根据 node 的当前路径自动筛选该节点命中的样本

        :type data: pd.DataFrame
        :param feature: 分裂特征名，默认 None 时与阈值一起自动选择
        :type feature: str or None
        :param threshold: 分裂阈值。默认 ``None`` 时自动选点，仅按缺失与非缺失分裂时不使用阈值。
        :type threshold: Optional[float]
        :param node: 分裂的节点 ID，默认 0（根节点）
        :type node: int
        :param missing_left: 手填阈值且未配置 ``missing`` 填充值时，可传 ``True`` 将缺失样本
            分到左侧，传 ``False`` 分到右侧。默认 ``None``，手填阈值时缺失走右侧，
            自动选点时沿用决策树学到的方向。已配置填充值时按填充值与阈值比较。
        :type missing_left: bool or None
        :param missing_separate: 设为 ``True`` 时仅按指定字段是否缺失分裂，左支为非缺失，右支为缺失。
            不传 ``threshold`` 或 ``missing_left``，初始化时保留 ``missing=None``。
            任一有样本的子节点均可按当前节点编号继续手工分裂。默认 ``False``。
        :type missing_separate: bool
        :return: self

        **参考样例**

        >>> # 先按是否缺失分裂根节点，再对非缺失子节点手填阈值
        >>> ext.manual_split(df, feature='age', missing_separate=True)
        >>> ext.manual_split(df, feature='age', threshold=35, node=1)
        >>> # 缺失子节点有样本时，可以按其他字段自动找最优阈值
        >>> ext.manual_split(df, feature='income', threshold=None, node=2)
        >>> # 在根节点重新选择字段和阈值
        >>> ext.manual_split(df, node=0)
        >>> # 链式调用
        >>> ext.manual_split(df, 'f1', 30).manual_split(df, 'f2', 20)
        """
        self._check_fitted()
        if feature is None and threshold is not None:
            raise ValueError("指定分裂阈值时必须同时指定分裂特征")
        if feature is not None and feature not in self._feature_list:
            raise ValueError(f"特征 '{feature}' 不在特征列表中")
        if not isinstance(missing_separate, (bool, np.bool_)):
            raise ValueError("missing_separate 必须是布尔值")
        if missing_separate:
            if feature is None:
                raise ValueError("仅按缺失与非缺失分裂时必须指定分裂特征")
            if threshold is not None or missing_left is not None:
                raise ValueError("仅按缺失与非缺失分裂时不能指定阈值或缺失方向 missing_left")
            if self.missing is not None:
                raise ValueError("仅按缺失与非缺失分裂时不能设置缺失填充值，请使用 missing=None 初始化")
            # 与 sklearn 原生缺失分裂共用树结构和规则，外部接口无需构造特殊阈值。
            threshold = np.inf
        if missing_left is not None:
            if not isinstance(missing_left, (bool, np.bool_)):
                raise ValueError("missing_left 必须是布尔值")
            if threshold is None or self.missing is not None:
                raise ValueError("仅手填阈值且未设置 missing 填充值时可指定 missing_left")

        # manual_split 的调用方可以始终传入原始训练数据；这里先按当前 node 的
        # 路径规则定位该节点样本，再用节点样本寻找阈值和统计左右子节点。
        data_work = self._filter_data_for_node(data, node)
        if data_work.empty:
            raise ValueError(f"节点 {node} 在传入数据中无命中样本，无法进行人工分裂")

        # 未指定阈值时只在该节点的样本上搜索。无合法分裂时不能把 sklearn 的叶节点标记当作切点。
        manual_threshold = threshold is not None
        if not manual_threshold:
            candidates = self._feature_list if feature is None else [feature]
            tmp_params = {
                **self._sklearn_kwargs,
                "max_depth": 1,
                "min_samples_split": self.min_samples_split,
                "min_samples_leaf": self.min_samples_leaf,
                "random_state": self.random_state,
            }
            clf_tmp = DecisionTreeClassifier(**tmp_params)
            X_tmp = _prepare_training_features(data_work, candidates, self.missing, "ManualTreeExtractor")
            y_tmp = data_work[self.target].values
            clf_tmp.fit(X_tmp, y_tmp)
            position = int(clf_tmp.tree_.feature[0])
            if position < 0:
                raise ValueError(f"节点 {node} 没有满足样本约束的可用分裂")
            feature = candidates[position]
            threshold = float(clf_tmp.tree_.threshold[0])
            missing_left = bool(getattr(clf_tmp.tree_, "missing_go_to_left", [0])[0])
            node_values = [list(v) for v in clf_tmp.tree_.value]

        # 统计与规则使用相同的缺失路由，兼容浮点 NaN 和可空列中的 pd.NA。
        if self.missing is not None:
            missing_left = self.missing <= threshold
        values = data_work[feature]
        left_mask = values.notna() if missing_separate else values.le(threshold).where(values.notna(), bool(missing_left))
        parent_total = len(data_work)
        left_n = int(left_mask.sum())
        right_n = parent_total - left_n
        if manual_threshold:
            right_mask = ~left_mask
            parent_good = float((data_work[self.target] == 0).sum())
            parent_bad = float((data_work[self.target] == 1).sum())
            left_good = float(((data_work[self.target] == 0) & left_mask).sum())
            left_bad = float(((data_work[self.target] == 1) & left_mask).sum())
            right_good = float(((data_work[self.target] == 0) & right_mask).sum())
            right_bad = float(((data_work[self.target] == 1) & right_mask).sum())
            node_values = [
                [[parent_good / parent_total, parent_bad / parent_total]],
                [[left_good / left_n if left_n > 0 else 0, left_bad / left_n if left_n > 0 else 0]],
                [[right_good / right_n if right_n > 0 else 0, right_bad / right_n if right_n > 0 else 0]],
            ]

        feat_idx = self._feature_list.index(feature)

        # 新子树结构：[parent, left_leaf, right_leaf]
        children_left_new = [1, -1, -1]
        children_right_new = [2, -1, -1]
        feature_new = [feat_idx, -2, -2]
        threshold_new = np.array([threshold, -2.0, -2.0])
        n_node_samples_new = [len(data_work), left_n, right_n]
        node_impurity_new = [1.0, 1.0, 1.0]
        # 显式阈值默认缺失走右，自动切点沿用学习到的缺失方向。
        missing_go_to_left_new = [int(bool(missing_left)), 0, 0]

        # 新分裂准备好后替换旧子树，一次手工分裂只记一条调整记录。
        self._remove_descendants(node)
        (
            self._tree_info.children_left,
            self._tree_info.children_right,
            self._tree_info.feature,
            self._tree_info.threshold,
            self._tree_info.n_node_samples,
            self._tree_info.value,
            self._tree_info.impurity,
            self._tree_info.missing_go_to_left,
        ) = _add_nodes_to_tree(
            node=node,
            split_list_left=self._tree_info.children_left,
            split_list_right=self._tree_info.children_right,
            feature=self._tree_info.feature,
            threshold=self._tree_info.threshold,
            node_samples=self._tree_info.n_node_samples,
            node_values=self._tree_info.value,
            node_impurity=self._tree_info.impurity,
            split_list_left_new=children_left_new,
            split_list_right_new=children_right_new,
            feature_new=feature_new,
            threshold_new=list(threshold_new),
            node_samples_new=n_node_samples_new,
            node_values_new=node_values,
            node_impurity_new=node_impurity_new,
            missing_go_to_left=self._tree_info.missing_go_to_left,
            missing_go_to_left_new=missing_go_to_left_new,
        )

        # 记录人工修改过的节点（分裂节点 + 它的两个新子节点）
        new_node_ids = _find_subtree_node_ids(self._tree_info, node)
        self._manual_split_nodes.update(new_node_ids)
        self.edit_history_ = list(getattr(self, "edit_history_", [])) + [
            {
                "序号": len(getattr(self, "edit_history_", [])) + 1,
                "操作": "仅按缺失与非缺失分裂" if threshold == np.inf else "人工分裂",
                "节点编号": node,
                "分裂特征": feature,
                "切分点": [] if threshold == np.inf else [float(threshold)],
                "类别分组": [],
            }
        ]

        self._generate_rules()
        return self

    def _filter_data_for_node(self, data: pd.DataFrame, node: int) -> pd.DataFrame:
        """按当前树结构中 node 的路径规则筛选节点样本。

        根节点直接返回原始数据；非根节点使用当前 ``_df_rules`` 中对应节点的
        ``rule_list`` 转成  :class:`Rule`  后预测命中样本。这样 ``manual_split`` 可以
        每次传入原始训练数据，节点样本口径仍与 ``get_rule_table`` / ``report`` 一致。
        """
        if node == 0:
            return data.copy()
        if self._df_rules is None:
            raise ValueError("树规则尚未生成，无法定位节点样本")
        matched = self._df_rules[self._df_rules["node"] == node]
        if matched.empty:
            raise ValueError(f"节点 {node} 不存在，无法进行人工分裂")
        rule = self._format_rule(matched.iloc[0]["rule_list"])
        if rule is None:
            return data.copy()
        mask = rule.predict(data).astype(bool)
        return data.loc[mask].copy()

    def delete_node(self, node: int) -> "ManualTreeExtractor":
        """删除指定节点及其所有子节点，将该节点变为叶子。

        **参数**

        :param node: 待删除的节点 ID
        :type node: int
        :return: self

        **参考样例**

        >>> ext.delete_node(node=3)
        """
        self._check_fitted()
        self._remove_descendants(node)
        self.edit_history_ = list(getattr(self, "edit_history_", [])) + [
            {
                "序号": len(getattr(self, "edit_history_", [])) + 1,
                "操作": "剪枝",
                "节点编号": node,
                "分裂特征": "",
                "切分点": [],
                "类别分组": [],
            }
        ]
        self._generate_rules()
        return self

    def _remove_descendants(self, node: int) -> None:
        """移除旧子树，调整标记；由调用方记录本次用户操作。"""
        removed = set(_find_subtree_node_ids(self._tree_info, node)) - {node}
        adjusted_nodes = {old - sum(removed_node < old for removed_node in removed) for old in self._manual_split_nodes | {node} if old not in removed}

        (
            self._tree_info.children_left,
            self._tree_info.children_right,
            self._tree_info.feature,
            self._tree_info.threshold,
            self._tree_info.n_node_samples,
            self._tree_info.value,
            self._tree_info.impurity,
            self._tree_info.missing_go_to_left,
        ) = _delete_nodes(
            node=node,
            split_list_left=self._tree_info.children_left,
            split_list_right=self._tree_info.children_right,
            feature=self._tree_info.feature,
            threshold=self._tree_info.threshold,
            node_samples=self._tree_info.n_node_samples,
            node_values=self._tree_info.value,
            node_impurity=self._tree_info.impurity,
            missing_go_to_left=self._tree_info.missing_go_to_left,
        )

        self._manual_split_nodes = adjusted_nodes

    # -------------------------------------------------------------------------
    # 规则生成
    # -------------------------------------------------------------------------

    def _generate_rules(self) -> None:
        """从当前树结构生成规则 DataFrame，并用训练数据重算各节点样本统计。"""
        if self._tree_info is None:
            return

        sim = _SimTree(
            children_left=self._tree_info.children_left,
            children_right=self._tree_info.children_right,
            feature=self._tree_info.feature,
            threshold=self._tree_info.threshold,
            n_node_samples=self._tree_info.n_node_samples,
            value=self._tree_info.value,
            impurity=self._tree_info.impurity,
            missing_go_to_left=self._tree_info.missing_go_to_left,
        )
        # sim.tree_ == sim 自身，_rule_generator 内部访问 clf.tree_ → sim
        self._df_rules = _rule_generator(sim, self._feature_list, missing=self.missing)
        # 用训练数据按规则命中重算节点样本统计，确保人工分裂（按节点路径定位样本）后
        # 树节点信息、规则表（rule.report）、可视化三者样本数/好坏样本数完全一致
        self._recompute_node_stats_from_data()

    def _recompute_node_stats_from_data(self) -> None:
        """用训练数据按各节点规则命中重算 n_node_samples / value（好坏样本数）。

        人工分裂会按目标节点路径筛选样本并确定阈值，但节点统计应按全量训练数据沿该路径的
        命中情况计算，从而与  :meth:`get_rule_table` （基于  :meth:`Rule.report` ）及
        决策树可视化保持完全一致。无训练数据（如  :meth:`from_sklearn` ）时跳过。
        """
        if self._data is None or self._tree_info is None or self._df_rules is None:
            return
        y = self._data[self.target]
        n_nodes = len(self._tree_info.feature)
        new_samples = list(self._tree_info.n_node_samples)
        new_values = [list(v) for v in self._tree_info.value]

        def _assign(node: int, n: int, bad: int) -> None:
            if 0 <= node < n_nodes:
                good = n - bad
                new_samples[node] = int(n)
                new_values[node] = [[(good / n) if n else 0.0, (bad / n) if n else 0.0]]

        # 根节点 = 全量训练样本
        total = len(self._data)
        _assign(0, total, int(y.sum()))

        df_samples: Dict[int, int] = {}
        df_values: Dict[int, List[int]] = {}
        for _, row in self._df_rules.iterrows():
            node = int(row["node"])
            rule = self._format_rule(row["rule_list"])
            if rule is None:
                mask = pd.Series(True, index=self._data.index)
            else:
                mask = rule.predict(self._data).astype(bool)
            n = int(mask.sum())
            bad = int(y[mask].sum()) if n else 0
            _assign(node, n, bad)
            df_samples[node] = n
            df_values[node] = [n - bad, bad]

        self._tree_info.n_node_samples = new_samples
        self._tree_info.value = new_values
        self._df_rules["node_samples"] = self._df_rules["node"].map(df_samples).astype(int)
        self._df_rules["node_value"] = self._df_rules["node"].map(df_values)

    _rule_list_to_text = staticmethod(_binary_rule_text)
    _rule_to_expr = staticmethod(_binary_rule_expression)

    def _format_rule(self, rule_list: List) -> Optional[Rule]:
        """将规则列表解析为  :class:`Rule`  对象。

        - ``expr`` ：pandas eval 表达式（用于 predict / report 等规则评估）

        - ``name`` / ``description`` ：可读的中文规则串（用于表格展示）

        根节点对应的空规则返回 None。

        :param rule_list: 规则列表，元素为 ``[特征名, 操作符, 阈值, 是否含缺失]``
            （第 4 个元素标记该条件是否需纳入缺失样本，由决策树缺失值路由方向决定）

        :return: 解析得到的 Rule 对象；空规则返回 None
        """
        if not rule_list:
            return None
        text = self._rule_list_to_text(rule_list)
        expr = self._rule_to_expr(rule_list)
        return Rule(expr=expr, name=text, description=text)

    # -------------------------------------------------------------------------
    # 评估与报告
    # -------------------------------------------------------------------------

    def get_rule_table(
        self,
        datasets: Optional[Union[pd.DataFrame, List[pd.DataFrame], Tuple[pd.DataFrame, ...], Dict[Any, pd.DataFrame]]] = None,
        target: Optional[TargetInput] = None,
        overdue: Optional[Union[str, List[str]]] = None,
        dpds: Optional[Union[int, float, List[Union[int, float]]]] = None,
        del_grey: bool = False,
        leaf_only: bool = False,
        *,
        overdue_operator: str = ">",
        long_format=True,
        amount=None,
        feature_map=None,
        apply_rule_filter=True,
        handle_missing_target="drop",
        **kwargs: Any,
    ) -> Union[pd.DataFrame, List[pd.DataFrame], Dict[Any, pd.DataFrame]]:
        """获取当前树各节点规则在数据集上的效果表。

        从树的每个节点提取规则路径，解析为  :class:`Rule`  对象后调用  :meth:`Rule.report`
        在数据集上计算命中效果，取其中"命中"分箱对应的结果行汇总。这样人工分裂节点与
        自动分裂节点的统计口径完全一致（均基于规则在数据集上的真实命中情况计算，而非
        读取决策树内部存储的节点样本统计），与  :meth:`report`  输出格式保持一致。

        **参数**

        :param apply_rule_filter: 默认 True；按初始化配置在训练集筛选，False 返回完整规则。
        :param amount: 默认 None；金额列名或一维金额数据，传给 report，口径保持一致。
        :param feature_map: 默认 None 沿用构造配置；本次字段含义映射，显式值优先。
        :param long_format: 默认 True 按标签返回长表，False 保留原多标签宽表。
        :param datasets: DataFrame、表格列表/元组或名称到 DataFrame 的字典；默认 None 使用保存的训练数据。
        :type datasets: Optional[Union[pd.DataFrame, List[pd.DataFrame], Tuple[pd.DataFrame, ...], Dict[Any, pd.DataFrame]]]
        :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
            或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
            callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
            None 且未指定逾期模式时沿用拟合时的 ``self.target``。
        :type target: Optional[TargetInput]
        :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
            与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
        :type overdue: Optional[Union[str, List[str]]]
        :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
            必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
        :type dpds: Optional[Union[int, float, List[Union[int, float]]]]
        :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
            逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
            ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
            默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
        :type del_grey: bool
        :param leaf_only: 是否仅返回叶子节点，默认 False
        :type leaf_only: bool
        :param kwargs: 其余传递给  :meth:`Rule.report`  的参数（如 ``amount`` 、 ``margins`` ）
        :return: 规则效果表，列结构与  :meth:`report`  一致（节点编号、是否叶子、
            指标含义、组合策略、是否调整、分箱、样本总数、样本占比、好样本数、
            坏样本数、坏样本率、LIFT值、坏账改善、风险拒绝比等）。其中（参考
            :meth:`Rule.report`  的口径，将命中节点的样本视为"拒绝"客群）：

            - **坏账改善**  = (整体坏账率 - 拒绝后剩余客群坏账率) / 整体坏账率

            - **风险拒绝比**  = 坏账改善 / 样本占比

        **参考样例**

        >>> ext.manual_split(df, feature='age', threshold=35)
        >>> print(ext.get_rule_table())          # 在训练数据上评估
        >>> print(ext.get_rule_table(df_test))   # 在新数据上评估

        :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
            满足比较条件记为坏样本(1)，否则为好样本(0)。
            ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
            ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

        :type overdue_operator: str

        :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
        """
        from ._tree_report import reject_legacy_tree_keywords

        reject_legacy_tree_keywords(kwargs)
        validate_overdue_operator(overdue_operator)
        kwargs["overdue_operator"] = overdue_operator
        self._check_fitted()
        data = datasets if datasets is not None else self._data
        if data is None:
            raise InputValidationError("get_rule_table 需要数据集计算规则效果：请传入 datasets 参数，" "或先通过 fit() 提供训练数据")
        return self.report(
            data,
            target=target,
            overdue=overdue,
            dpds=dpds,
            del_grey=del_grey,
            leaf_only=leaf_only,
            long_format=long_format,
            amount=amount,
            feature_map=feature_map,
            apply_rule_filter=apply_rule_filter,
            **kwargs,
            handle_missing_target=handle_missing_target,
        )

    def plot(
        self,
        backend: str = "matplotlib",
        save: Optional[str] = None,
        title: str = "",
        **kwargs: Any,
    ) -> Any:
        """绘制当前人工决策树结构。

        :param backend: 默认值为 ``'matplotlib'`` 。渲染后端，可选 ``matplotlib`` / ``pyecharts`` / ``graphviz``
        :type backend: str
        :param save: 默认值为 ``None`` 。保存路径（可选）
        :type save: Optional[str]
        :param title: 默认值为 ``''`` 。图表标题
        :type title: str
        :param kwargs: 其余参数透传给  :func:`hscredit.core.viz.plot_tree`
        :return: matplotlib Figure / pyecharts Chart / graphviz Source

        **参考样例**

        >>> ext = ManualTreeExtractor(target='target').fit(df, features=['age', 'income'])
        >>> fig = ext.plot()
        >>> ext.manual_split(df, 'age', 35).plot(save='tree.png')
        """
        self._check_fitted()
        from ...core.viz.tree_plots import plot_tree

        kwargs.setdefault("feature_names", self._feature_list)
        return plot_tree(self, backend=backend, save=save, title=title, **kwargs)

    def display(self) -> "ManualTreeExtractor":
        """在 Jupyter Notebook 中展示决策树图和规则表。

        每次调用都会根据当前树结构重新生成，确保 manual_split / delete_node 后显示最新状态。

        决策树图使用  :func:`hscredit.core.viz.plot_tree_matplotlib` （AntV G6 卡片式风格）
        绘制：卡片节点 + 主题色标题栏 + 节点指标，按坏账率从浅蓝（低风险）到浅红（高风险）
        着色，人工修改节点（manual_split）使用副主题色边框标记。规则表使用
        :func:`style_rule_table`  美化展示。

        **参考样例**

        >>> ext = ManualTreeExtractor(target='target')
        >>> ext.fit(df, features=['age', 'income'])
        >>> ext.display()   # 在 Jupyter 中展示树图和规则表
        >>> ext.manual_split(df, 'income', 5000, node=1).display()
        """
        from IPython.display import display as ipy_display
        import matplotlib.pyplot as plt

        from ...core.viz.tree_plots import plot_tree_matplotlib

        self._check_fitted()

        # 展示失败必须暴露真实异常，并在失败时同样释放 Figure。
        fig = plot_tree_matplotlib(self)
        try:
            ipy_display(fig)
        finally:
            plt.close(fig)

        # 渲染美化后的规则表。
        rule_table = self.get_rule_table()
        if rule_table is not None and len(rule_table) > 0:
            styler = style_rule_table(rule_table, overall_badrate=self._overall_badrate)
            ipy_display(styler)

        return self

    def report(
        self,
        datasets: Optional[Union[pd.DataFrame, List[pd.DataFrame], Tuple[pd.DataFrame, ...], Dict[Any, pd.DataFrame]]] = None,
        target: Optional[TargetInput] = None,
        overdue: Optional[Union[str, List[str]]] = None,
        dpds: Optional[Union[int, float, List[Union[int, float]]]] = None,
        del_grey: bool = False,
        leaf_only: bool = False,
        feature_map: Optional[Dict[str, str]] = None,
        *,
        overdue_operator: str = ">",
        save=None,
        sheet="组合策略汇总",
        amount=None,
        date=None,
        freq="M",
        project_desc=None,
        data_source=None,
        long_format=True,
        methods=("quantile", "uniform", "tree"),
        bin_params=None,
        group=None,
        apply_rule_filter=True,
        handle_missing_target="drop",
        **kwargs,
    ) -> Union[pd.DataFrame, List[pd.DataFrame], Dict[Any, pd.DataFrame]]:
        """在新数据集上评估当前树各节点规则的效果。

        对每个节点（含分裂节点和叶子节点），将其规则路径解析为  :class:`Rule`  对象，
        直接调用  :meth:`Rule.report`  计算统计指标，取其中"命中"分箱对应的结果行汇总，
        得到各节点在新数据上的效果报告。

        **参数**

        :param apply_rule_filter: 默认 True；应用初始化配置的规则筛选，False 返回完整规则。
        :param group: 默认 None；样本分布的分组字段或字段列表，可与 date 同时使用。
        :param methods: 默认等频、等距、决策树三种方法；用于规则特征分箱效果页。
        :param bin_params: 默认 None；复用 feature_binning_summary 的公共或按方法配置参数。
        :param long_format: 默认 True 按标签返回长表，False 保留多标签宽表；同样控制 Excel 展示。
        :param date: 默认 None；日期字段，输出与模型报告同口径的样本时间分布。
        :param freq: 默认 'M'；日期统计频率。
        :param project_desc: 默认 None；项目目标和取样逻辑说明。
        :param data_source: 默认 None；数据来源说明。
        :param save: 默认 None；文件路径或 hscredit ExcelWriter；传入 writer 时仅写入，不保存或关闭。在单页输出基本信息、预测性能、挖掘摘要及各数据集的树图与规则表；传入 amount 时同时输出订单和金额口径。
        :param sheet: 默认“组合策略汇总”；工作表名称或 openpyxl Worksheet，名称最长 24 字符。
        :param amount: 默认 None；金额列名。Excel 报告要求训练数据及各评估数据集均包含该列；
            同时展示订单/金额口径，返回值为金额口径规则表。仅返回规则表时也支持 Rule.report 的一维金额数据。
        :param datasets: 默认 None 使用训练数据； 待评估数据集，支持单个 DataFrame、DataFrame 列表、
            或 ``{名称: DataFrame}`` 字典；返回结果类型与输入保持一致

        :type datasets: pandas.DataFrame or list or tuple or dict or None
        :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
            或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
            callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
            None 且未指定逾期模式时沿用拟合时的 ``self.target``。
        :type target: Optional[TargetInput]
        :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
            与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
        :type overdue: Optional[Union[str, List[str]]]
        :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
            必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
        :type dpds: Optional[Union[int, float, List[Union[int, float]]]]
        :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
            逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
            ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
            默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
        :type del_grey: bool
        :param leaf_only: 是否仅评估叶子节点，默认 False（评估所有节点）
        :type leaf_only: bool
        :param feature_map: 默认值为 ``None`` 。字段名到字段含义的映射，显式传入时覆盖构造参数
        :type feature_map: Optional[Dict[str, str]]
        :param kwargs: 其余传递给  :meth:`Rule.report`  的参数（如 ``amount`` 、 ``margins`` ）
        :return: 各节点效果评估表（DataFrame），结构与输入一致：
            单个 DataFrame 输入返回单个 DataFrame，列表输入返回 DataFrame 列表，
            字典输入返回 ``{名称: DataFrame}`` 字典

        **参考样例**

        >>> result = ext.report(df_test, target='target')
        >>> results = ext.report([df_test1, df_test2], target='target')
        >>> results = ext.report({'测试集1': df_test1, '测试集2': df_test2}, target='target')
        >>> # 多标签（逾期天数）联合分析
        >>> result = ext.report(df_test, overdue=['MOB1'], dpds=[7, 3, 0])

        :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
            满足比较条件记为坏样本(1)，否则为好样本(0)。
            ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
            ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

        :type overdue_operator: str

        :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
        """
        from ._tree_report import reject_legacy_tree_keywords

        reject_legacy_tree_keywords(kwargs)
        kwargs["amount"] = amount
        validate_overdue_operator(overdue_operator)
        kwargs["overdue_operator"] = overdue_operator
        self._check_fitted()
        datasets = self._data if datasets is None else datasets
        if save is not None or isinstance(sheet, Worksheet):
            from ._tree_report import tree_report_excel

            kwargs.pop("overdue_operator", None)
            return tree_report_excel(
                self,
                datasets,
                target=target,
                overdue=overdue,
                dpds=dpds,
                del_grey=del_grey,
                leaf_only=leaf_only,
                feature_map=feature_map,
                overdue_operator=overdue_operator,
                save=save,
                sheet=sheet,
                date=date,
                freq=freq,
                project_desc=project_desc,
                data_source=data_source,
                long_format=long_format,
                methods=methods,
                bin_params=bin_params,
                group=group,
                apply_rule_filter=apply_rule_filter,
                **kwargs,
                handle_missing_target=handle_missing_target,
            )
        if datasets is None:
            raise InputValidationError("report 需要数据集，请传入 datasets 或先 fit 训练数据")

        if isinstance(datasets, dict):
            names = list(datasets)
            data_values = list(datasets.values())
        elif isinstance(datasets, (list, tuple)):
            names = None
            data_values = list(datasets)
        else:
            names = None
            data_values = [datasets]

        resolved_feature_map = resolve_feature_map(self.feature_map, feature_map)
        tasks = [
            (
                self,
                data,
                target if target is not None else (self.target if overdue is None else None),
                overdue,
                dpds,
                del_grey,
                leaf_only,
                resolved_feature_map,
                dict(kwargs),
            )
            for data in data_values
        ]
        results = self._parallel_execute(
            _tree_report_dataset_worker,
            tasks,
            task_labels=names if names is not None else list(range(len(tasks))),
            default_backend="threading",
            has_parallel_children=True,
            workload=_mining_workload(
                max(data_values, key=len, default=None),
                len(tasks),
                operation="人工决策树多数据集报告",
                cost_per_item=16.0,
                has_parallel_children=True,
            ),
        )
        result = dict(zip(names, results)) if isinstance(datasets, dict) else (results if isinstance(datasets, (list, tuple)) else results[0])

        from ._tree_report import format_rule_tables

        from ._rule_filter import filter_rule_tables

        return format_rule_tables(filter_rule_tables(self, result, apply_rule_filter), long_format)

    def _report_one_dataset(
        self,
        data,
        *,
        target,
        overdue,
        dpds,
        del_grey,
        leaf_only,
        feature_map,
        report_kwargs,
        handle_missing_target="drop",
    ):
        """计算单个数据集的节点报告，供模块级 worker 调用。
        :param handle_missing_target: 缺失标签策略：drop 剔除（默认）、positive 归正、negative 归负、raise 报错；与 del_grey 独立。
        """
        return _node_hit_report(
            self._df_rules,
            self._format_rule,
            data,
            target=target,
            overdue=overdue,
            dpds=dpds,
            del_grey=del_grey,
            leaf_only=leaf_only,
            feature_map=feature_map,
            adjusted_nodes=self._manual_split_nodes,
            n_jobs=_effective_nested_n_jobs(self.n_jobs),
            parallel_backend=self.parallel_backend,
            parallel_config=self.parallel_config,
            **report_kwargs,
            handle_missing_target=handle_missing_target,
        )

    def get_rules(self, leaf_only: bool = True) -> List[Rule]:
        """将当前树的叶子节点规则转换为 Rule 对象列表。

        :param leaf_only: 默认 True 仅返回叶节点；False 返回包括根节点的全部路径规则。
        :return: Rule 对象列表

        **参考样例**

        >>> rules = ext.get_rules()
        >>> for r in rules:
        ...     report = r.report(df, target='target')
        """
        self._check_fitted()
        rules: List[Rule] = []
        if 0 not in self._df_rules["node"].values and (not leaf_only or self._df_rules.empty):
            rules.append(Rule("True", name="TreeNode_0", description="全部样本"))
        for _, row in (self._df_rules[self._df_rules["if_leaf"]] if leaf_only else self._df_rules).iterrows():
            rule = self._format_rule(row["rule_list"])
            if rule is None:
                rule = Rule("True", description="全部样本")
            rule.name = f"TreeNode_{int(row['node'])}"
            rules.append(rule)
        return rules

    # -------------------------------------------------------------------------
    # 辅助方法
    # -------------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """检查是否已拟合。"""
        if not self._is_fitted:
            raise RuntimeError("请先调用 fit() 方法训练决策树")

    def __repr__(self) -> str:
        if self._is_fitted:
            n_leaves = int(self._df_rules["if_leaf"].sum()) if self._df_rules is not None else 0
            return f"ManualTreeExtractor(target='{self.target}', " f"features={self._feature_list}, " f"samples={self._n_total_samples}, " f"leaves={n_leaves})"
        return "ManualTreeExtractor(not fitted)"
