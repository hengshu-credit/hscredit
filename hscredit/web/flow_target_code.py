"""静态读取画布 Python 标签字典，并在任务中交给原生标签 API 求值。"""

import ast
from dataclasses import dataclass
from functools import lru_cache
from types import CodeType
from textwrap import dedent

import numpy as np
import pandas as pd

from hscredit.utils.targets import bind_targets


@dataclass(frozen=True)
class TargetProgram:
    """保留编译后的标签程序与静态分析得到的字段依赖。

    **参数**

    :param code: 已编译、尚未求值的 Python 代码对象。
    :param names: 按字典顺序声明的输出标签名。
    :param sources: 从标签程序中静态识别的字段名。
    :param opaque: 是否存在静态分析无法定位的字段访问。

    **输出结果**

    返回 TargetProgram 实例。

    **演示样例**

    .. code-block:: python

        program = parse_target_program('{"坏样本": lambda df: df["逾期"] > 30}')
    """

    code: CodeType
    names: tuple
    sources: tuple
    opaque: bool


def _dependencies(tree, dictionary):
    # 直接索引列可从语法树确定。将整表传入外部方法或动态索引时，由节点声明输入列。
    """从字典语法树识别直接字段引用及动态整表访问。

    **参数**

    :param tree: 已解析的 Python 模块语法树。
    :param dictionary: target 字典对应的 AST 节点。

    **输出结果**

    直接引用字段元组和是否存在不透明依赖的布尔值。

    **演示样例**

    .. code-block:: python

        fields, opaque = _dependencies(tree, dictionary)
    """
    frames = {"df", "data"}
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    helpers = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    fields = []
    opaque = False
    for value in dictionary.values:
        function = helpers.get(value.id) if isinstance(value, ast.Name) else value
        if isinstance(function, (ast.FunctionDef, ast.Lambda)):
            args = [*function.args.posonlyargs, *function.args.args]
            if args:
                frames.add(args[0].arg)
        elif isinstance(value, (ast.Name, ast.Attribute)):
            opaque = True
        elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            # 调用工厂可能返回 callable，其实际读取字段在执行前未知。
            opaque = True
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name) or node.id not in frames or not isinstance(node.ctx, ast.Load):
            continue
        parent = parents.get(node)
        if isinstance(parent, ast.Subscript) and parent.value is node:
            key = parent.slice
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                fields.append(key.value)
                continue
            if isinstance(key, ast.List) and all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in key.elts):
                fields.extend(k.value for k in key.elts)
                continue
        if isinstance(parent, ast.Attribute) and parent.attr in {"loc", "at"}:
            access = parents.get(parent)
            if isinstance(access, ast.Subscript) and isinstance(access.slice, ast.Tuple) and len(access.slice.elts) == 2:
                selector = access.slice.elts[1]
                keys = selector.elts if isinstance(selector, ast.List) else [selector]
                if all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in keys):
                    fields.extend(k.value for k in keys)
                    continue
        if isinstance(parent, ast.Attribute) and not parent.attr.startswith("_") and not hasattr(pd.DataFrame, parent.attr):
            fields.append(parent.attr)
            continue
        opaque = True
    return tuple(dict.fromkeys(fields)), opaque


@lru_cache(maxsize=128)
def parse_target_program(source):
    """静态检查 Python 标签字典并编译，提取名称、字段依赖和顺序。

    **参数**

    :param source: 上游来源或待解析的 Python 源文本。

    **输出结果**

    TargetProgram；不在编译阶段执行用户代码。

    **演示样例**

    .. code-block:: python

        program = parse_target_program('{"坏样本": lambda df: df["MOB6"] > 30}')
    """
    if not isinstance(source, str) or len(source) > 32000:
        raise ValueError("标签代码须为不超过 32000 个字符的 Python 文本")
    try:
        tree = ast.parse(dedent(source).strip(), filename="<标签字典>")
        last = tree.body[-1] if tree.body else None
        if isinstance(last, ast.Assign) and len(last.targets) == 1 and isinstance(last.targets[0], ast.Name) and last.targets[0].id == "target":
            dictionary = last.value
        elif isinstance(last, ast.Expr):
            dictionary = last.value
            tree.body[-1] = ast.copy_location(ast.Assign(targets=[ast.Name(id="target", ctx=ast.Store())], value=dictionary), last)
        else:
            dictionary = None
        # 从函数调用中复制的 target={...}, 可以保留参数末尾的逗号。
        if isinstance(dictionary, ast.Tuple) and len(dictionary.elts) == 1 and isinstance(dictionary.elts[0], ast.Dict):
            dictionary = dictionary.elts[0]
            tree.body[-1].value = dictionary
        if not isinstance(dictionary, ast.Dict) or not dictionary.keys:
            raise ValueError("请填写非空 Python 字典，或以 target = {...} 结束")
        names = []
        for key in dictionary.keys:
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str) or not key.value.strip() or key.value == "分箱详情":
                raise ValueError("请使用非空字符串作为标签名称，“分箱详情”为保留名称")
            if key.value in names:
                raise ValueError("标签名称重复：" + key.value)
            names.append(key.value)
        if any(isinstance(v, ast.Dict) or isinstance(v, ast.Constant) for v in dictionary.values):
            raise ValueError("字典值需要一维 Series、ndarray、list 或接收 DataFrame 的函数")
        sources, opaque = _dependencies(tree, dictionary)
        code = compile(ast.fix_missing_locations(tree), "<标签字典>", "exec")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"标签字典语法错误（第 {getattr(exc,'lineno',None) or 1} 行）：{getattr(exc,'msg',str(exc))}") from exc
    return TargetProgram(code, tuple(names), sources, opaque)


def input_fields(config, columns=None):
    """合并静态依赖与声明的输入范围，确定标签来源。

    **参数**

    :param config: 本次调用的标签、搜索或任务配置。
    :param columns: 输入数据或推导模式中的可用列。

    **输出结果**

    标签计算需要的字段名列表。

    **演示样例**

    .. code-block:: python

        columns = input_fields(config, data.columns)
    """
    program = parse_target_program(config["target_code"])
    declared = config.get("source_fields") or []
    fields = [*(c for c in program.sources if columns is None or c in columns), *declared]
    if program.opaque and not declared and columns is not None:
        fields.extend(columns)
    return list(dict.fromkeys(fields))


def evaluate_target_program(frame, config):
    """在任务中执行标签程序，将实际字典交给原生 bind_targets。

    **参数**

    :param frame: 当前上游输入的数据表。
    :param config: 本次调用的标签、搜索或任务配置。

    **输出结果**

    按标签名称索引的 Series 字典，与输入行对齐。

    **演示样例**

    .. code-block:: python

        values = evaluate_target_program(frame, config)
    """
    program = parse_target_program(config["target_code"])
    # 有显式范围时，预计算的 Series 和 callable 看到同一份输入。标签来源不会漏入候选特征。
    data = frame.loc[:, input_fields(config, frame.columns)] if config.get("source_fields") else frame
    context = data.copy(deep=True)
    namespace = {"__name__": "__hscredit_labels__", "pd": pd, "np": np, "df": context, "data": context}
    try:
        exec(program.code, namespace)
        labeled, bound = bind_targets(data, target=namespace["target"], del_grey=config.get("del_grey", False), handle_missing_target=config.get("handle_missing_target", "drop"))
    except Exception as exc:
        raise ValueError(f"标签字典计算失败：{exc}") from exc
    return bound.y_map(labeled)
