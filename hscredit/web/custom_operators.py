"""画布自定义 Python 函数的端口契约、静态检查和任务运行入口。"""

import ast
import json
from dataclasses import dataclass

import pandas as pd

from .flow_operators import Artifact, Rules, Samples


@dataclass(frozen=True)
class Port:
    """登记自定义算子的端口标识、中文名和可接受类型。

    **参数**

    :param key: 已注册的算子、模型或数据集标识。
    :param label: 在节点属性中展示的中文名称。
    :param types: 可连接的数据类型标识。

    **输出结果**

    返回 Port 实例。

    **演示样例**

    .. code-block:: python

        port = Port("frame", "数据表", ("frame",))
    """
    key: str
    label: str
    types: tuple


@dataclass(frozen=True)
class Contract:
    """定义某类自定义函数的入参、返回值、初始函数体及接线说明。

    **参数**

    :param category: 自定义算子所属业务分类。
    :param inputs: 与 run 函数形参对应的有序 Port 元组。
    :param outputs: 有序输出端口定义。
    :param body: 用作初始模板的 Python 函数体。
    :param wiring: 自定义端口的接线说明。

    **输出结果**

    返回 Contract 实例。

    **演示样例**

    .. code-block:: python

        contract = CONTRACTS["custom_feature"]
    """
    category: str
    inputs: tuple
    outputs: tuple
    body: str
    wiring: str

    @property
    def arguments(self):
        # 自定义取数的 frame 自动绑定为任务选中的数据版本。
        """读取当前自定义函数的形参顺序。

        **参数**

        无。

        **输出结果**

        参数名元组；自定义取数隐式接收 frame。

        **演示样例**

        .. code-block:: python

            args = CONTRACTS["custom_split"].arguments
        """
        return ("frame",) if self.category=="数据获取" else tuple(p.key for p in self.inputs)

    @property
    def signature(self):
        """生成与输入端口一致的 run 声明。

        **参数**

        无。

        **输出结果**

        可放入编辑器的函数签名字符串。

        **演示样例**

        .. code-block:: python

            signature = CONTRACTS["custom_split"].signature
        """
        return f"def run({', '.join(self.arguments)}):"

    @property
    def template(self):
        """将初始函数体缩进到约定签名下。

        **参数**

        无。

        **输出结果**

        可编辑的完整 Python 源码。

        **演示样例**

        .. code-block:: python

            code = CONTRACTS["custom_split"].template
        """
        return self.signature + "\n" + "\n".join("    " + line for line in self.body.splitlines()) + "\n"


FRAME = Port("frame", "数据表", ("frame",))
SAMPLES = Port("samples", "训练与评估样本", ("samples", "pipeline"))
ARTIFACT = Port("artifact", "分类模型", ("artifact",))
TRAIN = Port("train", "训练集", ("frame",))
TEST = Port("test", "评估集", ("frame",))


def output(label, kind):
    """创建单一 out 端口的契约。

    **参数**

    :param label: 在节点属性中展示的中文名称。
    :param kind: 自定义算子的契约标识。

    **输出结果**

    仅包含一个 Port 的元组。

    **演示样例**

    .. code-block:: python

        ports = output("数据表", "frame")
    """
    return (Port("out", label, (kind,)),)


def call_flow(call):
    """为自定义模板构造调用内置适配器的函数体。

    **参数**

    :param call: 调用 flow API 的 Python 表达式文本。

    **输出结果**

    可嵌入 run 函数的源代码字符串。

    **演示样例**

    .. code-block:: python

        body = call_flow("mine_rules(samples)")
    """
    return "from hscredit.web import flow_operators as flow\nreturn flow." + call


CONTRACTS = {
    "custom_source": Contract("数据获取", (), output("数据表", "frame"), "return frame.copy()",
                              "当前数据集快照自动传入 frame。将输出接到数据集拆分或特征工程。"),
    "custom_split": Contract("样本划分", (FRAME,), (TRAIN, TEST),
                             'rows = frame.sample(frac=1, random_state=42)\ncut = int(len(rows) * 0.75)\nreturn {"train": rows.iloc[:cut].copy(), "test": rows.iloc[cut:].copy()}',
                             "连接上游数据表，将 train、test 分别接到模型的训练集和评估集端口，另接标签定义。"),
    "custom_feature": Contract("特征工程", (FRAME,), output("衍生数据表", "frame"), "return frame.drop_duplicates().copy()",
                               "可接在数据获取或数据集拆分之后，输出可继续连接字段选择、拆分或筛选。"),
    "custom_merge": Contract("数据合并", (Port("left","左数据表",("frame",)),Port("right","右数据表",("frame",))),
                             output("合并数据表","frame"), 'import pandas as pd\nreturn pd.concat([left, right], ignore_index=True)',
                             "连接左右两张表，字段与左表不同时请声明输出字段。"),
    "custom_tuning": Contract("模型调参", (), output("搜索配置","tuning"),
                              'return {"search_space": {"C": [0.1, 1.0, 10.0]}}',
                              "返回包含搜索空间的配置字典，接到模型的搜索配置端口。"),
    "custom_mining": Contract("数据挖掘", (SAMPLES,), output("候选规则", "rules"), call_flow("mine_rules(samples)"),
                              "接入训练与评估样本，候选规则可接到规则集策略。"),
    "custom_selection": Contract("特征筛选", (SAMPLES,), output("特征流水线", "pipeline"), call_flow("null_filter(samples, threshold=0.95)"),
                                 "接入训练与评估样本或特征流水线，筛选步骤的输出可接到编码器或分类模型。"),
    "custom_encoder": Contract("编码器", (SAMPLES,), output("特征流水线", "pipeline"), call_flow("woe_encode(samples)"),
                               "接入已绑定的样本或分箱流水线，输出可接到分类模型训练。"),
    "custom_binner": Contract("分箱器", (SAMPLES,), output("特征流水线", "pipeline"), call_flow("bin_features(samples, max_bins=5)"),
                              "接入已绑定的样本或筛选流水线，输出可接到 WOE 编码。"),
    "custom_classifier": Contract("分类模型", (SAMPLES,), output("分类模型", "artifact"), call_flow('train_model(samples, model="logistic")'),
                                  "接入训练与评估样本或特征流水线，模型可接概率校准、评分转换或分类评估。"),
    "custom_regressor": Contract("回归模型", (TRAIN, TEST), output("回归模型", "regression_artifact"),
                                 call_flow('train_regression(train, test, model="LinearRegression")'),
                                 "分别连接经过同一回归标签定义的训练与评估分区，自动沿用目标和候选特征。"),
    "custom_calibration": Contract("概率校准", (ARTIFACT, Port("calibration", "独立校准集", ("frame",))), output("校准模型", "artifact"),
                                   call_flow('calibrate_model(artifact, calibration, method="platt")'),
                                   "连接分类模型和独立于训练、评估的数据分区，校准结果可接到评分转换或分类评估。"),
    "custom_score": Contract("评分转换", (ARTIFACT,), output("评分模型", "artifact"), call_flow("score_model(artifact, base_score=600, pdo=20)"),
                             "接入分类或校准模型，评分模型可接到分类与规则评估。"),
    "custom_rules": Contract("规则", (Port("rules", "候选规则", ("rules",)),), output("规则策略", "artifact"),
                             call_flow('combine_rules(rules, logic="or")'), "连接数据挖掘的候选规则，将策略输出接到分类与规则评估。"),
    "custom_report": Contract("分析报告", (Port("artifact", "待评估制品", ("artifact", "regression_artifact")),), output("报告表格", "report"),
                              'samples = artifact.samples\nreturn {"样本概况": [{"训练行数": len(samples.train), "评估行数": len(samples.test)}]}',
                              "接入分类、回归或规则制品。返回 {表名: [行字典, ...]}，平台将表格展示在任务结果并生成 Excel。"),
}


def check_function(kind, code):
    """静态检查 run 函数及其端口签名，运行前不执行代码。

    **参数**

    :param kind: 自定义算子的契约标识。
    :param code: 待静态检查或在任务中运行的 Python 源码。

    **输出结果**

    成功返回 None，语法或签名错误抛出 ValueError。

    **演示样例**

    .. code-block:: python

        check_function("custom_feature", CONTRACTS["custom_feature"].template)
    """
    contract = CONTRACTS[kind]
    try:
        tree = ast.parse(code)
        compile(tree, "<自定义算子>", "exec")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError(f"Python 代码有误（第 {getattr(exc, 'lineno', None) or 1} 行）：{exc}") from exc
    for stmt in tree.body:
        if not isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            raise ValueError("请将执行语句写在 run 函数内部")
    functions = [stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef) and stmt.name == "run"]
    if len(functions) == 1:
        fn = functions[0]
        args = fn.args
        names = tuple(a.arg for a in [*args.args, *args.kwonlyargs])
        if (names == contract.arguments and not args.posonlyargs and not args.vararg and not args.kwarg and
                not args.defaults and not any(args.kw_defaults) and not fn.decorator_list):
            return
    raise ValueError(f"此类算子的入口签名应为 {contract.signature}")


def _matches_type(kind, value):
    """按画布端口契约检查实际 Python 对象。

    **参数**

    :param kind: 自定义算子的契约标识。
    :param value: 需要转换或校验的值。

    **输出结果**

    布尔值，表示对象是否可用于该类型的端口。

    **演示样例**

    .. code-block:: python

        _matches_type("frame", data)
    """
    if kind == "frame":
        return isinstance(value, pd.DataFrame) and value.columns.is_unique and all(isinstance(c, str) for c in value.columns)
    if kind in {"samples", "pipeline"}:
        return isinstance(value, Samples)
    if kind == "rules":
        return isinstance(value, Rules)
    if kind in {"artifact", "regression_artifact"}:
        if not isinstance(value, Artifact) or not isinstance(value.samples, Samples):
            return False
        model = value.model
        probability = callable(getattr(model, "predict_proba", None))
        regression = getattr(model, "objective_", None) == "regression" or getattr(model, "_estimator_type", None) == "regressor"
        if kind == "artifact":
            return probability and not regression
        return callable(getattr(model, "predict", None)) and (regression or not probability)
    if kind == "report":
        return isinstance(value, dict) and bool(value) and all(
            isinstance(k, str) and k.strip() and isinstance(rows, list) and all(isinstance(row, dict) for row in rows)
            for k, rows in value.items())
    if kind == "tuning":
        return isinstance(value,dict)
    return False


def run_operator(kind, code, output_columns=(), **inputs):
    """执行用户在本机任务确认使用的自定义函数并校验输出。

    **参数**

    :param kind: 自定义算子的契约标识。
    :param code: 待静态检查或在任务中运行的 Python 源码。
    :param output_columns: 用户声明的完整输出列名。
    :param inputs: 与自定义函数签名对应的具名上游产物。

    **输出结果**

    单个约定产物，或按端口名称索引的多个产物。

    **演示样例**

    .. code-block:: python

        result = run_operator("custom_feature", code, frame=data)
    """
    check_function(kind, code)
    contract = CONTRACTS[kind]
    if set(inputs) != set(contract.arguments):
        raise ValueError("输入参数应为：" + "、".join(contract.arguments))
    for port in ((FRAME,) if kind=="custom_source" else contract.inputs):
        if not any(_matches_type(t, inputs[port.key]) for t in port.types):
            raise ValueError(f"输入端口 {port.key}（{port.label}）需要 {' 或 '.join(port.types)}")
    namespace = {"__name__": "__hscredit_custom__"}
    exec(compile(code, "<自定义算子>", "exec"), namespace)
    # 每个数据表分支拥有独立输入，避免用户就地加工时改写同源节点。
    arguments = {k: v.copy() if isinstance(v, pd.DataFrame) else v for k, v in inputs.items()}
    result = namespace["run"](**arguments)
    multi = len(contract.outputs) > 1
    if multi and (not isinstance(result, dict) or set(result) != {p.key for p in contract.outputs}):
        raise ValueError("返回字典必须包含约定的输出端口：" + "、".join(p.key for p in contract.outputs))
    for p in contract.outputs:
        value = result[p.key] if multi else result
        if not _matches_type(p.types[0], value):
            raise ValueError(f"输出端口 {p.key}（{p.label}）的返回类型不符合约定：{p.types[0]}")
        if p.types == ("frame",):
            columns = output_columns or list(inputs[contract.arguments[0]].columns)
            if set(columns) != set(value.columns):
                raise ValueError(f"输出端口 {p.key} 的字段发生变化，请在节点中声明实际输出的全部字段")
        if p.types == ("report",):
            try:
                json.dumps(value, allow_nan=False)
            except (ValueError, TypeError) as exc:
                raise ValueError("报告表格需要可保存为 JSON 的值，请将非有限数值和缺失值转换为 None") from exc
    if kind=="custom_tuning":
        from .flow_operators import configure_search
        return configure_search(**result)
    return result


def save_report(tables, directory, name):
    """把自定义报告返回的表格集合写入任务目录。

    **参数**

    :param tables: 任务结果中的命名表格映射。
    :param directory: 当前任务的制品输出目录。
    :param name: 结果名称或稳定的步骤标识。

    **输出结果**

    生成的 Excel 文件路径。

    **演示样例**

    .. code-block:: python

        path = save_report(tables, output, "n6")
    """
    from .job_reports import write_result_workbook
    return write_result_workbook(directory, {"tables": tables}, f"report_{name}.xlsx")
