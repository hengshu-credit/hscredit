"""在当前数据快照上发现、组装、校验、保存和运行平台流程画布。"""

import json
import math
import re
from copy import deepcopy
from uuid import uuid4

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from .assistant_flow_policy import validate_canvas
from .assistant_flow_templates import TEMPLATE, build_template, layout
from .flow import DATA_SOURCES, OPERATORS, FlowGraph, plan_graph
from .flow_library import SaveFlow, execution_source, summary

FLOW_SKILL = {
    "name": "hsflow",
    "description": "创建、检查、编辑和执行 HSCredit 流程画布，查询算子、参数和任务结果。",
    "operation": "hscredit_flow_template",
    "guide": (
        "先确认数据版本、标签、正类、特征可用时点和留出方案。复杂分析或需复用时优先做画布。"
        "用 hscredit_flow_catalog 和 hscredit_flow_operator 查实际算子和端口。"
        "向 hscredit_flow_template 传入 kind、target、features，例如 classification。无标签探索用 exploration 并省略 target，图学习用 graph。"
        "模板返回可编辑的 graph，可直接传给 hscredit_flow_validate 和 hscredit_flow_save；"
        "也可传 template 对象配合 changes 批量修改指定节点的参数，例如 "
        '{"template":{"kind":"classification","target":"FPD","features":["评分"]},"changes":{"model":{"params":{"C":0.5}}}}。'
        "任意流程使用 graph.nodes（id、op、params）和 graph.edges（source、target、source_port、target_port）。"
        "已有画布先 list/get，按 flow_id、expected_revision 精确读取。只按用户要求保存或运行。"
        "默认另存为新画布，只有用户明确授权修改原图时才传 replace=true。"
        "校验或保存发现参数、端口错误，按报错重新查具体算子，修正后再试；不擅自更换目标、模型或删除验证集。"
        "运行只用 hscredit_flow_run 和保存回执里的 flow_id、expected_revision=revision，提交后画布版本递增。"
        "用 hscredit_flow_result 查 job_id。未成功时不推测指标。给出用户可打开的画布名、任务编号、制品和下一步。"
    ),
}

_ID = {"type": "string", "pattern": "^[a-f0-9]{32}$", "maxLength": 32}
_REV = {"type": "integer", "minimum": 1}
_PAGE = {"type": "integer", "minimum": 1, "maximum": 100000}
_FLOW = {"flow_id": _ID, "expected_revision": _REV}
_GRAPH = {
    "type": "object",
    "description": "版本 2，nodes 包含 id、op、params；edges 包含 source、target 和可选 source_port、target_port、input_order。坐标可省略，取数节点自动绑定当前快照。",
    "properties": {
        "nodes": {"type": "array", "items": {"type": "object"}, "minItems": 1, "maxItems": 80},
        "edges": {"type": "array", "items": {"type": "object"}, "maxItems": 160},
        "direction": {"type": "string", "enum": ["LR", "TB"]},
        "version": {"type": "integer", "enum": [2]},
        "groups": {"type": "array", "items": {"type": "object"}, "maxItems": 80},
    },
    "required": ["nodes", "edges"],
    "additionalProperties": False,
}
_BUILD = {
    **_FLOW,
    "graph": _GRAPH,
    "template": TEMPLATE,
    "changes": {"type": "object", "additionalProperties": {"type": "object"}, "maxProperties": 80, "description": "按节点 id 局部更新 params，嵌套对象按键合并，数组整体替换。例如 {模型节点id:{params:{C:0.5}}}"},
    "add_nodes": {"type": "array", "items": {"type": "object"}, "maxItems": 80, "description": "追加节点，与 graph.nodes 同格式"},
    "add_edges": {"type": "array", "items": {"type": "object"}, "maxItems": 160, "description": "追加连线，与 graph.edges 同格式"},
    "remove_nodes": {"type": "array", "items": {"type": "string"}, "maxItems": 80, "description": "删除指定节点和关联连线，仅对本次候选图生效"},
    "remove_edges": {"type": "array", "items": {"type": "object"}, "maxItems": 160, "description": "按上下游节点及端口精确移除连线"},
}
_SOURCE = "从 template、graph、已有 flow_id+expected_revision 三选一，可叠加 changes 或增删节点和边。"


def _tool(suffix, description, properties, *required):
    return {"name": "hscredit_flow_" + suffix, "description": description, "inputSchema": {"type": "object", "properties": properties, "additionalProperties": False, "required": list(required)}}


_TOOLS = [
    _tool("template", "生成可编辑模板并实际校验，不保存不执行。表格传 features 和 target，无标签探索可省略 target，图数据仅传 kind=graph 和可选 models。", TEMPLATE["properties"], "kind"),
    _tool("list", "列出当前快照下的命名画布与版本号。", {"query": {"type": "string", "maxLength": 80}, "page": _PAGE}),
    _tool("get", "读取当前快照安全画布的节点与连线。大图按页读取，同一图须核对版本。", {**_FLOW, "page": _PAGE}, "flow_id"),
    _tool("validate", "检查节点参数、上下游端口、字段、模型依赖和执行顺序，不训练。" + _SOURCE, _BUILD),
    _tool("save", "校验并保存可在 Web 编辑的命名画布，不执行。" + _SOURCE + "默认另存。明确授权更新原图才可 replace=true。", {**_BUILD, "name": {"type": "string", "minLength": 1, "maxLength": 80}, "replace": {"type": "boolean", "default": False}}, "name"),
    _tool("run", "用户明确要求执行时，按保存回执的版本重新校验并提交。返回 job_id 和新版本，勿重复提交。", _FLOW, "flow_id", "expected_revision"),
    _tool("result", "读取本快照的流程任务状态、执行节点、汇总指标及制品目录。任务仍在运行时不要反复轮询。", {"job_id": _ID, "page": _PAGE}, "job_id"),
]
_VALIDATORS = {item["name"]: Draft202012Validator(item["inputSchema"]) for item in _TOOLS}


def _merge(current, updates, depth=0):
    if depth > 14:
        raise ValueError("配置嵌套过深")
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(current.get(key), dict):
            _merge(current[key], value, depth + 1)
        else:
            current[key] = value


def _edge_key(edge):
    return edge["source"], edge["target"], edge.get("source_port", "out"), edge.get("target_port", "in")


def _edit(raw, args, metadata):
    nodes, edges = raw["nodes"], raw["edges"]
    removed = set(args.get("remove_nodes", []))
    if not removed <= {n["id"] for n in nodes}:
        raise ValueError("待移除节点不存在，请先核对画布版本")
    for edge in args.get("remove_edges", []):
        matches = [e for e in edges if _edge_key(e) == _edge_key(edge)]
        if len(matches) != 1:
            raise ValueError("请按已有连线的上下游节点及端口精确移除")
        edges.remove(matches[0])
    if removed:
        raw["nodes"] = nodes = [n for n in nodes if n["id"] not in removed]
        raw["edges"] = edges = [e for e in edges if not removed.intersection((e["source"], e["target"]))]
        for group in raw.get("groups", []):
            group["children"] = [key for key in group.get("children", []) if key not in removed]
    nodes.extend(args.get("add_nodes", []))
    edges.extend(args.get("add_edges", []))
    lookup = {n["id"]: n for n in nodes}
    for key, changes in args.get("changes", {}).items():
        if key not in lookup:
            raise ValueError("changes 引用了不存在的节点，请核对节点 id")
        _merge(lookup[key].setdefault("params", {}), changes)
    for node in nodes:
        if node["op"] in DATA_SOURCES:
            params = node.setdefault("params", {})
            params.setdefault("dataset_id", metadata["id"])
            params.setdefault("revision", metadata.get("revision", 1))
    raw.setdefault("version", 2)
    if raw["version"] != 2:
        raise ValueError("助手仅编辑第二版画布，请在流程编辑器中升级旧图")
    if len(nodes) > 80 or len(edges) > 160:
        raise ValueError("画布最多 80 个节点、160 条连线")
    return FlowGraph(**layout(raw))


def _compact(graph):
    raw = graph.dict(exclude_unset=True)
    for node in raw["nodes"]:
        node.pop("x", None)
        node.pop("y", None)
        if node["op"] in DATA_SOURCES:
            node["params"] = {}
        else:
            for field in ("target_code", "metric_code", "hub_package", "hub_class"):
                node.get("params", {}).pop(field, None)
    return raw


def _info(item):
    return {"flow_id": item["id"], "revision": item["revision"], "名称": item["name"], "节点数": item["node_count"], "连线数": item["edge_count"], "job_id": item.get("job_id") or None, "画布入口": "#flow/saved/" + item["id"]}


def _safe_metrics(tables, columns):
    """仅读取报告已计算的数值。预测行、图节点、散点图、客群值和原始日志不交给模型。"""
    names = {
        "样本数",
        "样本总数",
        "有效样本数",
        "坏样本数",
        "坏样本率",
        "KS",
        "AUC",
        "IV",
        "PSI",
        "缺失率",
        "缺失数",
        "MAE",
        "MSE",
        "RMSE",
        "R²",
        "准确率",
        "召回率",
        "精确率",
        "风险拒绝比",
        "命中率",
        "LIFT值",
        "样本占比",
        "验证得分",
        "最佳轮次",
        "训练轮数",
        "实际正类数",
        "正确判正数",
        "正确判负数",
        "节点数",
        "边数",
        "目标数",
        "accuracy",
        "f1",
        "logloss",
        "F1",
        "LogLoss",
        "输入特征数",
        "选中特征数",
        "剔除特征数",
        "保留率",
    }
    partitions = {"训练集", "评估集", "测试集", "验证集", "训练", "验证", "测试", "train", "test", "validation"}
    allowed = {"跨样本评估指标", "回归评估指标", "模型与策略对比", "报告目录", "训练集 / 组合命中", "评估集 / 组合命中", "验证搜索", "模型性能", "图任务整体效果", "预测结果汇总", "字段概况"}
    rows = []
    for title, table in tables.items():
        step, _, label = title.partition(" / ")
        if not re.fullmatch(r"n[0-9]+", step) or label not in allowed and not label.endswith("筛选汇总"):
            continue
        for row in table:
            measure = row.get("统计项")
            if measure is not None and measure not in names:
                continue
            keys = partitions if measure else names
            values = {key: val for key, val in row.items() if key in keys and type(val) in (int, float) and math.isfinite(val)}
            if values:
                row_info = {"步骤": step, "类型": label}
                if measure:
                    row_info["统计项"] = measure
                for key in ("分区", "数据集"):
                    if row.get(key) in partitions:
                        row_info[key] = row[key]
                if label == "字段概况" and row.get("特征名") in columns:
                    row_info["特征名"] = row["特征名"][:128]
                if label.endswith("组合命中") and row.get("分箱") in {"命中", "未命中", "合计"}:
                    row_info["分箱"] = row["分箱"]
                rows.append({**row_info, **values})
    return rows


class AssistantFlows:
    """让 AI 使用与平台相同的流程规划器、命名画布存储和任务队列。"""

    def __init__(self, workspace, dataset_id, revision, save, run):
        self.workspace = workspace
        self.dataset_id = dataset_id
        self.revision = revision
        self.save = save
        self.run = run

    @staticmethod
    def definitions():
        return deepcopy(_TOOLS)

    def _saved(self, identifier, expected, metadata):
        try:
            item = self.workspace.get("flows", identifier)
        except FileNotFoundError:
            raise ValueError("当前数据版本下未找到画布") from None
        if execution_source(item) != {"id": self.dataset_id, "revision": self.revision}:
            raise ValueError("当前数据版本下未找到画布")
        if expected is not None and item["revision"] != expected:
            raise ValueError("画布版本已变化，请重新读取后再修改或执行")
        validate_canvas(FlowGraph(**item["graph"]), metadata)
        return item

    def _plan(self, graph, metadata):
        validate_canvas(graph, metadata)
        origins = {}
        steps = plan_graph(graph, {column["name"] for column in metadata.get("columns", [])}, (self.dataset_id, self.revision), self.workspace, origins=origins)
        return [{"步骤": step, "节点": origins.get(n.id, (n.id,))[0], "算子": n.op} for n, _, _, step in steps]

    def _result(self, identifier, metadata, page):
        try:
            item = self.workspace.get("jobs", identifier)
        except FileNotFoundError:
            raise ValueError("未找到当前快照的流程任务") from None
        if item["kind"] != "flow" or (item.get("dataset_id"), item.get("dataset_revision")) != (self.dataset_id, self.revision):
            raise ValueError("未找到当前快照的流程任务")
        graph = FlowGraph(**item["config"]["flow_graph"])
        validate_canvas(graph, metadata)
        progress = item.get("flow_execution", {})
        result = {"job_id": identifier, "状态": item["status"], "进度": item.get("progress", 0), "当前节点": progress.get("current"), "完成节点": progress.get("completed", [])[:80], "任务入口": "#flow/report/" + identifier}
        if item["status"] != "成功":
            return result
        files = [f for f in item.get("artifacts", []) if re.fullmatch(r"[\w-]{1,128}\.(?:xlsx|joblib|json|pkl|csv|py|html|parquet)", f)]
        result.update({"制品数": len(files), "制品": files[(page - 1) * 30 : page * 30]})
        path = self.workspace.path("jobs", identifier) / "result.json"
        if path.is_file() and path.stat().st_size <= 16 * 1024**2:
            data = json.loads(path.read_text(encoding="utf-8"))
            metrics = _safe_metrics(data.get("tables", {}), {column["name"] for column in metadata.get("columns", [])})
            result.update({"汇总行数": len(metrics), "汇总指标": metrics[(page - 1) * 30 : page * 30]})
            outputs = data.get("node_outputs", {})
            ops = {n.id: n.op for n in graph.nodes}
            # 一次拆分会登记多个分区端口，同一执行步骤只向助手报告一次。
            result["产出节点"] = [{"节点": key, "算子": ops.get(key), "步骤": step} for key, value in outputs.items() for step in dict.fromkeys(port["step"] for port in value.get("ports", {}).values())][:80]
        else:
            result["结果提示"] = "结果文件缺失或超过 16 MiB，请在画布报告中查看完整结果。"
        return result

    def call(self, name, arguments):
        validator = _VALIDATORS.get(name)
        if validator is None or not validator.is_valid(arguments):
            raise ValueError("画布工具参数不符合要求，请核对字段名、版本及必填项")
        args = deepcopy(arguments)
        metadata = self.workspace.dataset_version(self.dataset_id, self.revision, include_examples=False)
        page = int(args.get("page", 1))
        action = name[len("hscredit_flow_") :]
        if action == "list":
            source = {"id": self.dataset_id, "revision": self.revision}
            query = args.get("query", "").casefold()
            items = [_info(summary(row)) for row in self.workspace.list("flows") if execution_source(row) == source and query in row["name"].casefold()]
            return {"画布数": len(items), "页码": page, "画布": items[(page - 1) * 20 : page * 20]}
        if action == "result":
            return self._result(args["job_id"], metadata, page)
        expected = args.get("expected_revision")
        existing = self._saved(args["flow_id"], expected, metadata) if "flow_id" in args else None
        if action == "get":
            raw = _compact(FlowGraph(**existing["graph"]))
            entries = [("nodes", n) for n in raw["nodes"]] + [("edges", e) for e in raw["edges"]] + [("groups", g) for g in raw.get("groups", [])]
            pages = [{"nodes": [], "edges": [], "groups": []}]
            length = 0
            for key, entry in entries:
                size = len(json.dumps(entry, ensure_ascii=False))
                if size > 15000:
                    entry = {"id": entry.get("id"), "op": entry.get("op"), "说明": "单节点配置过长，请用 changes 局部修改"}
                    size = 128
                if length + size > 15000:
                    pages.append({"nodes": [], "edges": [], "groups": []})
                    length = 0
                pages[-1][key].append(entry)
                length += size
            if page > len(pages):
                raise ValueError("画布页码超出范围")
            return {**_info(summary(existing)), "页码": page, "总页数": len(pages), "graph": {"version": raw.get("version", 1), "direction": raw.get("direction", "LR"), **pages[page - 1]}}
        if action == "run":
            self._plan(FlowGraph(**existing["graph"]), metadata)
            submitted = self.run(existing["id"], expected)
            return {**_info(submitted["flow"]), "job_id": submitted["job"]["id"], "状态": submitted["job"]["status"]}
        if action == "template":
            args = {"template": args}
        if sum(k in args for k in ("graph", "template", "flow_id")) != 1 or ("flow_id" in args) != ("expected_revision" in args):
            raise ValueError("请选择 graph、template 或 flow_id 与 expected_revision 之一")
        if args.get("replace") and not existing:
            raise ValueError("覆盖原画布必须指定 flow_id 及 expected_revision")
        raw = deepcopy(existing["graph"]) if existing else args.get("graph")
        if raw is None:
            raw = build_template(args["template"], metadata)
        try:
            graph = _edit(raw, args, metadata)
        except (KeyError, TypeError, AttributeError, ValidationError) as exc:
            raise ValueError("请核对每个节点的 id、op、params 以及连线的 source、target 和端口") from exc
        order = self._plan(graph, metadata)
        if action == "save":
            replace = args.get("replace", False)
            if replace and existing.get("script_draft"):
                raise ValueError("画布含手工脚本草稿，请另存新画布以保留草稿")
            identifier = existing["id"] if replace else uuid4().hex
            request = SaveFlow(name=args["name"], expected_revision=expected if replace else 0, graph=graph, hint={"id": self.dataset_id, "revision": self.revision})
            return {**_info(self.save(identifier, request)), "操作": "更新" if replace else "新建"}
        result = {"校验": "通过", "数据版本": self.revision, "节点数": len(graph.nodes), "连线数": len(graph.edges), "执行顺序": order}
        if action == "template":
            result["graph"] = _compact(graph)
        return result
