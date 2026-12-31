"""按需读取任务的运行画布，复用任务结果与命名画布的版本管理。"""

import json
from uuid import uuid4

from pydantic import Field, ValidationError

from .flow import ConfigModel, FlowGraph
from .flow_library import SaveFlow
from .task_flow import GRAPH_FILE, build_task_graph, edited_configuration
from .task_outputs import load_node_outputs


class CopyCanvas(ConfigModel):
    name: str = Field(min_length=1, max_length=80)


class TaskPreview(ConfigModel):
    flow_graph: FlowGraph


def task_request(graph):
    """与页面任务共用请求模型，拒绝未知配置或非法取值。"""
    from .server import JobRequest

    params = edited_configuration(graph)
    try:
        return JobRequest(**params)
    except ValidationError as exc:
        fields = "、".join(".".join(map(str, item["loc"])) for item in exc.errors())
        raise ValueError(f"请检查任务参数的格式和范围：{fields}") from exc


def job_graph(directory, metadata):
    """历史任务缺少运行图时仅用保存的配置重建，不读当前数据，不执行，也不回写。"""
    config = metadata.get("config") or {}
    if metadata["kind"] == "flow":
        graph = config.get("flow_graph")
        if not graph:
            raise ValueError("该历史任务没有保存流程画布")
        return graph, False
    try:
        return json.loads((directory / GRAPH_FILE).read_bytes()), False
    except FileNotFoundError:
        from .server import JobRequest

        if not config:
            raise FileNotFoundError("该历史任务未保存画布和任务配置")
        params = {**config, "kind": metadata["kind"]}
        for key in ("dataset_id", "dataset_revision"):
            if metadata.get(key) is not None:
                params[key] = metadata[key]
        if params.get("overdue") and params.get("dpds"):
            for key in ("tag", "operator", "dpd"):
                params.pop(key, None)
        try:
            request = JobRequest(**params)
        except ValidationError as exc:
            raise ValueError("该历史任务的配置不完整，无法还原画布") from exc
        return build_task_graph(request.dict()).dict(), True


def canvas_results(directory, metadata, read_result, graph=None, *, table=None):
    """正式报告只在任务成功后读取，未完成任务仅提供已记录的中间结果。"""
    path = directory / "result.json"
    published = metadata["status"] == "成功" and path.is_file()
    if metadata["kind"] == "flow":
        result = read_result(path) if published else {}
        return result.get("node_outputs", {}), result.get("tables", {})
    if graph is None:
        graph, _ = job_graph(directory, metadata)
    return load_node_outputs(directory, graph, metadata, read_result=read_result if published else None, table=table)


def install_job_canvas(app, workspace, save_flow, prepare_submission, read_result):
    @app.get("/api/jobs/{identifier}/canvas")
    def view_canvas(identifier: str):
        metadata = workspace.get("jobs", identifier)
        directory = workspace.path("jobs", identifier)
        graph, reconstructed = job_graph(directory, metadata)
        outputs, _ = canvas_results(directory, metadata, read_result, graph)
        # 任务列表不携带画布和预览，表格按当前节点分页读取。
        job = {**metadata, "result": {"node_outputs": outputs}}
        return {"graph": graph, "job": job, "reconstructed": reconstructed}

    @app.post("/api/jobs/{identifier}/save-flow", status_code=201)
    def copy_canvas(identifier: str, request: CopyCanvas):
        metadata = workspace.get("jobs", identifier)
        graph, _ = job_graph(workspace.path("jobs", identifier), metadata)
        config = metadata.get("config", {})
        binding = {"id": metadata.get("dataset_id") or config.get("dataset_id"), "revision": metadata.get("dataset_revision") or config.get("dataset_revision") or 1}
        legacy = binding if metadata["kind"] == "flow" and graph.get("version", 1) == 1 else None
        payload = SaveFlow(name=request.name, expected_revision=0, graph=graph, hint=binding, legacy_binding=legacy, job_id=identifier)
        return save_flow(uuid4().hex, payload)

    @app.post("/api/flow/task-preview")
    def preview_task(request: TaskPreview):
        graph = request.flow_graph
        try:
            job = task_request(graph)
            metadata = prepare_submission(job, [(job.dataset_id, job.dataset_revision)], False)[0]
            preview = build_task_graph(metadata["config"], graph)
            return {"graph": preview, "dataset_id": metadata["dataset_id"], "dataset_revision": metadata["dataset_revision"], "error": None}
        except (ValueError, FileNotFoundError) as exc:
            return {"graph": graph, "dataset_id": None, "dataset_revision": None, "error": str(exc)}
