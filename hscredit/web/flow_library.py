"""本地工作空间的命名流程，支持保存草稿、打开和按版本更新。"""

from typing import Optional

from fastapi import HTTPException, Query
from pydantic import Field

from .flow import DATA_SOURCES, ConfigModel, FlowGraph
from .storage import now, write_json


class SnapshotRef(ConfigModel):
    """保存命名流程引用的数据集版本。

    **参数**

    :param id: 保存或连接时使用的稳定标识。
    :param revision: 要读取的数据集版本号。

    **输出结果**

    返回 SnapshotRef 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        SnapshotRef(id="sample", revision=1)
    """

    id: str = Field(min_length=1)
    revision: int = Field(1, ge=1)


class SaveFlow(ConfigModel):
    """保存一次流程修改以及用于检测并发更新的期望版本。

    **参数**

    :param name: 结果名称或稳定的步骤标识。
    :param expected_revision: 保存前读取到的流程版本，新建时传 0。
    :param graph: 包含节点、端口连线和画布布局的 FlowGraph。
    :param hint: 用于字段提示的数据集快照引用。
    :param legacy_binding: 旧流程运行时绑定的数据集快照。
    :param job_id: 关联的历史任务标识。
    :param script_draft: 用户编辑并随流程保存的 Python 文本。

    **输出结果**

    返回 SaveFlow 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        SaveFlow(name="模型流程", expected_revision=0, graph=graph)
    """

    name: str = Field(min_length=1, max_length=80)
    expected_revision: int = Field(ge=0)
    graph: FlowGraph
    hint: Optional[SnapshotRef] = None
    legacy_binding: Optional[SnapshotRef] = None
    job_id: str = ""
    script_draft: Optional[str] = None


def execution_source(flow):
    """取得保存画布的主数据快照，兼容使用外部数据绑定的旧画布。

    **参数**

    :param flow: 已保存的画布记录，包含图和可选的历史快照引用。

    **输出结果**

    主数据的标识与版本；其余来源按各自节点的版本独立读取。

    **演示样例**

    .. code-block:: python

        primary = execution_source(saved_flow)
    """
    graph = flow["graph"]
    nodes = graph.get("nodes", [])
    if any(node["op"] == "task_result" for node in nodes):
        for node in nodes:
            params = node.get("params", {})
            if params.get("dataset_id"):
                return {"id": params["dataset_id"], "revision": params.get("dataset_revision") or 1}
        return None
    if graph.get("version", 1) == 1 and flow.get("legacy_binding"):
        connected = {edge["target"] for edge in graph.get("edges", [])}
        if any((n["op"] == "custom_source" and not n.get("params", {}).get("dataset_id")) or (n["op"] == "read_source" and n["id"] not in connected) for n in nodes):
            return flow["legacy_binding"]
    for node in nodes:
        params = node.get("params", {})
        if (node["op"] in DATA_SOURCES or node["op"] == "custom_source") and params.get("dataset_id"):
            return {"id": params["dataset_id"], "revision": params.get("revision", 1)}
    return None


def summary(flow):
    """提取命名流程在打开列表中展示的元信息。

    **参数**

    :param flow: 已持久化的命名流程记录。

    **输出结果**

    文件信息、节点数、连线数及保存时关联的任务标识。

    **演示样例**

    .. code-block:: python

        item = summary(saved_flow)
    """
    graph = flow["graph"]
    return {
        **{key: flow[key] for key in ("id", "name", "revision", "updated_at")},
        "created_at": flow.get("created_at"),
        "source": execution_source(flow),
        "node_count": len(graph.get("nodes", [])),
        "edge_count": len(graph.get("edges", [])),
        "group_count": len(graph.get("groups", [])),
        "job_id": flow.get("job_id", ""),
    }


def install_flow_library(app, workspace):
    """注册命名流程列表、读取和版本化保存接口。

    **参数**

    :param app: 注册接口的 FastAPI 应用。
    :param workspace: 工作空间，负责按版本读取快照及定位资源。

    **输出结果**

    None；路由注册在传入的 FastAPI 应用上。

    **演示样例**

    .. code-block:: python

        install_flow_library(app, workspace)
    """

    @app.get("/api/flows")
    def list_flows():
        """按最近更新时间列出工作空间中保存的流程。

        **参数**

        无。

        **输出结果**

        包含标识、名称、版本和时间的摘要列表。

        **演示样例**

        .. code-block:: python

            flows = client.get("/api/flows").json()
        """
        items = sorted(workspace.list("flows"), key=lambda f: f["updated_at"], reverse=True)
        return [summary(f) for f in items]

    @app.get("/api/flows/{identifier}")
    def open_flow(identifier: str):
        """读取已保存流程的完整记录。

        **参数**

        :param identifier: 流程保存标识。

        **输出结果**

        包含画布、字段提示快照及脚本草稿的记录。

        **演示样例**

        .. code-block:: python

            record = client.get(f"/api/flows/{flow_id}").json()
        """
        return workspace.get("flows", identifier)

    @app.delete("/api/flows/{identifier}")
    def delete_flow(identifier: str, expected_revision: int = Query(..., ge=1)):
        """删除列表中指定版本的命名流程。

        **参数**

        :param identifier: 流程的保存标识。
        :param expected_revision: 用户确认删除时看到的版本。

        **输出结果**

        已删除的流程标识。版本变化时返回 HTTP 409。

        **演示样例**

        .. code-block:: python

            response = client.delete(f"/api/flows/{flow_id}", params={"expected_revision": 1})
        """
        with workspace.lock:
            record = workspace.get("flows", identifier)
            if record["revision"] != expected_revision:
                raise HTTPException(409, "画布已更新，请刷新列表后再删除")
            (workspace.path("flows", identifier) / "metadata.json").unlink()
            return {"id": identifier}

    @app.put("/api/flows/{identifier}")
    def save_flow(identifier: str, request: SaveFlow):
        """按期望版本创建或更新流程，在同一把工作空间锁内检查重名。

        **参数**

        :param identifier: 要写入的流程标识。
        :param request: 流程名、图、期望版本及可选草稿。

        **输出结果**

        保存后的流程摘要。重名或并发版本冲突时返回 HTTP 409。

        **演示样例**

        .. code-block:: python

            reply = client.put(f"/api/flows/{flow_id}", json=payload)
        """
        name = request.name.strip()
        if not name:
            raise ValueError("请输入流程名称")
        content = request.dict(exclude={"expected_revision", "graph"})
        content.update(name=name, graph=request.graph.dict(exclude_unset=True))
        with workspace.lock:
            directory = workspace.path("flows", identifier)
            path = directory / "metadata.json"
            previous = workspace.get("flows", identifier) if path.exists() else None
            revision = previous["revision"] if previous else 0
            if previous and "script_draft" not in request.__fields_set__:
                content["script_draft"] = previous.get("script_draft")
            if previous and all(previous.get(k) == v for k, v in content.items()):
                return summary(previous)
            if revision != request.expected_revision:
                raise HTTPException(409, "已保存的流程版本发生变化，请重新打开或另存为新流程")
            if (not previous or previous["name"] != name) and any(f["id"] != identifier and f["name"].casefold() == name.casefold() for f in workspace.list("flows")):
                raise HTTPException(409, "已有同名流程，请更换名称")
            stamp = now()
            record = dict(content, id=identifier, revision=revision + 1, created_at=previous["created_at"] if previous else stamp, updated_at=stamp)
            directory.mkdir(exist_ok=True)
            write_json(path, record)
            return summary(record)

    # 平台助手使用同一套版本校验与写入逻辑，无需绕回 HTTP 或持有访问令牌。
    return save_flow
