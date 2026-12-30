"""按平台可见范围检索数据和任务，只发布摘要与固定版本的临时引用。"""

from copy import deepcopy

from jsonschema import Draft202012Validator

from .assistant_tools import JOB_NAMES, _STATUS, _tool, brief_job, job_visible

_PAGE = {
    "page": {"type": "integer", "minimum": 1, "maximum": 100000, "default": 1},
    "page_size": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
}
_TOOLS = [
    _tool(
        "hscredit_datasets",
        "直接查询平台实际有哪些数据集、版本、行列数。无需手动引用，空参数列出第一页。可按名称片段搜索，指定 revision 时须唯一匹配。工作台返回的 reference 可在本轮继续分析或配置任务。",
        {
            "query": {"type": "string", "maxLength": 150},
            "kind": {"type": "string", "enum": ["table", "graph"]},
            "revision": {"type": "integer", "minimum": 1, "maximum": 1000000},
            **_PAGE,
        },
    ),
    _tool(
        "hscredit_recent_jobs",
        "直接查平台最近任务、进度或按 job_id 定位原数据版本。工作台对可回查的任务返回 reference，配合 job_id 调用 hscredit_job 或 hscredit_flow_result。其余任务仅查状态。",
        {
            "job_id": {"type": "string", "pattern": "^[a-f0-9]{32}$", "maxLength": 32},
            "status": {"type": "string", "enum": _STATUS},
            "kind": {"type": "string", "enum": list(JOB_NAMES)},
            **_PAGE,
        },
    ),
]
_VALIDATORS = {tool["name"]: Draft202012Validator(tool["inputSchema"]) for tool in _TOOLS}


def _page(rows, args, key, describe):
    page, size = int(args.get("page", 1)), int(args.get("page_size", 10))
    start = (page - 1) * size
    return {"匹配数": len(rows), "页码": page, "还有更多": start + size < len(rows), key: [describe(row) for row in rows[start : start + size]]}


class AssistantCatalog:
    """未绑定快照的会话可查目录，只有工作台签发本轮可用的引用。

    **参数**

    :param workspace: 当前平台工作区。
    :param issue: 可选的快照引用签发函数。

    **属性**

    :ivar workspace: 当前平台工作区。

    **参考样例**

    >>> AssistantCatalog(workspace).call("hscredit_datasets", {})  # doctest: +SKIP
    """

    def __init__(self, workspace, issue=None):
        self.workspace = workspace
        self.issue = issue

    @staticmethod
    def definitions():
        return deepcopy(_TOOLS)

    def call(self, name, arguments):
        validator = _VALIDATORS.get(name)
        if validator is None or not validator.is_valid(arguments):
            raise ValueError("请核对目录查询条件、任务编号和页码")
        if name == "hscredit_datasets":
            return self._datasets(arguments)
        return self._jobs(arguments)

    def _datasets(self, args):
        query = args.get("query", "").casefold().strip()
        rows = []
        # 不走会初始化旧划分方案的写路径，也不为索引子集还原样例值。
        for meta in self.workspace.list("datasets", include_examples=False):
            if args.get("kind") and args["kind"] != meta.get("kind", "table"):
                continue
            if query in meta["name"].casefold():
                rows.append(meta)
        if "revision" in args:
            exact = [row for row in rows if row["name"].casefold() == query]
            if exact:
                rows = exact
            if len(rows) != 1:
                raise ValueError("请先按名称查到唯一数据集，再指定历史版本")
            rows = [self.workspace.dataset_version(rows[0]["id"], int(args["revision"]), include_examples=False)]
        return _page(rows, args, "数据集", self.dataset_summary)

    def dataset_summary(self, meta):
        """目录查询和工作簿共用公开字段，只有会话查询才签发引用。"""
        graph = meta.get("kind") == "graph"
        result = {
            "名称": meta["name"][:150],
            "类型": "图" if graph else "表格",
            "数据版本": meta.get("revision", 1),
            "样本数": meta["rows"],
        }
        if meta.get("splitting"):
            result["所属数据"] = self.workspace.subsets.display_path(meta)[:300]
        if graph:
            info = meta["graph"]
            result.update({"图类型": info["graph_type"], "任务": info["task"], "节点数": info["nodes"]})
        else:
            result["字段数"] = len(meta["columns"])
        if self.issue:
            result["reference"] = self.issue(meta)
        return result

    def _jobs(self, args):
        if "job_id" in args:
            try:
                jobs = [self.workspace.get("jobs", args["job_id"])]
            except FileNotFoundError:
                jobs = []
        else:
            jobs = self.workspace.list("jobs")
        rows = []
        for job in jobs:
            if any(key in args and job.get(key) != args[key] for key in ("kind", "status")):
                continue
            if job.get("kind") in JOB_NAMES:
                rows.append(job)
        return _page(rows, args, "任务", self._job)

    def _job(self, job):
        result = brief_job(job)
        revision = job.get("dataset_revision")
        if not job.get("dataset_id") or not revision:
            return result
        result["数据版本"] = revision
        if job["kind"] != "flow" and not job_visible(job, job["dataset_id"], revision):
            result["查询范围"] = "仅任务状态"
            return result
        try:
            meta = self.workspace.dataset_version(job["dataset_id"], revision, include_examples=False)
        except (FileNotFoundError, ValueError):
            result["提示"] = "原数据版本不可用"
        else:
            result["数据集"] = meta["name"][:150]
            if job["kind"] == "flow":
                from .assistant_flow import FlowGraph, validate_canvas

                try:
                    validate_canvas(FlowGraph(**job["config"]["flow_graph"]), meta)
                except (KeyError, TypeError, ValueError):
                    result["查询范围"] = "仅任务状态"
                    return result
            if self.issue:
                result["reference"] = self.issue(meta)
        return result
