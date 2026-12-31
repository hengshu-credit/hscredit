"""数据集级目标定义。与样本版本、划分索引和已提交任务分开保存。"""

import json
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .processing import DatasetConflict
from .storage import write_json
from .subsets import output_slots
from .targets import LabelField, TargetOptions, label_map, source_columns, validate_columns


class DatasetTarget(TargetOptions):
    """可在不同子集上重算的字段定义，不接受绑定原始行号的标签向量。"""

    targets: List[str] = Field(default_factory=list, max_items=11)
    positive_labels: Dict[str, Any] = Field(default_factory=dict)
    target: Optional[Dict[str, LabelField]] = None
    primary_index: int = Field(0, ge=0)

    class Config:
        extra = "forbid"


class TargetUpdate(BaseModel):
    expected_revision: int = Field(ge=1)
    expected_target_revision: int = Field(ge=0)
    definition: Optional[DatasetTarget] = Field(...)
    apply_to_children: bool = False

    class Config:
        extra = "forbid"


def _parents(rows):
    """还原数据资产中的实际分组层级。组合划分的所有索引在磁盘上共用同一来源。"""
    groups = {(row["splitting"]["plan_id"], tuple(row["group_path"])): row["id"] for row in rows if "group_path" in row}
    parents, plans = {}, {}
    for row in rows:
        parent = row.get("parent_id")
        info = row.get("splitting") or {}
        plan = info.get("plan_id")
        config = info.get("config") or {}
        if plan and config.get("tree"):
            path = row.get("group_path")
            if path is None:
                if plan not in plans:
                    plans[plan] = output_slots(config)
                slot = plans[plan].get(info.get("output_name", row["name"]), ())
                path = ["otherwise" if kind == "else" else i for kind, i in slot]
            parent = groups.get((plan, tuple(path[:-1])), parent)
        parents[row["id"]] = parent
    return parents


def _lineage(parents, key):
    chain = []
    while key in parents:
        if key in chain:
            raise ValueError("数据集划分层级存在循环")
        chain.append(key)
        key = parents[key]
    return chain


def _file(workspace, root):
    return workspace.path("datasets", root) / "target-definitions.json"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"revision": 0, "definitions": {}}


def with_dataset_targets(workspace, rows):
    """从当前数据集向上寻找最近的独立定义，后建的子集无需复制父级配置。"""
    parents = _parents(rows)
    families = {}
    for row in rows:
        if row.get("kind") == "graph":
            continue
        chain = _lineage(parents, row["id"])
        root = chain[-1]
        if root not in families:
            families[root] = _read(_file(workspace, root))
        state = families[root]
        row["target_revision"] = state["revision"]
        row["target_parent_id"] = parents[row["id"]]
        for key in chain:
            if key in state["definitions"]:
                row["target_source_id"] = key
                row["target_definition"] = state["definitions"][key]
                break
    return rows


def dataset_detail(workspace, identifier, revision, *, include_examples=True):
    """当前版本的详情和资产列表共用定义，历史快照不追加今天的默认值。"""
    with workspace.lock:
        metadata = workspace.dataset_version(identifier, revision, include_examples=include_examples)
        root = metadata.get("root_id") or (metadata.get("splitting") or {}).get("source_dataset_id") or identifier
        if not _file(workspace, root).exists():
            return metadata
        if root == identifier:
            if revision and workspace.dataset_version(identifier, include_examples=False).get("revision", 1) != revision:
                return metadata
            return with_dataset_targets(workspace, [metadata])[0]
        family = [row for row in workspace.list("datasets", include_examples=False) if row.get("root_id", row["id"]) == root or row.get("parent_id") == root]
        for row in with_dataset_targets(workspace, family):
            if row["id"] == identifier and row.get("revision", 1) == metadata.get("revision", 1):
                metadata.update({key: value for key, value in row.items() if key.startswith("target_")})
                break
        return metadata


def _validated_definition(workspace, metadata, definition):
    if definition is None:
        return None
    options = definition.dict(exclude_none=True, exclude={"tag", "operator", "dpd"})
    if definition.label_mode == "overdue" and (definition.targets or definition.positive_labels):
        raise ValueError("现有标签与逾期口径只能选择一种")
    if definition.label_mode == "target" and (definition.overdue or definition.dpds):
        raise ValueError("现有标签与逾期口径只能选择一种")
    for field in definition.targets:
        options["positive_labels"].setdefault(field, 1)
    config = dict(options, kind="explore")
    fields = source_columns(config)
    validate_columns({col["name"] for col in metadata["columns"]}, fields)
    frame = workspace.read_snapshot_columns(metadata, fields)
    labels = label_map(frame, config, evaluation=True)
    if definition.primary_index >= len(labels):
        raise ValueError("主标签不在已配置的标签中")
    return options


def save_dataset_target(workspace, identifier, request):
    """一次原子写入当前定义与后代继承关系，避免并发保存覆盖其他节点的修改。"""
    metadata = workspace.dataset_version(identifier, include_examples=False)
    if metadata.get("kind") == "graph":
        raise ValueError("图数据集不支持表格目标变量")
    if metadata.get("revision", 1) != request.expected_revision:
        raise DatasetConflict("数据集已更新，请刷新后重新配置目标变量")
    definition = _validated_definition(workspace, metadata, request.definition)
    with workspace.lock:
        rows = workspace.list("datasets", include_examples=False)
        current = next((row for row in rows if row["id"] == identifier), None)
        if current is None or current.get("revision", 1) != request.expected_revision:
            raise DatasetConflict("数据集已更新，请刷新后重新配置目标变量")
        parents = _parents(rows)
        root = _lineage(parents, identifier)[-1]
        path = _file(workspace, root)
        state = _read(path)
        if state["revision"] != request.expected_target_revision:
            raise DatasetConflict("本组数据集的目标定义已更新，请刷新后重新配置")
        definitions = state["definitions"]
        if definition is None:
            definitions.pop(identifier, None)
        else:
            definitions[identifier] = definition
        if request.apply_to_children:
            for child in list(definitions):
                if identifier in _lineage(parents, child)[1:]:
                    del definitions[child]
        state["revision"] += 1
        write_json(path, state)
        return {"target_revision": state["revision"]}
