"""本地数据集和任务清单的持久化，所有文件使用内部标识定位。"""

import json
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from tempfile import SpooledTemporaryFile
from uuid import uuid4

import pandas as pd

from .cache import ReadCache

# 合并操作限制结果行数，本机 Python 加工另外限制输出宽度。
MAX_DATASET_ROWS = 2_000_000
MAX_DATASET_COLUMNS = 2000


def upload_stream(upload):
    """直接复用上传流。Python 3.9/3.10 的缓冲文件缺少 Excel 读取器需要的 seekable 方法。"""
    stream = upload.file
    if isinstance(stream, SpooledTemporaryFile) and not hasattr(stream, "seekable"):
        return stream._file
    return stream


def now():
    return datetime.now(timezone.utc).isoformat()


def records(frame):
    """将表格转换为标准 JSON，统一处理缺失值、时间与无穷大。"""
    result = json.loads(frame.to_json(orient="records", date_format="iso", force_ascii=False))
    # 浏览器数值不能精确表达超出 53 位的客户/订单编号，仅在展示层转字符串。
    for row in result:
        for key, value in row.items():
            if isinstance(value, int) and abs(value) > 2**53 - 1:
                row[key] = str(value)
    return result


def write_json(path, value, *, compact=False):
    temporary = path.with_suffix(".tmp")
    try:
        layout = {"separators": (",", ":")} if compact else {"indent": 2}
        temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, **layout), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def column_kind(col, series):
    numeric = pd.api.types.is_numeric_dtype(series)
    dates = pd.api.types.is_datetime64_any_dtype(series)
    if not numeric and not dates and re.search(r"date|time|日期|时间", col, re.I):
        sample = series.dropna().head(100)
        dates = bool(len(sample) and pd.to_datetime(sample, errors="coerce").notna().mean() > 0.9)
    return "date" if dates else "numeric" if numeric else "category"


def dataset_columns(frame, *, index_examples=False):
    """统计字段类型、缺失数和示例值，供快照与流程端口共用。"""
    columns = []
    for col in frame:
        series = frame[col]
        examples = series.drop_duplicates().head(50)
        sample = {"example_indices": examples.index.tolist()} if index_examples else {"values": records(examples.to_frame("value"))}
        columns.append({"name": col, "dtype": str(series.dtype), "kind": column_kind(col, series), "missing": int(series.isna().sum()), "unique": int(series.nunique()), **sample})
    return columns


class Workspace:
    """保存本地工作台的数据和任务。

    **参数**

    :param root: 数据目录，默认 ~/.hscredit/platform。

    **属性**

    :ivar root: 解析后的数据目录。

    **参考样例**

    >>> workspace = Workspace('/tmp/hscredit-platform')  # doctest: +SKIP
    """

    def __init__(self, root=None):
        self.root = Path(root or Path.home() / ".hscredit" / "platform").expanduser().resolve()
        for name in ("datasets", "jobs", "services", "flows"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.service_lock = threading.RLock()
        self.service_epoch = 0
        self.job_index = None
        self.preview_schemas = ReadCache(64, 8 * 1024**2)
        self.preview_pages = ReadCache(128, 32 * 1024**2)
        self.preview_matches = ReadCache(32, 32 * 1024**2)
        from .subsets import SubsetStore

        self.subsets = SubsetStore(self)

    def path(self, kind, identifier):
        if kind not in {"datasets", "jobs", "services", "flows"} or not re.fullmatch(r"[0-9a-f]{32}", identifier):
            raise ValueError("资源标识不合法")
        return self.root / kind / identifier

    def list(self, kind, *, include_examples=True):
        with self.lock:
            items = [json.loads(p.read_text(encoding="utf-8")) for p in (self.root / kind).glob("*/metadata.json")]
            if kind == "datasets":
                items = self.subsets.visible(items, self.subsets.load(), include_examples=include_examples)
            return sorted(items, key=lambda x: x["created_at"], reverse=True)

    def get(self, kind, identifier):
        with self.service_lock if kind == "services" else self.lock:
            path = self.path(kind, identifier) / "metadata.json"
            if kind == "datasets":
                subset = self.subsets.metadata(self.subsets.load(), identifier)
                if subset is not None:
                    return subset
            if not path.exists():
                raise FileNotFoundError("流程不存在" if kind == "flows" else "数据集或任务不存在")
            return json.loads(path.read_text(encoding="utf-8"))

    def update(self, kind, identifier, **changes):
        with self.service_lock if kind == "services" else self.lock:
            value = self.get(kind, identifier)
            if kind == "datasets" and "name" in changes:
                self.subsets.check_rename(self.list("datasets", include_examples=False), identifier, changes["name"])
            if kind == "datasets" and value.get("storage") == "indices":
                if "group_path" in value:
                    raise ValueError("请在所属划分方案中修改中间分组名称")
                if set(changes) != {"name"}:
                    raise ValueError("索引子集只支持更新名称或重新划分")
                name = changes["name"]
                catalog = self.subsets.load()
                catalog["members"][identifier]["name"] = name
                catalog["plans"][value["splitting"]["plan_id"]]["revision"] += 1
                write_json(self.subsets.catalog, catalog)
                return self.get(kind, identifier)
            value.update(changes)
            write_json(self.path(kind, identifier) / "metadata.json", value)
            if kind == "services":
                self.service_epoch += 1
            if kind == "jobs" and self.job_index is not None:
                self.job_index.publish([value])
            return value

    @staticmethod
    def normalize_frame(frame):
        """校验非空表和字段名，统一行号，供导入和来源重放共用。"""
        if not isinstance(frame, pd.DataFrame) or frame.empty or len(frame.columns) == 0:
            raise ValueError("数据集必须是非空 DataFrame")
        frame = frame.copy(deep=False)
        frame.index = pd.RangeIndex(len(frame))
        frame.attrs.pop("_hs_rows", None)
        frame.attrs.pop("_hs_processing", None)
        frame.attrs.pop("_hs_dictionary", None)
        frame.columns = frame.columns.map(str)
        if not frame.columns.is_unique or any(not x.strip() for x in frame.columns):
            raise ValueError("字段名称必须非空且唯一")
        return frame

    @staticmethod
    def prepare_dataset(frame, *, index_examples=False):
        """校验数据并统一生成字段统计，导入和加工使用同一口径。"""
        frame = Workspace.normalize_frame(frame)
        columns = dataset_columns(frame, index_examples=index_examples)
        # 已有唯一键时整行一定不重复，避免为宽表的每一列再分配整列编码。
        unique = any(c["unique"] == len(frame) for c in columns)
        missing = sum(c["missing"] for c in columns)
        return frame, {"rows": len(frame), "columns": columns, "missing_rate": missing / frame.size, "duplicates": 0 if unique else int(frame.duplicated().sum())}

    @staticmethod
    def dataset_defaults(template, frame):
        """只保留在新字段结构中仍然有效的分析默认选项。"""
        result = {}
        if "dictionary" in template:
            result["dictionary"] = [entry for entry in template["dictionary"] if entry["field"] in frame]
        for key in ("inference_steps", "input_types", "default_target", "default_date", "default_amount", "default_features", "default_overdue"):
            value = template.get(key)
            if key in ("inference_steps", "input_types"):
                if value:
                    result[key] = value
            elif isinstance(value, list):
                result[key] = [col for col in value if col in frame]
            elif value in frame and (key != "default_target" or frame[value].nunique() == 2):
                result[key] = value
        return result

    def add_dataset(self, frame, name, *, processing=None, defaults=None, splitting=None):
        frame, summary = self.prepare_dataset(frame)
        from .execution import frame_identity, sample_rows

        summary.update(self.dataset_defaults(defaults or {}, frame))
        summary.update(frame_identity(frame))
        positions = None
        if processing and processing.get("engine") == "Python":
            # 脚本可以聚合、重排和替换字段，结果以独立表格保存，不继承输入行号或在线表达式。
            summary.pop("inference_steps", None)
            summary.pop("input_types", None)
        elif processing and defaults:
            summary["row_origin"], positions = sample_rows(self, defaults)
            if positions is not None:
                summary["origin_indices"] = True
            summary["inference_steps"] = [*defaults.get("inference_steps", []), *processing.get("frozen", processing.get("rules", []))]
            summary["input_types"] = defaults.get("input_types") or {c["name"]: c["dtype"] for c in defaults["columns"]}
        if processing:
            summary["processing"] = processing
        if splitting:
            summary["splitting"] = splitting

        def save(path):
            frame.to_parquet(path, index=False, row_group_size=32768)
            if positions is not None:
                import numpy as np

                np.save(path.parent / "origin.npy", positions.astype(np.int32), allow_pickle=False)

        return self._write_new_dataset(name, summary, save)

    def add_graph_dataset(self, payload, name):
        """注册带任务标签的图 JSON 快照，文件与元数据一起发布。

        **参数**

        :param payload: 包含 task、graph 及可选异构目标类型的 JSON 字典。
        :param name: 资产的显示名称，长度为 1 到 150 个字符。

        **输出结果**

        :return: 含 id、revision、kind、监督目标数和图规模的元数据字典。

        **参考引用**

        :func:`hscredit.web.graph_datasets.parse_graph_dataset`。

        **参考样例**

        >>> from tempfile import TemporaryDirectory
        >>> from hscredit.web.storage import Workspace
        >>> from hscredit.web.graph_datasets import karate_dataset
        >>> with TemporaryDirectory() as folder:
        ...     meta = Workspace(folder).add_graph_dataset(karate_dataset(), "俱乐部")
        ...     assert meta["graph"]["nodes"] == 34
        """
        from .graph_datasets import parse_graph_dataset

        summary = parse_graph_dataset(payload).summary()
        metadata = {"kind": "graph", "graph": summary, "rows": summary["targets"], "columns": []}
        return self._write_new_dataset(name, metadata, lambda path: write_json(path, payload), filename="graph.json")

    def read_graph_dataset(self, identifier, revision=None):
        """读取指定版本的图拓扑、特征和监督目标。

        **参数**

        :param identifier: 注册图数据集返回的 id。
        :param revision: 快照版本，None 表示当前版本。

        **输出结果**

        :return: GraphDataset，可交给图划分算子。

        **参考引用**

        :meth:`add_graph_dataset`、:func:`hscredit.web.flow_graph_learning.split_graph`。

        **参考样例**

        >>> from tempfile import TemporaryDirectory
        >>> from hscredit.web.storage import Workspace
        >>> from hscredit.web.graph_datasets import karate_dataset
        >>> with TemporaryDirectory() as folder:
        ...     workspace = Workspace(folder)
        ...     meta = workspace.add_graph_dataset(karate_dataset(), "俱乐部")
        ...     graph = workspace.read_graph_dataset(meta["id"], meta["revision"])
        ...     assert len(graph.labels) == 34
        """
        from .graph_datasets import parse_graph_dataset

        with self.lock:
            meta = self.dataset_version(identifier, revision, include_examples=False)
            if meta.get("kind") != "graph":
                raise ValueError("请选择已登记的图数据集")
            return parse_graph_dataset(json.loads((self.path("datasets", identifier) / "graph.json").read_text(encoding="utf-8")))

    def _write_new_dataset(self, name, summary, write_data, *, filename="data.parquet"):
        name = str(name).strip()
        if not name or len(name) > 150:
            raise ValueError("数据集名称长度必须为 1 到 150 个字符")
        identifier = uuid4().hex
        metadata = {"id": identifier, "name": name, **summary, "created_at": now(), "revision": 1, "data_file": filename, "history": []}
        with self.lock:
            directory = self.path("datasets", identifier)
            directory.mkdir()
            try:
                write_data(directory / filename)
                write_json(directory / "metadata.json", metadata)
            except Exception:
                shutil.rmtree(directory)
                raise
        return metadata

    def copy_dataset(self, identifier, expected_revision):
        """将当前版本保存为可独立加工和划分的新数据集。"""
        from .processing import DatasetConflict

        with self.lock:
            datasets = self.list("datasets", include_examples=False)
            if any(d["id"] == identifier and d.get("parent_id") for d in datasets):
                raise ValueError("仅原始数据集支持复制，请从所属源数据集复制")
            source = self.dataset_version(identifier, include_examples=False)
            if source.get("revision", 1) != expected_revision:
                raise DatasetConflict("数据集已更新，请刷新后复制")
            occupied = {d["name"] for d in datasets if not d.get("parent_id")}
            number = 1
            while True:
                suffix = "（副本）" if number == 1 else f"（副本 {number}）"
                name = source["name"][: 150 - len(suffix)] + suffix
                if name not in occupied:
                    break
                number += 1
            fields = {k: v for k, v in source.items() if k in {"rows", "columns", "missing_rate", "duplicates", "note", "dictionary"} or k.startswith("default_")}

            if source.get("kind") == "graph":
                fields.update(kind="graph", graph=source["graph"])
                return self._write_new_dataset(name, fields, lambda path: shutil.copyfile(self.path("datasets", identifier) / "graph.json", path), filename="graph.json")
            for key in ("row_set", "origin_indices", "inference_steps", "input_types"):
                if key in source:
                    fields[key] = source[key]
            fields["row_origin"] = source.get("row_origin", source["id"])

            def save(path):
                shutil.copyfile(self.data_path(source), path)
                if fields.get("origin_indices"):
                    shutil.copyfile(self.data_path(source).parent / "origin.npy", path.parent / "origin.npy")

            return self._write_new_dataset(name, fields, save)

    def add_split_datasets(self, parts, *, source, config, excluded_rows, paths=None, plan_id=None, plan_revision=None, groups=None, pinned=False):
        """仅保存相对源版本的行位置，原子发布划分方案。"""
        return self.subsets.save(parts, source, config, excluded_rows, paths, plan_id, plan_revision, groups, pinned)

    def check_split_names(self, source_id, plan_id, plan_revision, names, config):
        with self.lock:
            datasets = self.list("datasets", include_examples=False)
            previous = self.subsets.plan_members(source_id, plan_id, plan_revision, datasets, self.subsets.load())
            owned = {child["id"] for child in previous}
            if self.subsets.names_in_use(datasets, source_id, owned).intersection(names):
                raise ValueError("子集不能与父数据集或同级子集重名")
            if previous:
                self.subsets.match_outputs(datasets, previous, config, names)

    def dataset_version(self, identifier, revision=None, *, include_examples=True):
        with self.lock:
            if revision is not None and (not isinstance(revision, int) or isinstance(revision, bool) or revision < 1):
                raise ValueError("数据版本不存在")
            physical = self.path("datasets", identifier) / "metadata.json"
            subset = self.subsets.metadata(self.subsets.load(), identifier, revision, include_examples=include_examples)
            if subset is not None:
                return subset
            if not physical.exists():
                raise FileNotFoundError("数据集不存在")
            current = json.loads(physical.read_text(encoding="utf-8"))
            number = current.get("revision", 1)
            if revision is None or revision == number:
                return current
            if revision > number:
                raise ValueError("数据版本不存在")
            snapshot = self.path("datasets", identifier) / "versions" / f"{revision}.json"
            if not snapshot.exists():
                raise ValueError("数据版本不存在")
            return json.loads(snapshot.read_text(encoding="utf-8"))

    def save_dictionary(self, identifier, entries, *, expected_revision, expected_dictionary_revision):
        """原子替换当前数据版本的字段字典，不改写样本、索引或分析版本。"""
        from .processing import DatasetConflict

        with self.lock:
            meta = self.dataset_version(identifier, include_examples=False)
            if meta.get("kind") == "graph":
                raise ValueError("图数据集不支持字段字典")
            if meta.get("revision", 1) != expected_revision or meta.get("dictionary_revision", 0) != expected_dictionary_revision:
                raise DatasetConflict("数据集或字典已更新，请导出需要保留的修改，刷新后重新编辑")
            fields = {col["name"] for col in meta["columns"]}
            seen = set()
            for entry in entries:
                field = entry["field"]
                if field not in fields:
                    raise ValueError(f"数据集中不存在字段「{field}」")
                if field in seen:
                    raise ValueError(f"字典中字段「{field}」重复")
                if not entry["name"].strip():
                    raise ValueError(f"请填写字段「{field}」的中文名称")
                seen.add(field)
            if meta.get("storage") == "indices":
                path = self.subsets.directory(meta["root_id"], meta["generation"]) / (identifier + ".json")
            else:
                path = self.path("datasets", identifier) / "metadata.json"
            changes = {"dictionary": entries, "dictionary_revision": expected_dictionary_revision + 1}
            write_json(path, {**meta, **changes})
            return changes

    def data_path(self, metadata):
        if metadata.get("kind") == "graph":
            raise ValueError("图数据集请使用图学习画布节点")
        filename = metadata.get("data_file", "data.parquet")
        if not re.fullmatch(r"data(?:-[0-9a-f]{32})?\.parquet", filename):
            raise ValueError("数据文件标识不合法")
        return self.path("datasets", metadata["id"]) / filename

    def read_dataset(self, identifier, revision=None, *, columns=None):
        # 版本文件不可变，读取快照后释放元数据锁再执行磁盘 I/O。
        metadata = self.dataset_version(identifier, revision, include_examples=False)
        return self.read_snapshot_columns(metadata, columns)

    def read_snapshot_columns(self, metadata, columns):
        """同一任务分批投影已固定版本的字段，避免反复解析整份宽表元数据。"""
        from .dictionary_labels import attach_dictionary

        if metadata.get("storage") == "indices":
            frame = self.subsets.read(metadata, columns)
        else:
            frame = pd.read_parquet(self.data_path(metadata), columns=columns)
        if metadata.get("inference_steps"):
            frame.attrs["_hs_processing"] = {"rules": metadata["inference_steps"], "types": metadata.get("input_types", {})}
        return attach_dictionary(frame, {e["field"]: e for e in metadata.get("dictionary", [])})

    def read_flow_frame(self, identifier, revision, *, columns=None):
        from .execution import sample_rows

        metadata = self.dataset_version(identifier, revision, include_examples=False)
        frame = self.read_dataset(identifier, revision, columns=columns)
        origin, positions = sample_rows(self, metadata)
        frame.attrs["_hs_rows"] = {"origin": origin}
        if positions is not None:
            frame.attrs["_hs_rows"]["positions"] = positions.astype("int32").tobytes().hex()
        return frame

    def preview_schema(self, identifier, revision):
        """宽表预览只需行数、列名和物理位置，不重复解析全部示例值。"""
        with self.lock:
            path = self.path("datasets", identifier) / "metadata.json"
            # 子集可能复用旧版物理标识，始终由子集目录判定可见性和版本。
            if self.subsets.catalog.exists() or not path.exists():
                return self.dataset_version(identifier, revision, include_examples=False)
            stat = path.stat()
            key = (identifier, revision, stat.st_ino, stat.st_mtime_ns, stat.st_size)

            def load():
                meta = self.dataset_version(identifier, revision, include_examples=False)
                return {**{k: meta[k] for k in ("id", "rows", "revision", "data_file", "kind") if k in meta}, "columns": [{"name": c["name"]} for c in meta["columns"]]}

            return self.preview_schemas.get(key, load, lambda _: stat.st_size)

    def read_rows(self, metadata, positions, columns=None):
        """只投影预览命中行，包含多级索引子集。"""
        return self.subsets.read(metadata, columns, positions=positions)

    def dataset_in_use(self, identifier):
        """同时保护训练、测试与其他评估集。"""
        jobs = self.list("jobs") if self.job_index is None else self.job_index.active.values()
        for job in jobs:
            if job["status"] in {"排队中", "运行中", "停止中"}:
                config = job["config"]
                if job["kind"] == "flow" and any(n["params"].get("dataset_id") == identifier for n in config["flow_graph"]["nodes"]):
                    return True
                if identifier in {job["dataset_id"], (config.get("test_dataset") or {}).get("id"), (config.get("psi_dataset") or {}).get("id"), *(b["id"] for b in config.get("evaluation_datasets", []))}:
                    return True
        return False

    def replace_dataset(self, identifier, frame, *, expected_revision, processing, template=None):
        """新数据文件写完后原子切换元数据指针，失败不会留下半完成数据集。"""
        from .processing import DatasetConflict

        frame, summary = self.prepare_dataset(frame)
        with self.lock:
            current = self.get("datasets", identifier)
            if current.get("storage") == "indices":
                raise DatasetConflict("索引子集引用源数据，请另存字段加工结果")
            revision = current.get("revision", 1)
            if revision != expected_revision:
                raise DatasetConflict("数据集已被更新，请刷新后重新预览")
            if self.dataset_in_use(identifier):
                raise DatasetConflict("数据集有正在运行或排队的任务，请完成后更新，或另存为新数据集")
            directory = self.path("datasets", identifier)
            versions = directory / "versions"
            versions.mkdir(exist_ok=True)
            baseline = versions / f"{revision}.json"
            if not baseline.exists() or current.get("dictionary_revision"):
                write_json(baseline, current)
            filename = f"data-{uuid4().hex}.parquet"
            updated = {**current, **summary, "data_file": filename, "revision": revision + 1, "updated_at": now(), "processing": processing}
            from .execution import frame_identity

            prior = template or current
            updated.update(frame_identity(frame))
            updated.pop("origin_indices", None)
            if processing.get("engine") != "Python":
                updated["row_origin"] = prior.get("row_origin", identifier)
                if prior.get("origin_indices"):
                    updated["origin_indices"] = True
            history = current.get("history") or [{"revision": revision, "at": current["created_at"], "description": current.get("processing", {}).get("description", "初始数据"), "columns": len(current["columns"])}]
            updated["history"] = history + [{"revision": revision + 1, "at": updated["updated_at"], "description": processing["description"], "columns": len(frame.columns)}]
            for key in ("default_target", "default_date", "default_amount", "default_features", "default_overdue", "dictionary", "dictionary_revision"):
                updated.pop(key, None)
            updated.update(self.dataset_defaults(prior, frame))
            if processing.get("engine") == "Python":
                updated.pop("inference_steps", None)
                updated.pop("input_types", None)
            else:
                updated["inference_steps"] = [*prior.get("inference_steps", []), *processing.get("frozen", processing.get("rules", []))]
                updated["input_types"] = prior.get("input_types") or {c["name"]: c["dtype"] for c in prior["columns"]}
            snapshot = versions / f"{revision + 1}.json"
            try:
                frame.to_parquet(directory / filename, index=False, row_group_size=32768)
                write_json(snapshot, updated)
                write_json(directory / "metadata.json", updated)
            except Exception:
                (directory / filename).unlink(missing_ok=True)
                snapshot.unlink(missing_ok=True)
                raise
            return updated

    def delete_dataset(self, identifier):
        with self.lock:
            current = self.get("datasets", identifier)
            if current.get("storage") == "indices":
                raise ValueError("请在重新划分中移除子集，或删除整个划分方案")
            if any(d.get("parent_id") == identifier for d in self.list("datasets", include_examples=False)):
                raise ValueError("该数据集仍有划分方案，请先删除方案再删除源数据")
            catalog = self.subsets.load()
            dependent_ids = [key for key, member in catalog["members"].items() if member["root_id"] == identifier]
            if any(self.dataset_in_use(key) for key in [identifier, *dependent_ids]):
                raise ValueError("该数据集仍有待完成的任务，请任务结束后删除")
            shutil.rmtree(self.path("datasets", identifier))
