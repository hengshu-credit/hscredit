"""工作台任务的阶段结果和增量输出，独立于分析结果及制品。"""

import codecs
import json
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import islice
from time import monotonic

from .storage import write_json

LOG_BYTES = 16 * 1024
PREVIEW_FILE = "stage-preview.json"
SUMMARY_FILE = "summary-preview.json"
_preview_writer = ContextVar("web_job_preview", default=None)


def _cell(value):
    if isinstance(value, str):
        return value if len(value) <= 160 else value[:160] + "…"
    if isinstance(value, (list, dict, tuple)):
        return f"（{len(value)} 项）"
    return value


@contextmanager
def stage_previews(directory, log=None):
    """仅在工作进程中启用。取已有结果的小切片，不保留原表引用。"""
    next_update = 0

    def publish(title, rows):
        nonlocal next_update
        current = monotonic()
        if current < next_update or not isinstance(rows, list) or not rows:
            return
        next_update = current + 0.5
        try:
            sample = [{_cell(key): _cell(value) for key, value in islice(row.items(), 16)} for row in rows[:10]]
            write_json(directory / PREVIEW_FILE, {"title": _cell(title), "rows": sample, "total": len(rows)})
            if log:
                log(f"已生成 {_cell(title)}（{len(rows)} 行）")
        except (OSError, AttributeError, TypeError, ValueError, OverflowError):
            # Windows 读取时可能拒绝替换文件，预览失败不能影响正式报告。
            pass

    token = _preview_writer.set(publish)
    try:
        yield
    finally:
        _preview_writer.reset(token)


def preview_table(title, rows):
    publish = _preview_writer.get()
    if publish is not None:
        publish(title, rows)


def read_flow_result(path):
    """旧画布只登记有文件的执行分支，按当时保存的步骤编号恢复其结果表索引。"""
    data = json.loads(path.read_bytes())
    outputs = data.get("node_outputs", {})
    legacy = [output for output in outputs.values() if "tables" not in output and output.get("ports")]
    if legacy:
        by_step = {}
        for title in data.get("tables", {}):
            step, separator, _ = title.partition(" / ")
            if separator:
                by_step.setdefault(step, []).append(title)
        for output in legacy:
            output["tables"] = []
            for port in output["ports"].values():
                port["tables"] = by_step.get(port.get("step"), [])
                output["tables"].extend(port["tables"])
    return data


def read_output(directory, metadata, offset, preview_version):
    """按字节续读日志。首次进入或落后过多时只取末段，跨块的中文留到下次。"""
    output = {}
    try:
        with (directory / "worker.log").open("rb") as stream:
            end = stream.seek(0, 2)
            start = max(offset if offset <= end else 0, end - LOG_BYTES)
            stream.seek(start)
            data = stream.read(end - start)
        # 从日志中段开始时跳过开头不完整的字符。
        if start > offset:
            skip = 0
            while skip < min(3, len(data)) and data[skip] & 0xC0 == 0x80:
                skip += 1
            start += skip
            data = data[skip:]
        text, consumed = codecs.utf_8_decode(data, "replace", metadata["status"] not in {"运行中", "停止中"})
        output.update(text=text, offset=start + consumed, reset=start != offset)
    except OSError:
        pass
    if metadata["status"] == "运行中":
        path = directory / (SUMMARY_FILE if metadata["kind"] == "third_party" else PREVIEW_FILE)
        try:
            version = str(path.stat().st_mtime_ns)
            if version != preview_version:
                output["preview"] = json.loads(path.read_text(encoding="utf-8"))
                output["preview_version"] = version
        except (OSError, ValueError):
            pass
    elif metadata["status"] == "成功":
        output["workbooks"] = [name for name in metadata.get("artifacts", []) if name.endswith(".xlsx")]
    return output
