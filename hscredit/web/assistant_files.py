"""本机 AI 工作区文件浏览、预览和带版本核对的文件操作。"""

import codecs
import ntpath
import os
import shutil
import stat
import tempfile
import threading
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Literal
from uuid import uuid4
from zipfile import ZipFile

from fastapi import File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

_reserved = getattr(ntpath, "isreserved", lambda part: PureWindowsPath(part).is_reserved())


class _Operation(BaseModel, extra="forbid"):
    action: Literal["mkdir", "create", "save", "move", "delete"]
    path: str = Field(min_length=1, max_length=2048)
    target: str = Field("", max_length=2048)
    version: str = Field("", max_length=160)
    text: str = Field("", max_length=1048576)


def _check(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("工作区不支持链接或联接点")
    if not stat.S_ISDIR(info.st_mode) and not (stat.S_ISREG(info.st_mode) and info.st_nlink == 1):
        raise ValueError("仅支持普通文件或文件夹")
    return info


def _child(root, name, new=False):
    """路径始终相对专用根目录。逐级拒绝链接，包括指向目录外的父级链接。"""
    if not name:
        raise ValueError("请指定文件或文件夹")
    parts = name.split("/")
    for part in parts:
        if not part or part in (".", "..") or part.endswith((" ", ".")) or _reserved(part) or any(ord(c) < 32 or c in '<>:"|?*\\' for c in part):
            raise ValueError("文件名或路径无效")
    path = root
    for i, part in enumerate(parts):
        path = path / part
        if new and i == len(parts) - 1:
            if os.path.lexists(path):
                raise FileExistsError
        else:
            _check(path)
    return path


def _creation_time(info):
    """旧版 Python 在 Windows 用 ctime 表示创建时间，Unix 的 ctime 只记录元数据变化。"""
    birth = getattr(info, "st_birthtime", None)
    if birth is None and os.name == "nt":
        birth = info.st_ctime
    if not birth:
        return None
    try:
        return datetime.fromtimestamp(birth, timezone.utc).isoformat()
    except (OSError, OverflowError, ValueError):
        return None


def _entry(path, root):
    info = _check(path)
    folder = stat.S_ISDIR(info.st_mode)
    return {
        "name": path.name,
        "path": path.relative_to(root).as_posix(),
        "folder": folder,
        "size": None if folder else info.st_size,
        "created": _creation_time(info),
        "modified": datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat(),
        "version": f"{info.st_ino}-{info.st_size}-{info.st_mtime_ns}-{info.st_ctime_ns}",
    }


def _preview(path, entry, sheet_name=""):
    if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".gif") and entry["size"] <= 16 * 1024**2:
        return {"kind": "image"}
    if path.suffix.lower() == ".xlsx" and entry["size"] <= 16 * 1024**2:
        from openpyxl import load_workbook

        try:
            # 工作簿的共享字符串表即使在只读模式下也会展开，先核对解压体积。
            with ZipFile(path) as archive:
                if sum(item.file_size for item in archive.infolist()) > 64 * 1024**2:
                    return {"kind": "binary"}
            book = load_workbook(path, read_only=True, data_only=True, keep_links=False)
            try:
                sheets = [item.title for item in book.worksheets if item.sheet_state == "visible"]
                if sheet_name and sheet_name not in sheets:
                    raise HTTPException(400, "指定的工作表不可用，请重新打开工作簿")
                sheet = book[sheet_name or sheets[0]]
                rows = [[str(v)[:500] if v is not None else "" for v in row] for row in sheet.iter_rows(max_row=100, max_col=30, values_only=True)]
                while rows and not any(rows[-1]):
                    rows.pop()
                width = max((i + 1 for row in rows for i, value in enumerate(row) if value), default=0)
                return {"kind": "sheet", "sheets": sheets, "sheet": sheet.title, "rows": [row[:width] for row in rows]}
            finally:
                book.close()
        except HTTPException:
            raise
        except Exception:
            return {"kind": "binary"}
    with path.open("rb") as stream:
        content = stream.read(1024**2)
    if b"\0" not in content:
        try:
            partial = len(content) < entry["size"]
            text = codecs.getincrementaldecoder("utf-8-sig")().decode(content, final=not partial)
            return {"kind": "text", "text": text, "partial": partial}
        except UnicodeDecodeError:
            pass
    return {"kind": "binary"}


def install_file_browser(app):
    """仅复用平台鉴权和本机访问边界，不通过模型传输文件内容。"""
    from .assistant import ensure_assistant_workspace

    lock = threading.Lock()

    def publish(source):
        """只发布内置技能生成的图表与工作簿。与文件浏览器共用锁，独占创建且不接受调用方文件名。"""
        from .assistant_exports import PLOT_NAMES

        titles = {".png": "分箱图", ".xlsx": "分箱统计"}
        if source.suffix not in titles or not source.is_file() or not _check(source).st_size:
            raise ValueError("技能没有生成有效的交付文件")
        title = source.stem if source.suffix == ".xlsx" and source.stem in {"数据集总览", "综合工作簿"} else titles[source.suffix]
        if source.suffix == ".png" and source.stem in PLOT_NAMES.values():
            title = source.stem
        name = f"{title}-{uuid4().hex[:12]}{source.suffix}"
        with lock:
            root = ensure_assistant_workspace(app.state.assistant_workspace)
            target = _child(root, name, new=True)
            with source.open("rb") as stream:
                output = target.open("xb")
                try:
                    with output:
                        shutil.copyfileobj(stream, output)
                except OSError:
                    target.unlink(missing_ok=True)
                    raise
        return name

    app.state.publish_assistant_file = publish

    @contextmanager
    def workspace(request):
        if request.url.scheme != "http" or request.url.hostname not in ("127.0.0.1", "localhost") or not request.client or request.client.host not in ("127.0.0.1", "::1"):
            raise HTTPException(403, "工作区文件仅供本机访问")
        try:
            with lock:
                yield ensure_assistant_workspace(app.state.assistant_workspace)
        except FileNotFoundError:
            raise HTTPException(404, "文件或文件夹已不存在，请刷新") from None
        except FileExistsError:
            raise HTTPException(409, "已有同名文件或文件夹，请更换名称") from None
        except OSError:
            raise HTTPException(400, "文件操作失败，请检查路径、权限或文件占用情况") from None

    @app.get("/api/assistant/files")
    def browse(request: Request, path: str = "", sheet: str = ""):
        with workspace(request) as root:
            location = _child(root, path) if path else root
            if location.is_file():
                entry = _entry(location, root)
                return {**entry, **_preview(location, entry, sheet)}
            items = []
            for item in location.iterdir():
                with suppress(ValueError, OSError):
                    items.append(_entry(item, root))
            return {"kind": "folder", "path": path, "directory": str(location), "items": sorted(items, key=lambda row: (not row["folder"], row["name"].casefold()))}

    @app.get("/api/assistant/files/download")
    def download(request: Request, path: str):
        with workspace(request) as root:
            source = _child(root, path)
            if not source.is_file():
                raise ValueError("请选择文件下载")
            return FileResponse(source, filename=source.name, media_type="application/octet-stream", headers={"X-Content-Type-Options": "nosniff"})

    @app.post("/api/assistant/files/upload")
    def upload(request: Request, file: UploadFile = File(...), path: str = Form("")):
        if not file.filename or "/" in file.filename:
            raise ValueError("上传文件名无效")
        with workspace(request) as root:
            target = _child(root, (path + "/" if path else "") + file.filename, new=True)
            stream = target.open("xb")
            try:
                with stream:
                    shutil.copyfileobj(file.file, stream)
            except OSError:
                target.unlink(missing_ok=True)
                raise
            return _entry(target, root)

    @app.post("/api/assistant/files")
    def operate(request: Request, change: _Operation):
        with workspace(request) as root:
            path = _child(root, change.path, new=change.action in ("mkdir", "create"))
            if change.action == "mkdir":
                path.mkdir()
            elif change.action == "create":
                path.open("xb").close()
            else:
                entry = _entry(path, root)
                if entry["version"] != change.version:
                    raise HTTPException(409, "内容已变化，请刷新后重新操作")
                if change.action == "move":
                    target = _child(root, change.target, new=True)
                    path = path.rename(target)
                elif change.action == "delete":
                    if entry["folder"]:
                        if any(path.iterdir()):
                            raise ValueError("只允许删除空文件夹")
                        path.rmdir()
                    else:
                        path.unlink()
                    return {"deleted": True}
                else:
                    if entry["folder"] or entry["size"] > 1024**2:
                        raise ValueError("仅可编辑不超过 1 MiB 的 UTF-8 文本")
                    original = path.read_bytes()
                    if b"\0" in original or "\0" in change.text:
                        raise ValueError("仅可编辑不超过 1 MiB 的 UTF-8 文本")
                    try:
                        original.decode("utf-8-sig")
                    except UnicodeDecodeError:
                        raise ValueError("仅可编辑 UTF-8 文本") from None
                    encoding = "utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8"
                    text = change.text.replace("\n", "\r\n") if b"\r\n" in original and "\r" not in change.text else change.text
                    content = text.encode(encoding)
                    if len(content) > 1024**2:
                        raise ValueError("保存的文本不能超过 1 MiB")
                    temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
                    try:
                        with temp:
                            temp.write(content)
                        shutil.copymode(path, temp.name)
                        if _entry(path, root)["version"] != change.version:
                            raise HTTPException(409, "文件已变化，请刷新后重新保存")
                        os.replace(temp.name, path)
                    finally:
                        Path(temp.name).unlink(missing_ok=True)
            return _entry(path, root)
