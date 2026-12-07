"""链接取数的 HTTP 请求配置、凭据分离及本机文件前处理。"""

import json
import ntpath
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import Dict, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, StrictStr, validator

from .service_calls import CREDENTIAL_NAME

DOWNLOAD_HEADER = "X-HSCredit-Download"
SCRIPT_TIMEOUT = 60


class DownloadOptions(BaseModel):
    """HTTP 请求与下载后、读表前的文件处理配置。

    **参数**

    method、headers、body 定义 HTTP 请求；save_request 控制普通请求参数的保存。
    processor 选择直接读取、Python 或 Bash，script 和 output_file 指定脚本和结果文件。

    **属性**

    headers 的键为 HTTP 字段名，值为单行字符串；body 保留编辑器输入的原文。

    **参考样例**

    >>> options = DownloadOptions(method="POST", body='{"group":"oot"}')
    """

    method: Literal["GET", "POST"] = "GET"
    headers: Dict[str, StrictStr] = Field(default_factory=dict)
    body: str = Field("", max_length=1024 * 1024)
    save_request: bool = False
    processor: Literal["none", "python", "shell"] = "none"
    script: str = Field("", max_length=65536)
    output_file: str = Field("result.csv", min_length=1, max_length=200)

    @validator("headers")
    def check_headers(cls, headers):
        reserved = {"host", "content-length", "transfer-encoding", "connection", "upgrade", DOWNLOAD_HEADER.lower()}
        seen = set()
        for key, value in headers.items():
            if not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", key) or key.lower() in reserved | seen:
                raise ValueError("请求头名称重复、无效或由 HTTP 客户端管理")
            if not value.isascii() or any((ord(c) < 32 and c != "\t") or ord(c) == 127 for c in value):
                raise ValueError("请求头值需为单行 ASCII 文本")
            seen.add(key.lower())
        return headers

    class Config:
        extra = "forbid"


def saved_download(request):
    """生成可保存的取数配置，记录重取时需要另行补充的参数。"""
    config = request.dict(exclude={"name"})
    parts = urlsplit(request.url)
    if parts.query or parts.fragment:
        config["url"] = ""
    saved_headers, required = {}, []
    for name, value in request.headers.items():
        if value and (CREDENTIAL_NAME.search(name) or not request.save_request):
            required.append(name)
        else:
            saved_headers[name] = value
    config.update(headers=saved_headers, required_headers=required, require_body=bool(request.body and not request.save_request))
    if not request.save_request:
        config["body"] = ""
    return config


def replay_request(config, suffix):
    """合并画布配置与本次回放的请求头和请求体，保留多来源环境变量后缀。"""
    params = {key: config[key] for key in DownloadOptions.__fields__ if key in config}
    headers = httpx.Headers(params.get("headers", {}))
    env_key = "HSCREDIT_FLOW_HEADERS" + suffix
    if env_key in os.environ:
        try:
            supplied = json.loads(os.environ[env_key])
            if not isinstance(supplied, dict) or not all(isinstance(v, str) for v in supplied.values()):
                raise ValueError()
            headers.update(supplied)
        except (TypeError, ValueError):
            raise ValueError(f"{env_key} 须为请求头名称和字符串值组成的 JSON 对象") from None
    if any(not headers.get(k) for k in config.get("required_headers", [])):
        raise ValueError(f"请通过 {env_key} 补充本次下载需要的请求头")
    body_key = "HSCREDIT_FLOW_BODY" + suffix
    if config.get("require_body") and not os.environ.get(body_key):
        raise ValueError(f"请通过 {body_key} 提供本次下载的请求体")
    return dict(params, headers=dict(headers), body=os.environ.get(body_key, params.get("body", "")))


def fetch_content(request, max_bytes):
    """按 HTTP 重定向语义下载响应，不跨站转发自定义请求头和原请求体。"""
    if request.method == "GET" and request.body:
        raise ValueError("携带请求体时请选择 POST")
    headers = httpx.Headers(request.headers)
    if request.body and "Content-Type" not in headers:
        headers["Content-Type"] = "application/json"
    try:
        with httpx.Client(timeout=30) as client:
            outgoing = client.build_request(request.method, request.url, headers=headers, content=request.body.encode("utf-8") or None)
            for _ in range(6):
                url = outgoing.url
                if url.scheme not in {"http", "https"} or not url.host or url.userinfo:
                    raise ValueError("请填写 HTTP 或 HTTPS 数据文件链接")
                if outgoing.method != "GET":
                    outgoing.headers[DOWNLOAD_HEADER] = "1"
                response = client.send(outgoing, stream=True)
                try:
                    redirect = response.next_request
                    if redirect is not None:
                        target = redirect.url
                        if (url.scheme, url.host, url.port) != (target.scheme, target.host, target.port):
                            if redirect.method == "POST" and request.body:
                                raise ValueError("跨站重定向需要重新发送请求体，请直接填写最终下载地址")
                            redirect = httpx.Request(redirect.method, target)
                        outgoing = redirect
                        continue
                    response.raise_for_status()
                    content = bytearray()
                    for block in response.iter_bytes(65536):
                        content.extend(block)
                        if len(content) > max_bytes:
                            raise ValueError("下载文件不能超过 100 MB")
                    return content, url.path
                finally:
                    response.close()
    except (httpx.HTTPError, httpx.InvalidURL):
        raise ValueError("下载失败，请检查链接、请求参数和下载权限") from None
    raise ValueError("下载链接重定向次数过多")


def _bash():
    # Windows 的 System32/bash.exe 可能只是 WSL 启动器，优先使用 Git Bash。
    if os.name == "nt":
        git = shutil.which("git")
        if git:
            candidate = Path(git).parent.parent / "bin" / "bash.exe"
            if candidate.is_file():
                return str(candidate)
    bash = shutil.which("bash")
    if not bash:
        raise ValueError("未找到 Bash 解释器，请安装 Bash 或选择 Python 前处理")
    return bash


def _invalid_windows_name(part):
    """所有平台按 Windows 规则校验输出路径中的单个名称。"""
    if sys.version_info >= (3, 13):
        return ntpath.isreserved(part)
    return PureWindowsPath(part).is_reserved() or part.endswith((".", " ")) or re.search(r'[<>:"|?*\x00-\x1f]', part) is not None


def processing_output(request):
    """在发起下载前检查脚本及其相对输出路径。"""
    if not request.script.strip():
        raise ValueError("请填写下载后的前处理脚本")
    relative = PureWindowsPath(request.output_file)
    reserved = {"input.bin", "process.py", "process.sh", "stderr.log"}
    if relative.drive or relative.root or not relative.parts or ".." in relative.parts or request.output_file.endswith(("/", "\\")) or any(_invalid_windows_name(part) for part in relative.parts):
        raise ValueError("输出文件须为临时目录中的相对路径")
    if relative.parts[0].casefold() in reserved:
        raise ValueError("输出文件路径与前处理工作文件冲突")
    return Path(*relative.parts)


def process_file(content, request, relative, max_bytes):
    """在独立临时目录执行用户编写的脚本，并读取指定输出文件。"""
    from .jobs import terminate_process_tree

    with TemporaryDirectory(prefix="hscredit-download-") as tmp:
        root = Path(tmp)
        source = root / "input.bin"
        python = request.processor == "python"
        script = root / ("process.py" if python else "process.sh")
        log = root / "stderr.log"
        output = root / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(content)
        script.write_bytes(request.script.replace("\r\n", "\n").encode("utf-8"))
        command = [sys.executable, script.name] if python else [_bash(), script.name]
        command.extend([source.name, output.relative_to(root).as_posix()])
        with log.open("w+b") as errors:
            process = subprocess.Popen(
                command,
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=errors,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                status = process.wait(timeout=SCRIPT_TIMEOUT)
            except subprocess.TimeoutExpired:
                terminate_process_tree(process)
                raise ValueError(f"前处理超时（{SCRIPT_TIMEOUT} 秒）") from None
            if status:
                errors.seek(max(0, errors.tell() - 2000))
                detail = errors.read(2000).decode("utf-8", errors="replace").strip()
                raise ValueError(f"前处理失败（退出码 {status}）" + (f"：{detail}" if detail else ""))
        if not output.is_file() or root.resolve() not in output.resolve().parents:
            raise ValueError("前处理未在指定位置生成输出文件：" + request.output_file)
        if output.stat().st_size > max_bytes:
            raise ValueError("前处理输出文件不能超过 100 MB")
        return output.read_bytes(), output.name
