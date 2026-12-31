"""独立技能的标准库启动器。维护源在 hscredit/skills_runtime/standalone.py，各技能随包携带同一份副本。"""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import venv
from contextlib import contextmanager
from pathlib import Path

_ISOLATED = ("-I", "-X", "utf8")
_BOOST = {"xgb", "xgboost", "lgb", "lightgbm", "cat", "catboost", "ngb", "ngboost"}


class LauncherError(Exception):
    """可直接返回给技能调用者的引导错误。"""

    def __init__(self, code, message, field=None):
        super().__init__(message)
        self.code = code
        self.field = field


def _parser():
    parser = argparse.ArgumentParser(description="运行独立 HSCredit 技能或预建隔离环境")
    parser.add_argument("request", nargs="?", help="UTF-8 JSON 请求文件路径")
    parser.add_argument("--debug", action="store_true", help="返回脱敏后的调试信息")
    parser.add_argument("--prepare", action="store_true", help="只准备隔离运行环境")
    parser.add_argument("--tune", action="store_true", help="预装调参依赖")
    parser.add_argument("--boost", action="store_true", help="预装 Boosting 依赖")
    return parser


def _contains_object_ref(value):
    if isinstance(value, dict):
        return value.get("kind") == "object_ref" or any(_contains_object_ref(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_object_ref(item) for item in value)
    return False


def _extras(request):
    """只从登记的模型名及操作选择固定扩展，不允许请求提供安装来源或包名。"""
    operation = request.get("operation")
    params = request.get("parameters", {})
    extras = []
    if operation in {"model_fit", "model_tune", "component_create"} and isinstance(params, dict):
        if any(str(params.get(key, "")).lower() in _BOOST for key in ("model_type", "model", "component")):
            extras.append("boost")
    if operation == "model_tune":
        extras.append("tune")
    return tuple(extras)


def _cache_root():
    system = platform.system()
    if system == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif system == "Darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return (base / "hscredit" / "skills" / "envs").resolve()


def _venv_python(directory):
    if sys.platform == "win32":
        return directory / "Scripts" / "python.exe"
    return directory / "bin" / "python"


def _source(config):
    package = config["hscredit"]
    ref = package["ref"]
    digest = package.get("sha256", "")
    if package.get("package") != "hscredit" or package["repository"] != "https://github.com/hengshu-credit/hscredit.git" or not re.fullmatch("[0-9a-f]{40}", ref) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise LauncherError(code="SCHEMA_INVALID", message="技能运行时需要官方仓库的完整提交号和归档 SHA256，请重新安装技能", field="runtime.json")
    return f"https://codeload.github.com/hengshu-credit/hscredit/tar.gz/{ref}#sha256={digest}"


def _requirement(source, extras):
    suffix = f"[{','.join(sorted(set(extras)))}]" if extras else ""
    if source.startswith(("https://", "git+")):
        return f"hscredit{suffix} @ {source}"
    return f"{source}{suffix}"


def environment_key(source, extras, python_version):
    payload = {"source": str(source), "extras": sorted(set(extras)), "python": python_version}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@contextmanager
def _install_lock(path):
    """在首次并发调用时只允许一个安装进程，进程退出后系统自动释放锁。"""
    with path.open("a+b") as handle:
        if sys.platform == "win32":
            import msvcrt

            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            deadline = time.monotonic() + 1800
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise LauncherError(code="DEPENDENCY_INSTALL_FAILED", message="等待其他技能安装超时，请检查安装进程") from None
                    time.sleep(0.5)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield


def _run_install(python, requirement):
    command = [str(python), *_ISOLATED, "-m", "pip", "install", "--disable-pip-version-check", "--timeout", "90", requirement]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        detail = "\n".join(result.stderr.splitlines()[-12:])
        raise LauncherError(code="DEPENDENCY_INSTALL_FAILED", message=f"安装 hscredit 失败，退出码 {result.returncode}。{detail}")


def _install(directory, requirement):
    if not (directory / "pyvenv.cfg").is_file() or not _venv_python(directory).is_file():
        venv.EnvBuilder(with_pip=True).create(directory)
    python = _venv_python(directory)
    _run_install(python, requirement)
    return python


def _cached(directory, expected):
    python = _venv_python(directory)
    if not python.is_file() or not (directory / "pyvenv.cfg").is_file():
        return None
    try:
        marker = json.loads((directory / ".hscredit-runtime.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return python if marker == expected else None


def ensure_isolated(source, extras, *, reuse=True, install_missing=True, cache_root=None, install=_install):
    """隔离环境与源提交、归档哈希、Python 版本和依赖组绑定。基础请求可复用预建的增强环境。"""
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    root = Path(cache_root) if cache_root else _cache_root()
    groups = tuple(sorted(set(extras)))
    key = environment_key(source, groups, version)
    if reuse:
        # 复用模型制品时无法在反序列化前获知其训练算法，优先用已有的完整模型环境。
        for candidate in dict.fromkeys((("boost", "tune"), ("boost",), ("tune",), groups)):
            if set(groups).issubset(candidate):
                path = root / environment_key(source, candidate, version)
                python = _cached(path, {"source": source, "extras": list(candidate), "python": version})
                if python:
                    return python
    if not install_missing:
        raise LauncherError(code="DEPENDENCY_MISSING", message="没有可复用的隔离环境，且 install_missing=false 禁止安装", field="environment.install_missing")
    root.mkdir(parents=True, exist_ok=True)
    directory = root / key if reuse else Path(tempfile.mkdtemp(prefix=f"{key}-", dir=root))
    expected = {"source": source, "extras": list(groups), "python": version}
    with _install_lock(root / f"{directory.name}.lock"):
        if reuse:
            cached = _cached(directory, expected)
            if cached:
                return cached
        python = install(directory, _requirement(source, groups))
        marker = directory / ".hscredit-runtime.json"
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps(expected, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(marker)
        return python


def _ensure_current(config, request):
    command = [sys.executable, "-c", "import hscredit.skills_runtime"]
    if subprocess.run(command, capture_output=True).returncode:
        if request.get("environment", {}).get("install_missing") is not True:
            raise LauncherError(code="DEPENDENCY_MISSING", message="当前环境缺少 hscredit，请使用默认隔离环境或显式允许安装", field="environment.install_missing")
        _run_install(sys.executable, _requirement(_source(config), _extras(request)))
    return Path(sys.executable).absolute()


def run_in_environment(python, skill, request_path, *, debug=False, isolated=True):
    # 保留虚拟环境解释器的符号链接路径及调用方的工作目录。-I 排除 cwd、用户包和 PYTHONPATH。
    command = [str(Path(python).absolute())]
    if isolated:
        command.extend(_ISOLATED)
    command.extend(["-m", "hscredit.skills_runtime", "--skill", skill, "--request", str(Path(request_path).resolve())])
    if debug:
        command.append("--debug")
    return subprocess.run(command, env={"MPLBACKEND": "Agg", **os.environ}).returncode


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.prepare == bool(args.request) or (not args.prepare and (args.tune or args.boost)):
        parser.error("请提供请求文件或使用 --prepare [--tune] [--boost]")
    try:
        config = json.loads((Path(__file__).resolve().parents[1] / "runtime.json").read_text(encoding="utf-8"))
        if args.prepare:
            groups = [key for key in ("boost", "tune") if getattr(args, key)]
            python = ensure_isolated(_source(config), groups)
            check = "from hscredit.skills_runtime.registry import ensure_default_operations; ensure_default_operations().list_skills()"
            if args.tune:
                check += "; import optuna"
            if args.boost:
                check += "; import xgboost, lightgbm, catboost, ngboost"
            if subprocess.run([str(python), *_ISOLATED, "-c", check]).returncode:
                raise LauncherError(code="DEPENDENCY_INSTALL_FAILED", message="技能运行时或所选扩展未通过导入检查")
            print(json.dumps({"status": "success", "python": str(python), "commit": config["hscredit"]["ref"], "extras": groups}, ensure_ascii=False))
            return 0
        path = Path(args.request).expanduser().resolve()
        request = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(request, dict) or not isinstance(request.get("environment", {}), dict):
            raise LauncherError(code="SCHEMA_INVALID", message="请求和 environment 必须是 JSON 对象")
        env = request.get("environment", {})
        mode = env.get("mode", "isolated")
        if any(not isinstance(env[key], bool) for key in ("install_missing", "reuse") if key in env):
            raise LauncherError(code="SCHEMA_INVALID", message="install_missing 和 reuse 只能是布尔值")
        if _contains_object_ref(request.get("inputs", {})):
            raise LauncherError(code="OBJECT_REF_REQUIRES_CURRENT_ENV", message="命令行不能传递进程内对象，请在同一个 Python 进程调用 execute_skill", field="inputs")
        if mode == "isolated":
            python = ensure_isolated(_source(config), _extras(request), reuse=env.get("reuse", True), install_missing=env.get("install_missing", True))
        elif mode == "current":
            python = _ensure_current(config, request)
        else:
            raise LauncherError(code="SCHEMA_INVALID", message=f"不支持的环境模式“{mode}”", field="environment.mode")
        return run_in_environment(python, config["skill"], path, debug=args.debug, isolated=mode == "isolated")
    except LauncherError as exc:
        error = {"code": exc.code, "message": str(exc)}
        if exc.field:
            error["field"] = exc.field
    except (OSError, KeyError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        error = {"code": "SCHEMA_INVALID", "message": f"技能配置、请求或环境准备失败：{exc}"}
    print(json.dumps({"status": "error", "error": error}, ensure_ascii=False))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
