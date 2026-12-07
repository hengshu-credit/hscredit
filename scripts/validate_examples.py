"""可重复执行 Notebook 示例；仅显式匹配 .py 时兼容旧脚本。"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import closing
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, CellTimeoutError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXAMPLES_DIR = PROJECT_ROOT / "examples"
EXAMPLE_SUFFIXES = {".ipynb", ".py"}
EXCLUDED_EXAMPLE_DIRS = {
    ".ipynb_checkpoints",
    "__pycache__",
    "model_report",
    "model_report_demo",
    "tree_viz_output",
}
# 根目录的本地试验本和外部业务参考稿不属于发布示例。
EXCLUDED_EXAMPLE_FILES = {"test.ipynb", "建模参考代码.ipynb"}


@dataclass
class ExampleResult:
    """单个示例的执行结果。"""

    path: Path
    success: bool
    error: Optional[str] = None
    output: str = ""
    duration: float = 0.0


def discover_examples(examples_dir: Path, include_python: bool = False) -> list[Path]:
    """默认只发现 Notebook，避免把辅助 Python 模块当作演示运行。"""
    suffixes = EXAMPLE_SUFFIXES if include_python else {".ipynb"}
    return sorted(
        (
            path
            for path in examples_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in suffixes
            and path.relative_to(examples_dir).as_posix() not in EXCLUDED_EXAMPLE_FILES
            and not EXCLUDED_EXAMPLE_DIRS.intersection(path.relative_to(examples_dir).parts[:-1])
        ),
        key=lambda path: path.relative_to(examples_dir).as_posix(),
    )


def _notebook_output(notebook: nbformat.NotebookNode) -> str:
    """收集 notebook 已执行单元格的文本输出。"""
    outputs: list[str] = []
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            if output.output_type == "stream":
                outputs.append(output.get("text", ""))
    return "".join(outputs)


def _notebook_error(notebook: nbformat.NotebookNode, exception: Exception) -> str:
    """返回包含失败单元格编号的 notebook 错误说明。"""
    for index, cell in enumerate(notebook.cells, start=1):
        for output in cell.get("outputs", []):
            if output.output_type == "error":
                return "单元格 {} 执行失败: {}: {}".format(
                    index,
                    output.get("ename", type(exception).__name__),
                    output.get("evalue", str(exception)),
                )
    return "notebook 执行失败: {}".format(exception)


def _derive_examples_dir(path: Path) -> Path:
    """从嵌套示例路径推导其 examples 根目录。"""
    for parent in path.parents:
        if parent.name == "examples":
            return parent
    return path.parent


def execute_notebook(path: Path, timeout: Optional[int], examples_dir: Optional[Path] = None, *, kernel_name: Optional[str] = None) -> ExampleResult:
    """在 examples 根目录隔离执行 notebook，且不写回源文件。"""
    started_at = time.monotonic()
    notebook: Optional[nbformat.NotebookNode] = None
    working_dir = examples_dir if examples_dir is not None else _derive_examples_dir(path)
    try:
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(
            notebook,
            timeout=timeout,
            resources={"metadata": {"path": str(working_dir)}},
            kernel_name=kernel_name or "",
        )
        if sys.platform == "win32":
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                # pyzmq 通过 add_reader 接收内核消息。只为本次同步执行创建 selector，
                # 避免修改宿主事件循环策略，也兼容尚无 asyncio.Runner 的 Python 3.9。
                with closing(asyncio.SelectorEventLoop()) as loop:
                    try:
                        loop.run_until_complete(client.async_execute())
                    finally:
                        loop.run_until_complete(loop.shutdown_asyncgens())
                        loop.run_until_complete(loop.shutdown_default_executor())
            else:
                client.execute()
        else:
            client.execute()
    except CellTimeoutError as exception:
        return ExampleResult(
            path=path,
            success=False,
            error="Notebook 执行超时: {}".format(exception),
            output=_notebook_output(notebook),
            duration=time.monotonic() - started_at,
        )
    except CellExecutionError as exception:
        return ExampleResult(
            path=path,
            success=False,
            error=_notebook_error(notebook, exception),
            output=_notebook_output(notebook),
            duration=time.monotonic() - started_at,
        )
    except Exception as exception:
        return ExampleResult(
            path=path,
            success=False,
            error="Notebook 执行失败: {}".format(exception),
            output=_notebook_output(notebook) if notebook is not None else "",
            duration=time.monotonic() - started_at,
        )
    return ExampleResult(
        path=path,
        success=True,
        output=_notebook_output(notebook),
        duration=time.monotonic() - started_at,
    )


def _text_output(value: object) -> str:
    """将 subprocess 输出统一为文本。"""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def execute_python(path: Path, timeout: Optional[int]) -> ExampleResult:
    """在脚本所在目录隔离执行 Python 示例。"""
    started_at = time.monotonic()
    script_path = path.resolve()
    # 强制子进程使用 UTF-8 标准流编码，避免在 Windows 默认 GBK 环境下
    # 中文输出与父进程解码编码不一致而产生乱码
    child_env = dict(os.environ)
    child_env["PYTHONIOENCODING"] = "utf-8"
    try:
        completed = subprocess.run(
            [sys.executable, "-X", "utf8", str(script_path)],
            cwd=script_path.parent,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=child_env,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exception:
        output = _text_output(exception.stdout)
        error_output = _text_output(exception.stderr)
        return ExampleResult(
            path=path,
            success=False,
            error="Python 示例执行超时（{} 秒）{}".format(
                timeout,
                ":\n" + error_output if error_output else "",
            ),
            output=output,
            duration=time.monotonic() - started_at,
        )

    output = completed.stdout
    if completed.returncode == 0:
        return ExampleResult(
            path=path,
            success=True,
            output=output,
            duration=time.monotonic() - started_at,
        )
    return ExampleResult(
        path=path,
        success=False,
        error="Python 示例退出码 {}:\n{}".format(completed.returncode, completed.stderr),
        output=output,
        duration=time.monotonic() - started_at,
    )


def _filter_examples(paths: Iterable[Path], pattern: str) -> list[Path]:
    """按 glob 模式过滤已发现的示例。"""
    return [path for path in paths if path.match(pattern)]


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="执行 HSCredit 示例并汇总结果")
    parser.add_argument("--pattern", default="*", help="要执行的示例 glob 模式")
    parser.add_argument("--kernel", help="指定已注册的 Jupyter 内核名，默认使用 Notebook 自身的内核配置")
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--timeout", type=int, default=300, help="每个 Notebook 单元格或 Python 脚本的超时时间（秒）")
    limits.add_argument("--no-timeout", dest="timeout", action="store_const", const=None, help="等待长时间运行的单元格或脚本完成")
    parser.add_argument("--fail-fast", action="store_true", help="首个失败后停止执行")
    parser.add_argument("--examples-dir", type=Path, default=DEFAULT_EXAMPLES_DIR, help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.timeout is not None and arguments.timeout <= 0:
        parser.error("--timeout 必须为正整数")
    return arguments


def main(argv: Optional[Sequence[str]] = None) -> int:
    """运行示例执行器命令行入口，并返回进程退出码。"""
    arguments = _parse_args(argv)
    examples_dir = arguments.examples_dir
    if not examples_dir.is_dir():
        print("示例目录不存在: {}".format(examples_dir))
        return 2

    paths = _filter_examples(discover_examples(examples_dir, include_python=arguments.pattern.endswith(".py")), arguments.pattern)
    if not paths:
        print("未找到匹配的示例: {}".format(arguments.pattern))
        return 0

    results: list[ExampleResult] = []
    for path in paths:
        print("执行: {}".format(path.relative_to(examples_dir)))
        if path.suffix.lower() == ".ipynb":
            result = execute_notebook(path, arguments.timeout, examples_dir, kernel_name=arguments.kernel)
        else:
            result = execute_python(path, arguments.timeout)
        results.append(result)

        if result.success:
            print("  成功 ({:.1f} 秒)".format(result.duration))
        else:
            print("  失败: {}".format(result.error))
            if arguments.fail_fast:
                break

    failures = [result for result in results if not result.success]
    print("共执行 {} 个示例，成功 {} 个，失败 {} 个".format(len(results), len(results) - len(failures), len(failures)))
    if failures:
        print("失败示例汇总:")
        for result in failures:
            print("- {}: {}".format(result.path.relative_to(examples_dir), result.error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
