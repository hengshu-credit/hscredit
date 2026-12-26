"""在独立 Python 进程运行用户确认过的本机数据加工函数。"""

import ast
import inspect
import runpy
import sys
import traceback
from pathlib import Path


def main():
    root = Path.cwd()
    script = root / "transform.py"
    name, max_rows, max_columns = sys.argv[1:]
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    matches = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) != 1:
        raise ValueError(f"请在脚本顶层定义唯一的入口函数 def {name}(df)")
    function = runpy.run_path(str(script)).get(name)
    try:
        inspect.signature(function).bind(object())
    except (TypeError, ValueError):
        raise ValueError(f"方法「{name}」需要能用一个位置参数调用，例如 {name}(df)") from None

    import pandas as pd

    # 短生命周期的工作进程同步读取本地文件，退出时不再遗留预读任务。
    frame = pd.read_parquet(root / "input.parquet", engine="pyarrow", use_threads=False, pre_buffer=False)
    result = function(frame)
    if not isinstance(result, pd.DataFrame):
        raise ValueError(f"方法「{name}」需要返回 pandas.DataFrame，实际返回 {type(result).__name__}")
    if result.empty:
        raise ValueError("请返回非空数据集，至少保留一行和一个字段")
    if len(result) > int(max_rows) or len(result.columns) > int(max_columns):
        raise ValueError(f"加工结果不能超过 {max_rows} 行、{max_columns} 个字段")
    result.columns = result.columns.map(str)
    if not result.columns.is_unique or any(not col.strip() for col in result.columns):
        raise ValueError("加工结果字段名称必须非空且唯一")
    result.attrs.clear()
    result.to_parquet(root / "output.parquet", index=False)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        lines = [frame.lineno for frame in traceback.extract_tb(exc.__traceback__) if Path(frame.filename).name == "transform.py"]
        line = getattr(exc, "lineno", None) or (lines[-1] if lines else None)
        location = f"（第 {line} 行）" if line else ""
        detail = " ".join(str(exc)[:1200].splitlines())
        print(f"\nPython 加工失败{location}：{type(exc).__name__}：{detail}", file=sys.stderr, flush=True)
        sys.exit(1)
