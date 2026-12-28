"""独立进程内执行平台计算、暂存结果，任务状态由调度器发布。"""

import os
import sys
import threading
import time

import psutil

from .job_output import preview_table, stage_previews
from .storage import Workspace, records, write_json


def _plot_font_settings():
    """在轻量任务进程中直接注册内置字体，无需安装系统字体或修改用户字体缓存。"""
    from matplotlib import font_manager
    from hscredit.core.viz.style import _detect_cjk_fonts
    from hscredit.utils.fonts import get_bundled_font_path

    path = str(get_bundled_font_path())
    try:
        font_manager.fontManager.addfont(path)
        family = font_manager.FontProperties(fname=path).get_name()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"无法加载内置绘图字体，尝试使用系统中文字体：{exc}", file=sys.stderr)
        family = None
    fonts = ([family] if family else []) + _detect_cjk_fonts() + ["DejaVu Sans"]
    return {"font.family": fonts, "font.sans-serif": fonts, "axes.unicode_minus": False}


def run(root, identifier):
    workspace = Workspace(root)
    metadata = workspace.get("jobs", identifier)
    config = metadata["config"]
    directory = workspace.path("jobs", identifier)

    execution = {}

    def log(message):
        if __name__ == "__main__":
            try:
                print(f"[{time.strftime('%H:%M:%S')}] {message}")
            except (OSError, ValueError):
                pass

    def progress(percent, message):
        log(f"{percent}%  {message}")
        try:
            write_json(directory / "progress.json", {"progress": percent, "message": message, **({"flow_execution": execution} if execution else {})})
        except OSError:
            # Windows 在读取进度文件的极短窗口内可能拒绝替换；下次进度更新重试。
            pass

    try:
        budget = os.environ.get("HSCREDIT_PLATFORM_CPU_BUDGET")
        progress(0, "正在初始化计算环境" + (f" · CPU 预算 {budget} 核" if budget else ""))
        from contextlib import ExitStack
        from hscredit.excel.writer import literal_strings
        from .execution import selected_columns

        with ExitStack() as stack:
            stack.enter_context(literal_strings())
            stack.enter_context(stage_previews(directory, log))
            if config["kind"] not in {"interaction", "explore"}:
                import matplotlib as mpl
                from hscredit.core.viz.utils import _threaded_agg_rendering

                # 探索和交互分析只生成表格及前端图表数据，无需配置绘图字体。
                stack.enter_context(mpl.rc_context(_plot_font_settings()))
                stack.enter_context(_threaded_agg_rendering())
            if config["kind"] == "flow":
                from .flow import run_flow

                result = run_flow(workspace, config, directory, progress, execution=execution)
            elif config["kind"] == "explore":
                from .exploration import explore_dataset

                progress(10, "正在计算数据探索结果")
                keys = ("feature", "other", "axis_options", "bins", "targets", "positive_labels", "freq", "group_time", "label_mode", "target", "target_order", "overdue", "dpds", "overdue_operator", "del_grey", "handle_missing_target", "psi_dataset", "library_params")
                axes = config.get("features") if config.get("workflow") else None
                eda = explore_dataset(workspace, config["dataset_id"], revision=config.get("dataset_revision"), axes=axes, group=config.get("group"), progress=progress, **{k: config[k] for k in keys if k in config})
                combined = eda.pop("interaction", None)
                result = {"artifacts": [], "tables": {"字段概况": eda["summary"]}, "exploration": eda}
                if combined is not None:
                    result["interaction"] = combined
            elif config["kind"] == "interaction":
                from .interactions import interactions

                progress(10, "正在读取交互分析字段")
                data = workspace.read_dataset(config["dataset_id"], config["dataset_revision"], columns=selected_columns(config) or None)
                kinds = {c["name"]: c["kind"] for c in workspace.dataset_version(config["dataset_id"], config["dataset_revision"], include_examples=False)["columns"]}
                progress(35, f"已读取 {len(data):,} 行，正在计算 {len(config['features'])} 个字段的分布与交互统计")
                result = {"artifacts": [], "interaction": interactions(data, config["features"], config["target"], config["bins"], config["freq"], kinds)}
                first = result["interaction"]["distributions"][0]
                preview_table(f"{first['feature']} / 分布", first["distribution"])
            elif config.get("workflow") and config["kind"] in {"strategy", "ruleset", "explain"}:
                from .workflows import strategy_workflow, ruleset_workflow
                from .experiments import sample_explanation

                result = {"strategy": strategy_workflow, "ruleset": ruleset_workflow, "explain": sample_explanation}[config["kind"]](workspace, config, directory, progress)
            elif config.get("workflow") and config["kind"] == "model":
                from .experiments import experiment

                result = experiment(workspace, config, directory, progress)
            else:
                from .analysis import strategy, third_party, train

                if config["kind"] == "third_party":
                    progress(3, f"正在读取数据快照，共 {len(config['features'])} 个分析字段")
                data = workspace.read_dataset(config["dataset_id"], config.get("dataset_revision"), columns=selected_columns(config) or None)
                result = {"strategy": strategy, "model": train, "third_party": third_party}[config["kind"]](data, config, directory, progress)
        if not any(file.endswith(".xlsx") for file in result["artifacts"]):
            from .job_reports import write_result_workbook

            progress(97, "正在生成 Excel 报告")
            report = write_result_workbook(directory, result)
            result["artifacts"].append(report.name)
        tables = f" · {len(result['tables'])} 张结果表" if result.get("tables") else ""
        progress(99, f"正在保存分析结果{tables} · {len(result['artifacts'])} 个产物")
        outcome = {"ok": True, "result": result}
    except Exception as exc:
        report = getattr(exc, "result", None)
        partial = {"tables": {"章节状态": records(report.status_table())}, "artifacts": [], "complete": False} if report is not None else None
        outcome = {"ok": False, "message": f"任务失败：{exc}", "result": partial}
    if execution:
        outcome["flow_execution"] = execution
    if "HSCREDIT_PLATFORM_PARENT_PID" in os.environ:
        from .jobs import stage_result

        outcome = stage_result(directory, outcome)
    write_json(directory / "outcome.json", outcome)


if __name__ == "__main__":
    # 仅调整独立工作进程，按行写入已有的 worker.log。
    sys.stdout.reconfigure(line_buffering=True)

    def watch_parent():
        # 不阻塞读取标准输入，避免 Windows 数值库加载期间的 CRT 锁冲突。
        pid = int(os.environ["HSCREDIT_PLATFORM_PARENT_PID"])
        created = float(os.environ["HSCREDIT_PLATFORM_PARENT_CREATED"])
        try:
            parent = psutil.Process(pid)
            while parent.is_running() and parent.create_time() == created and parent.status() != psutil.STATUS_ZOMBIE:
                time.sleep(0.5)
        except psutil.NoSuchProcess:
            pass
        for child in psutil.Process().children(recursive=True):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        os._exit(75)

    if "HSCREDIT_PLATFORM_PARENT_PID" in os.environ:
        threading.Thread(target=watch_parent, daemon=True).start()
    if "HSCREDIT_PLATFORM_CPU_BUDGET" in os.environ:
        from hscredit.utils.parallel import ParallelBudget, _ACTIVE_BUDGET

        _ACTIVE_BUDGET.set(ParallelBudget(int(os.environ["HSCREDIT_PLATFORM_CPU_BUDGET"]), 0))
    run(*sys.argv[1:])
