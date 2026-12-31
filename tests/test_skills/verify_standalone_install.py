"""手动验收仓库外安装的 HSCredit 写作资料和八个 Python 技能。

运行示例（在仓库根目录执行，安装目录及空输出目录均位于仓库外）：

    python tests/test_skills/verify_standalone_install.py --skills-root D:/skills --xlsx examples/hscredit_yyp.xlsx --output D:/验收结果 --python D:/clean/Scripts/python.exe

运行本脚本的 Python 需要 pandas、openpyxl 和 Pillow。可选 --python 指向未安装
hscredit 的启动解释器，省略时复用当前解释器。每次调用均由独立安装目录中的
scripts/run.py 启动默认隔离环境。输出目录保留请求、回执、模型及含逐行数据的工作簿。
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from PIL import Image

SKILLS = ("hscredit", "hsbin", "hsselect", "hsmodel", "hsrule", "hsviz", "hsreport", "hsexcel")
FEATURES = ["衡枢鉴真分老客版", "近六个月非银多头机构数", "青云24"]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def file_input(path, **options):
    return {"kind": "file", "path": str(path), **options}


def artifact(receipt, kind, filename=None):
    matches = [Path(item["path"]) for item in receipt["artifacts"] if item["type"] == kind]
    if filename:
        matches = [path for path in matches if path.name == filename]
    require(len(matches) == 1, f"{receipt['operation']} 的 {kind} 制品数量不符合预期")
    return matches[0]


def trusted(receipt, filename=None):
    """仅复用当前验收刚生成且通过清单校验的制品，不接收外部模型路径。"""
    path = artifact(receipt, "hscredit-artifact", filename)
    return file_input(path, trusted=True, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def check_manifest(receipt, directory, name):
    manifest = Path(receipt["manifest"]).resolve(strict=True)
    require(manifest == directory / f"{name}.manifest.json", f"{name} 的制品清单目录错误")
    contents = read_json(manifest)
    require(contents["状态"] == "完成" and contents["协议版本"] == 1, f"{name} 未完成发布")
    version = Path(contents["版本目录"]).resolve(strict=True)
    require(version.parent == directory, f"{name} 的版本目录越界")
    entries = contents["制品"]
    require(entries and [(i["type"], i["path"]) for i in entries] == [(i["type"], i["path"]) for i in receipt["artifacts"]], f"{name} 的回执和清单不一致")
    for item in entries:
        path = Path(item["path"]).resolve(strict=True)
        require(version in path.parents and path.stat().st_size == item["bytes"] > 0, f"{name} 的文件路径或大小错误")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], f"{path.name} 的 SHA256 不一致")


def make_runner(root, output, python, results):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1", MPLBACKEND="Agg")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    def invoke(*arguments):
        return subprocess.run(
            [python or sys.executable, *arguments],
            cwd=output,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=1800,
            check=False,
        )

    if python:
        probe = invoke("-c", "import importlib.util; print(importlib.util.find_spec('hscredit') is None)")
        require(probe.returncode == 0 and probe.stdout.strip() == "True", "--python 必须指向可以运行且没有安装 hscredit 的解释器")

    def run(skill, name, operation, inputs=None, **parameters):
        request = {
            "version": "1",
            "operation": operation,
            "inputs": inputs or {},
            "parameters": parameters,
            "output": {"directory": str(output), "name": name, "overwrite": False},
        }
        request_path = output / f"{name}.request.json"
        write_json(request_path, request)
        print(f"正在验收 {skill} / {name}", flush=True)
        result = invoke(str(root / skill / "scripts/run.py"), str(request_path))
        if result.returncode:
            raise RuntimeError(f"{name} 启动失败，退出码 {result.returncode}\n{result.stdout[-1000:]}\n{result.stderr[-1000:]}")
        # 训练器可能在回执之前或之后输出日志，只取最后一条带状态的 JSON 信封。
        for line in reversed(result.stdout.splitlines()):
            try:
                receipt = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(receipt, dict) and "status" in receipt:
                break
        else:
            raise RuntimeError(f"{name} 没有返回可解析的 JSON 回执")
        write_json(output / f"{name}.receipt.json", receipt)
        require(receipt["status"] == "success" and receipt["operation"] == operation, f"{name} 操作回执错误")
        require(receipt["environment"]["mode"] == "isolated", f"{name} 未使用默认隔离环境")
        if skill != "hscredit":
            check_manifest(receipt, output, name)
        results.append({"技能": skill, "操作": operation, "验证项": name, "环境": receipt["environment"], "制品数": len(receipt["artifacts"])})
        return receipt

    return run


def read_column(receipt, column):
    with closing(load_workbook(artifact(receipt, "excel"), read_only=True, data_only=True)) as book:
        rows = iter(book.active.values)
        header = next((row for row in rows if column in row), None)
        require(header is not None, f"{receipt['operation']} 缺少列“{column}”")
        index = header.index(column)
        return [row[index] for row in rows]


def verify_analysis(run, root, xlsx, frame):
    inventory = run("hscredit", "技能清单", "capabilities")["summary"]["skills"]
    require(set(inventory) == set(SKILLS), "能力清单未覆盖八个 Python 技能")
    for skill in SKILLS:
        schema = read_json(root / skill / "schemas/request.schema.json")
        operation = schema["properties"]["operation"]
        require(set(inventory[skill]) == set(operation.get("enum", [operation.get("const")])), f"{skill} 的已安装协议与运行时不一致")

    supervised = {"data": file_input(xlsx, columns=[*FEATURES, "FPD"])}
    score = FEATURES[0]
    bins = run("hsbin", "多字段分箱", "feature_bin_stats", supervised, features=FEATURES, target="FPD", method="quantile", max_n_bins=5, return_rules=True, return_binner=True, n_jobs=1)
    rules = read_json(artifact(bins, "json"))
    binners = bins["summary"]["binners"]
    require(set(rules) == set(binners) == set(FEATURES), "分箱规则或分箱器缺少字段")
    for filename in binners.values():
        artifact(bins, "hscredit-artifact", filename)
    inputs = {**supervised, "binner": trusted(bins, binners[score])}
    reused = run("hsbin", "分箱器复用", "feature_bin_stats", inputs, feature=score, target="FPD", method="custom", return_rules=True, n_jobs=1)
    require(read_json(artifact(reused, "json")) == {score: rules[score]}, "复用分箱器后规则不一致")
    require(sum(read_column(reused, "样本总数")) == len(frame), "分箱样本合计不一致")
    require(sum(read_column(reused, "坏样本数")) == int(frame["FPD"].sum()), "分箱坏样本合计不一致")

    candidates = [*FEATURES, "中智小牛分C3"]
    no_label = {"data": file_input(xlsx, columns=candidates)}
    nulls = run("hsselect", "无标签筛选", "selector_fit", no_label, selector="NullSelector", selector_params={"threshold": 0.5, "n_jobs": 1})
    expected = [field for field in candidates if frame[field].isna().mean() < 0.5]
    require(nulls["summary"]["selected"] == expected, "缺失率筛选与原始列不一致")
    require(read_json(artifact(nulls, "json"))["筛选明细"], "无标签筛选未生成筛选明细")
    overdue = run(
        "hsselect",
        "逾期筛选",
        "selector_fit",
        {"data": file_input(xlsx, columns=[*FEATURES, "MOB1", "FPD"])},
        selector="IVSelector",
        selector_params={"threshold": 0, "target_rm": False, "n_jobs": 1},
        overdue=["MOB1"],
        dpds=[7],
    )
    labels = frame["MOB1"].dropna().gt(7).astype(int).tolist()
    require(set(overdue["summary"]["selected"]).issubset(FEATURES), "筛选结果包含贷后标签")
    require(read_column(overdue, overdue["summary"]["target_names"][0]) == labels, "MOB1 > 7 的逐行标签不一致")

    model = run("hsmodel", "模型训练", "model_fit", supervised, model="LogisticRegression", target="FPD", features=FEATURES, model_params={"max_iter": 300}, n_jobs=1)
    inputs = {"data": file_input(xlsx, columns=FEATURES), "model": trusted(model)}
    predicted = run("hsmodel", "模型复用预测", "model_predict", inputs, method="predict_proba")
    first = read_column(model, "坏样本概率")
    second = read_column(predicted, "坏样本概率")
    require(len(first) == len(frame) and first == second and all(0 <= n <= 1 for n in first), "复用已训练模型后的逐行预测与训练回执不一致")

    tuned = run("hsmodel", "逻辑回归调参", "model_tune", supervised, model_type="lr", features=FEATURES, target="FPD", metric="auc", n_trials=2, random_state=42, n_jobs=1)
    require(tuned["summary"]["trials"] == 2 and len([item for item in tuned["artifacts"] if item["type"] == "hscredit-artifact"]) == 2, "调参历史或调参器与最佳模型制品缺失")

    definitions = [{"name": "高风险分", "expr": f"{score} >= 0.08"}, {"name": "多头", "expr": f"{FEATURES[1]} > 65"}]
    rule_report = run("hsrule", "规则分析", "rule_report", supervised, rules=definitions, target="FPD")
    with closing(load_workbook(artifact(rule_report, "excel"), read_only=True, data_only=True)) as book:
        require(book.sheetnames == ["高风险分", "多头"], "规则工作表不完整")
        for sheet, mask in zip(book, [frame[score] >= 0.08, frame[FEATURES[1]] > 65]):
            require(0 < mask.sum() < len(frame), "验收规则应同时覆盖命中和未命中样本")
            rows = iter(sheet.values)
            header = next(row for row in rows if "样本总数" in row)
            hit = next(row for row in rows if "命中" in row)
            require(hit[header.index("样本总数")] == mask.sum(), f"{sheet.title} 命中总数与原始行不一致")
            require(hit[header.index("坏样本数")] == frame.loc[mask, "FPD"].sum(), f"{sheet.title} 命中坏样本数不一致")

    roc = run("hsviz", "评分ROC", "plot", supervised, plot="roc_plot", kwargs={"y_true": "FPD", "y_score": score, "score_direction": "higher_risk", "dpi": 90})
    image = artifact(roc, "image")
    with Image.open(image) as chart:
        require(chart.format == "PNG" and min(chart.size) > 200 and chart.convert("RGB").getcolors(16) is None, "ROC 图片为空或格式错误")

    report = run(
        "hsreport",
        "多标签报告",
        "auto_feature_analysis",
        {"data": file_input(xlsx, columns=[*FEATURES, "MOB1"])},
        features=FEATURES,
        overdue=["MOB1"],
        dpds=[7, 3, 0],
        return_result=True,
        mode="strict",
        n_jobs=1,
        show_progress=False,
        pictures=[],
        bin_params={"method": "quantile"},
    )
    summary = report["summary"]
    require(summary["complete"] and summary["sections"]["rows"] > 0, "严格模式下报告章节未全部完成")
    require(summary["label_combinations"] == [{"overdue": "MOB1", "dpd": n} for n in (7, 3, 0)], "报告标签组合不一致")
    require({row["特征名"] for row in summary["feature_summary"]["preview"]} == set(FEATURES), "变量综合统计缺少特征")
    with closing(load_workbook(artifact(report, "excel"), read_only=True)) as book:
        require(book.sheetnames == summary["sheets"], "报告工作表与回执不一致")
    return image


def verify_workbook(run, frame, image, output):
    inputs = {}
    tables = {
        "目录": pd.DataFrame({"样本数": [len(frame)], "坏样本率": [frame["FPD"].mean()]}),
        "字段": pd.DataFrame({"字段": frame.columns, "缺失数": frame.isna().sum().to_numpy()}),
        "客群": frame.groupby("商品类别", dropna=False).size().reset_index(name="样本数"),
    }
    for name, table in tables.items():
        path = output / f"{name}.csv"
        table.to_csv(path, index=False, encoding="utf-8")
        inputs[name] = file_input(path)
    blocks = [
        {"input": "目录", "sheet_name": "总览", "title": "数据概况", "options": {"percent_cols": ["坏样本率"], "freeze_panes": "C5"}},
        {"input": "字段", "sheet_name": "字段明细", "title": "字段统计", "options": {"freeze_panes": "B5"}},
        {"input": "客群", "sheet_name": "总览", "title": "分类汇总", "options": {"figures": [str(image)]}},
    ]
    result = run("hsexcel", "综合工作簿", "workbook", inputs, blocks=blocks, index=False, decimal=None, auto_width=True)
    with closing(load_workbook(artifact(result, "excel"), data_only=True)) as book:
        require(book.sheetnames == result["summary"]["sheets"] == ["总览", "字段明细"], "混排工作表顺序不一致")
        overview, fields = book.worksheets
        require(overview.freeze_panes == "C5" and fields.freeze_panes == "B5", "工作表的独立冻结位置不正确")
        require(overview["B5"].value == len(frame) and overview["B7"].value == "分类汇总", "同页表块有覆盖或位置错误")
        rate = overview["C5"]
        require("%" in rate.number_format and abs(rate.value - frame["FPD"].mean()) < 1e-12, "坏样本率或百分比格式错误")
        require(len(overview._images) == 1, "总览未嵌入已生成的 ROC 图")
        counts = [cell.value for cell in overview["C"][7:] if isinstance(cell.value, int)]
        require(counts == tables["客群"]["样本数"].tolist(), "汇总表与原始分组不一致")
        require([c.value for c in fields["B"][4:]] == list(frame.columns), "字段清单与输入表不一致")


def verify_general_excel(run):
    """无数据集的普通台账也必须能通过已安装的技能创建、补写并另存。"""
    table = {"kind": "table", "columns": ["订单号", "品名", "数量", "单价", "金额"], "rows": [["0001", "笔记本", 10, 8.5, 85], ["0002", "文件夹", 5, 6, 30]]}
    original = run("hsexcel", "采购清单", "workbook", {"采购": table}, title="办公用品采购", freeze_panes="C5", custom_cols=["金额", "单价"], custom_format="#,##0.00")
    require(original["summary"]["theme_color"] == "#2639E9", "普通表默认主题色不符")
    path = artifact(original, "excel")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    extra = {"kind": "table", "columns": ["订单号", "进度", "备注"], "rows": [["0001", 1, "已签收"], ["0002", 0.6, "分批到货"]]}
    updated = run(
        "hsexcel",
        "采购清单与进度",
        "workbook",
        {"原件": file_input(path), "交付": extra},
        template="原件",
        theme_color="#D4145A",
        blocks=[{"input": "交付", "sheet_name": "交付进度", "title": "交付进度", "options": {"percent_cols": ["进度"]}}],
        cells=[
            {"sheet_name": "采购", "cell": "C6", "value": "蓝色文件夹"},
            {"sheet_name": "采购", "cell": "E7", "value": "合计"},
            {"sheet_name": "采购", "cell": "F7", "formula": "=SUM(F5:F6)"},
        ],
    )
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "另存修改了原文件")
    require(updated["summary"]["theme_color"] == "#D4145A", "新表主题色回执不符")
    with closing(load_workbook(artifact(updated, "excel"))) as book:
        require(book.sheetnames == ["采购", "交付进度"], "模板工作表顺序错误")
        order, delivery = book.worksheets
        require(order["B4"].fill.fgColor.rgb[-6:] == "2639E9" and delivery["B4"].fill.fgColor.rgb[-6:] == "D4145A", "原表或新增表实际主题色错误")
        require(order["B5"].value == "0001" and order["C6"].value == "蓝色文件夹" and order.freeze_panes == "C5", "补写未保留编号或冻结位置")
        require(order["F7"].data_type == "f" and order["F7"].value == "=SUM(F5:F6)", "指定公式不符")
        require(delivery["C6"].value == 0.6 and "%" in delivery["C6"].number_format, "交付进度百分比格式错误")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skills-root", type=Path, required=True, help="包含九个独立技能目录的安装根目录")
    parser.add_argument("--xlsx", type=Path, required=True, help="真实样本 hscredit_yyp.xlsx")
    parser.add_argument("--output", type=Path, required=True, help="仓库外的空目录，尚未创建时自动创建")
    parser.add_argument("--python", type=Path, help="未安装 hscredit 的启动器 Python 路径")
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[2]
    root, xlsx, output = (path.expanduser().resolve() for path in (args.skills_root, args.xlsx, args.output))
    require(not output.is_relative_to(repository) and not root.is_relative_to(repository), "技能及验收结果必须位于仓库外")
    for name in ("SKILL.md", "agents/openai.yaml", "references/operations.md", "scripts/check_references.py", "runtime.json"):
        file = (root / "hswriter" / name).resolve()
        require(file.is_file() and file.is_relative_to(root), f"写作资料缺失或越界：{name}")
        require(file.read_text(encoding="utf-8") == (repository / "skills/hswriter" / name).read_text(encoding="utf-8"), f"写作资料与发布版本不一致：{name}")
    for skill in SKILLS:
        launcher = (root / skill / "scripts/run.py").resolve()
        require(launcher.is_file() and launcher.is_relative_to(root), f"独立安装目录缺少 {skill} 启动器或启动器越界")
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), "验收结果目录必须为空")
    # 保留虚拟环境解释器的链接路径，不能 resolve 到系统 Python。
    python = str(args.python.expanduser().absolute()) if args.python else None
    results = []
    run = make_runner(root, output, python, results)
    frame = pd.read_excel(xlsx)
    image = verify_analysis(run, root, xlsx, frame)
    verify_workbook(run, frame, image, output)
    verify_general_excel(run)
    require({item["技能"] for item in results} == set(SKILLS), "未执行全部 Python 技能")
    report = {"完成时间": datetime.now().astimezone().isoformat(), "启动解释器": python or sys.executable, "样本数": len(frame), "字段数": len(frame.columns), "验证结果": results}
    write_json(output / "验收结果.json", report)
    print(f"hswriter 写作资料及 {len(SKILLS)} 个 Python 技能、{len(results)} 项独立调用验收通过，详见 {output / '验收结果.json'}")


if __name__ == "__main__":
    main()
