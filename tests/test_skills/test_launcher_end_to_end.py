"""独立 Skill launcher 的文件型端到端测试。"""

import json
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd
from jsonschema import Draft202012Validator
from openpyxl import load_workbook

ROOT = Path(__file__).parents[2]
EXECUTION_MODE = os.environ.get("HSCREDIT_SKILL_TEST_ENV", "current")


def _run_launcher(skill, request_path):
    result = subprocess.run(
        [sys.executable, f"skills/{skill}/scripts/run.py", str(request_path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_hsexcel_documented_workbook_request(tmp_path):
    """直接执行操作参考中的多文件、多工作表请求。"""
    directory = ROOT / "skills" / "hsexcel"
    schema = json.loads((directory / "schemas/request.schema.json").read_text(encoding="utf-8"))
    manual = (directory / "references/operations.md").read_text(encoding="utf-8")
    request = json.loads(manual.split("```json", 1)[1].split("```", 1)[0])
    Draft202012Validator(schema).validate(request)
    assert request["environment"]["mode"] == "isolated"
    # 仓库单测与其余启动器用例共用执行模式，独立安装由 verify_standalone_install.py 另行实跑。
    request["environment"].update(mode=EXECUTION_MODE, install_missing=EXECUTION_MODE == "isolated")
    pd.DataFrame({"数据集": ["训练集"]}).to_csv(tmp_path / "目录.csv", index=False, encoding="utf-8")
    with pd.ExcelWriter(tmp_path / "分析结果.xlsx", engine="openpyxl") as writer:
        pd.DataFrame({"缺失率": [0.125]}).to_excel(writer, sheet_name="统计", index=False)
        pd.DataFrame({"字段": ["评分"]}).to_excel(writer, sheet_name="字段", index=False)
    for item in request["inputs"].values():
        item["path"] = str(tmp_path / item["path"])
    request["output"]["directory"] = str(tmp_path / "交付")
    path = tmp_path / "请求.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    result = _run_launcher("hsexcel", path)
    with closing(load_workbook(result["artifacts"][0]["path"])) as book:
        assert book.sheetnames == result["summary"]["sheets"] == ["总览", "字段明细"]
        assert book["总览"]["B5"].value == "训练集"
        assert book["总览"]["B10"].value == 0.125 and "%" in book["总览"]["B10"].number_format
        assert book["字段明细"]["B5"].value == "评分"


def test_hsbin_launcher_executes_a_file_request(tmp_path, credit_frame):
    """验证自包含 hsbin launcher 能从 CSV 交付真实 Excel。"""
    data_path = tmp_path / "credit.csv"
    credit_frame.to_csv(data_path, index=False, encoding="utf-8")
    request_path = tmp_path / "hsbin-request.json"
    request_path.write_text(
        json.dumps(
            {
                "version": "1",
                "operation": "feature_bin_stats",
                "inputs": {"data": {"kind": "file", "path": str(data_path)}},
                "parameters": {
                    "feature": "score",
                    "target": "target",
                    "method": "quantile",
                    "max_n_bins": 4,
                    "n_jobs": 1,
                },
                "output": {"directory": str(tmp_path), "name": "cli-bin-stats", "overwrite": False},
                "environment": {
                    "mode": EXECUTION_MODE,
                    "install_missing": EXECUTION_MODE == "isolated",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    response = _run_launcher("hsbin", request_path)

    assert response["status"] == "success"
    assert Path(response["artifacts"][0]["path"]).is_file()


def test_hsreport_launcher_executes_a_file_request(tmp_path, credit_frame):
    """验证自包含 hsreport launcher 能从 CSV 交付真实报告。"""
    data_path = tmp_path / "credit.csv"
    credit_frame.to_csv(data_path, index=False, encoding="utf-8")
    request_path = tmp_path / "hsreport-request.json"
    request_path.write_text(
        json.dumps(
            {
                "version": "1",
                "operation": "auto_feature_analysis",
                "inputs": {"data": {"kind": "file", "path": str(data_path)}},
                "parameters": {
                    "features": ["score"],
                    "target": "target",
                    "pictures": [],
                    "n_jobs": 1,
                },
                "output": {"directory": str(tmp_path), "name": "cli-feature-report", "overwrite": False},
                "environment": {
                    "mode": EXECUTION_MODE,
                    "install_missing": EXECUTION_MODE == "isolated",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    response = _run_launcher("hsreport", request_path)

    assert response["status"] == "success"
    assert Path(response["artifacts"][0]["path"]).is_file()
