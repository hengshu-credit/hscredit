"""Skill 目录、Schema 和仓库安装器测试。"""

import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).parents[2]
RUNTIME = ("hscredit", "hsbin", "hsreport", "hsmodel", "hsrule", "hsselect", "hsviz", "hsexcel")
IMPLEMENTED = (*RUNTIME, "hswriter")


def _install(target, *args):
    return subprocess.run(
        [sys.executable, "skills/install.py", *args, "--target-dir", str(target)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_repository_installer_installs_only_the_requested_skill(tmp_path):
    """防止部分安装夹带用户未选择的 Skill。"""
    result = _install(tmp_path, "--skills", "hsbin")

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "hsbin" / "SKILL.md").is_file()
    assert not (tmp_path / "hsreport").exists()


def test_repository_installer_suite_installs_only_implemented_skills(tmp_path):
    """整套安装应覆盖当前所有已实现 Skill。"""
    result = _install(tmp_path, "--suite", "hscredit")

    assert result.returncode == 0, result.stderr
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(IMPLEMENTED)


def test_repository_installer_preserves_an_existing_directory(tmp_path):
    """防止重复安装覆盖用户已经修改的 Skill。"""
    destination = tmp_path / "hsbin"
    destination.mkdir()
    marker = destination / "user.txt"
    marker.write_text("keep", encoding="utf-8")

    result = _install(tmp_path, "--skills", "hsbin")

    assert result.returncode != 0
    assert "已存在" in f"{result.stdout}\n{result.stderr}"
    assert marker.read_text(encoding="utf-8") == "keep"


def test_upgrade_backs_up_only_existing_selected_skills_outside_scan_root(tmp_path):
    target = tmp_path / "skills"
    assert _install(target, "--skills", "hsbin", "hsreport").returncode == 0
    (target / "hsbin" / "SKILL.md").write_text("旧版说明", encoding="utf-8")
    (target / "hsbin" / "本地修改.txt").write_text("保留我的笔记", encoding="utf-8")
    (target / "hsreport" / "SKILL.md").write_text("未选中的技能", encoding="utf-8")
    result = _install(target, "--skills", "hsbin", "hsexcel", "--upgrade")
    assert result.returncode == 0, result.stderr
    assert sorted(item.name for item in target.iterdir()) == ["hsbin", "hsexcel", "hsreport"]
    assert (target / "hsbin" / "SKILL.md").read_bytes() == (ROOT / "skills/hsbin/SKILL.md").read_bytes()
    assert (target / "hsreport" / "SKILL.md").read_text(encoding="utf-8") == "未选中的技能"
    (backup,) = (tmp_path / "skill-backups").iterdir()
    assert str(backup) in result.stdout
    assert [item.name for item in backup.iterdir()] == ["hsbin"]
    assert (backup / "hsbin" / "SKILL.md").read_text(encoding="utf-8") == "旧版说明"
    assert (backup / "hsbin" / "本地修改.txt").read_text(encoding="utf-8") == "保留我的笔记"
    assert _install(target, "--skills", "hsbin", "--upgrade").returncode == 0
    assert len(list(backup.parent.iterdir())) == 2
    assert (backup / "hsbin" / "本地修改.txt").read_text(encoding="utf-8") == "保留我的笔记"


def test_upgrade_refuses_unrelated_directories_before_any_changes(tmp_path):
    target = tmp_path / "skills"
    unrelated = target / "hscredit"
    unrelated.mkdir(parents=True)
    (unrelated / "SKILL.md").write_text("其他内容", encoding="utf-8")
    assert _install(target, "--skills", "hsbin", "hscredit", "--upgrade").returncode != 0
    assert not (target / "hsbin").exists()
    assert (unrelated / "SKILL.md").read_text(encoding="utf-8") == "其他内容"


def test_upgrade_suite_in_temporary_codex_home_preserves_legacy_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    target = tmp_path / "skills"
    assert _install(target, "--skills", "hsbin", "hsreport").returncode == 0
    for name in ("hsbin", "hsreport"):
        path = target / name / "runtime.json"
        runtime = json.loads(path.read_text(encoding="utf-8"))
        runtime["hscredit"]["ref"] = "main"
        runtime["extras"] = ["skills"]
        path.write_text(json.dumps(runtime), encoding="utf-8")
    result = subprocess.run([sys.executable, "skills/install.py", "--suite", "hscredit", "--upgrade"], cwd=ROOT, capture_output=True)
    assert result.returncode == 0, result.stderr
    (backup,) = (tmp_path / "skill-backups").iterdir()
    assert sorted(item.name for item in backup.iterdir()) == ["hsbin", "hsreport"]
    for name in ("hsbin", "hsreport"):
        assert json.loads((backup / name / "runtime.json").read_text(encoding="utf-8"))["hscredit"]["ref"] == "main"
    for name in IMPLEMENTED:
        assert (target / name / "runtime.json").read_bytes() == (ROOT / "skills" / name / "runtime.json").read_bytes()


@pytest.mark.parametrize("names,expected", [(("hsbin",), ["--prepare"]), (("hsreport", "hsmodel"), ["--prepare", "--tune"])])
def test_prepare_runs_once_from_staging_and_keeps_old_skills_on_failure(tmp_path, names, expected):
    target = tmp_path / "skills"
    source = tmp_path / "source"
    source.mkdir()
    installer = shutil.copy(ROOT / "skills/install.py", source)
    for name in names:
        shutil.copytree(ROOT / "skills" / name, source / name)
    assert _install(target, "--skills", names[0]).returncode == 0
    old = target / names[0] / "SKILL.md"
    old.write_text("保留旧版", encoding="utf-8")
    log = tmp_path / "calls.jsonl"
    # 仅使用暂存的假引导器，测试绝不联网或改动真实缓存。
    script = f"""
import json, sys
from pathlib import Path
with Path({str(log)!r}).open('a', encoding='utf-8') as stream:
    print(json.dumps([__file__, sys.flags.isolated, sys.argv[1:]]), file=stream)
"""
    for name in names:
        (source / name / "scripts/run.py").write_text(script + "sys.exit(41)\n", encoding="utf-8")
    command = [sys.executable, installer, "--skills", *names, "--target-dir", str(target), "--upgrade", "--prepare"]
    assert subprocess.run(command, cwd=tmp_path, capture_output=True).returncode != 0
    assert old.read_text(encoding="utf-8") == "保留旧版"
    assert [item.name for item in target.iterdir()] == [names[0]]
    assert not (tmp_path / "skill-backups").exists()
    (source / names[0] / "scripts/run.py").write_text(script, encoding="utf-8")
    assert subprocess.run(command, cwd=tmp_path, capture_output=True).returncode == 0
    attempts = list(map(json.loads, log.read_text(encoding="utf-8").splitlines()))
    assert len(attempts) == 2
    for filename, isolated, flags in attempts:
        script_path = Path(filename)
        assert script_path.parts[-3:] == (names[0], "scripts", "run.py")
        assert target not in script_path.parents and source not in script_path.parents
        assert isolated and flags == expected
    assert old.read_bytes() == (source / names[0] / "SKILL.md").read_bytes()


def test_interrupted_upgrade_rolls_back_updated_and_new_skills(tmp_path, monkeypatch):
    target = tmp_path / "skills"
    assert _install(target, "--skills", "hsbin", "hsreport").returncode == 0
    for name in ("hsbin", "hsreport"):
        (target / name / "SKILL.md").write_text(name, encoding="utf-8")
    original = Path.rename
    failures = []

    def fail_last_rename(path, destination):
        if destination == target / "hsreport" and not failures:
            failures.append(path)
            raise PermissionError("模拟换入失败")
        return original(path, destination)

    monkeypatch.setattr(Path, "rename", fail_last_rename)
    installer = runpy.run_path(str(ROOT / "skills/install.py"))
    assert installer["main"](["--skills", "hsbin", "hsexcel", "hsreport", "--target-dir", str(target), "--upgrade"]) != 0
    assert len(failures) == 1
    assert sorted(item.name for item in target.iterdir()) == ["hsbin", "hsreport"]
    for name in ("hsbin", "hsreport"):
        assert (target / name / "SKILL.md").read_text(encoding="utf-8") == name


@pytest.mark.parametrize("location", ["target", "skill", "nested", "backup"])
def test_installer_rejects_links_before_upgrading(tmp_path, location):
    target = tmp_path / "skills"
    outside = tmp_path / "outside"
    outside.mkdir()
    if location in ("nested", "backup"):
        assert _install(target, "--skills", "hsbin").returncode == 0
    link = {"target": target, "skill": target / "hsbin", "nested": target / "hsbin" / "链接", "backup": tmp_path / "skill-backups"}[location]
    link.parent.mkdir(exist_ok=True)
    if os.name == "nt":
        import _winapi

        # Windows 创建联接点不需要管理员的符号链接权限。
        _winapi.CreateJunction(str(outside), str(link))
    else:
        link.symlink_to(outside, target_is_directory=True)
    result = _install(target, "--skills", "hsexcel", "hsbin", "--upgrade")
    assert result.returncode != 0
    assert link.samefile(outside) and not list(outside.iterdir())
    assert not (target / "hsexcel").exists()


def test_upgrade_cannot_replace_its_own_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    installer = shutil.copy(ROOT / "skills/install.py", source)
    shutil.copytree(ROOT / "skills/hsbin", source / "hsbin")
    original = (source / "hsbin" / "runtime.json").read_bytes()
    for target in (source, source / "hsbin" / "nested"):
        result = subprocess.run([sys.executable, installer, "--skills", "hsbin", "--target-dir", str(target), "--upgrade"], cwd=tmp_path, capture_output=True)
        assert result.returncode != 0
    assert (source / "hsbin" / "runtime.json").read_bytes() == original
    assert not (tmp_path / "skill-backups").exists()


def test_writer_installs_offline_and_upgrades_without_a_launcher(tmp_path):
    target = tmp_path / "skills"
    source = ROOT / "skills" / "hswriter"
    result = _install(target, "--skills", "hswriter", "--prepare")
    assert result.returncode == 0, result.stderr
    (writer,) = target.iterdir()
    assert writer.name == "hswriter"
    for file in ("SKILL.md", "agents/openai.yaml", "references/operations.md", "scripts/check_references.py", "runtime.json"):
        assert (writer / file).read_bytes() == (source / file).read_bytes()
    assert not (writer / "scripts/run.py").exists()
    assert _install(target, "--skills", "hswriter", "--upgrade").returncode == 0
    (backup,) = (tmp_path / "skill-backups").iterdir()
    assert (backup / "hswriter" / "SKILL.md").read_bytes() == (source / "SKILL.md").read_bytes()


def test_writer_first_still_prepares_selected_python_skills(tmp_path, monkeypatch):
    installer = runpy.run_path(str(ROOT / "skills/install.py"))
    commands = []

    def prepare(command, cwd, check):
        assert Path(command[4]).relative_to(cwd).as_posix() == "hsmodel/scripts/run.py"
        commands.append(command[5:])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", prepare)
    assert installer["main"](["--skills", "hswriter", "hsmodel", "--target-dir", str(tmp_path / "skills"), "--prepare"]) == 0
    assert commands == [["--prepare", "--tune"]]


def test_all_skill_directories_are_discoverable_packages():
    """每个当前实现的 Skill 都必须有完整入口文件。"""
    for name in RUNTIME:
        directory = ROOT / "skills" / name
        assert directory.is_dir(), name
        assert (directory / "SKILL.md").is_file()
        assert (directory / "runtime.json").is_file()
        assert (directory / "scripts" / "run.py").is_file()


@pytest.mark.parametrize(
    ("skill", "request_payload"),
    [
        (
            "hsbin",
            {
                "version": "1",
                "operation": "feature_bin_stats",
                "inputs": {"data": {"kind": "file", "path": "sample.csv"}},
                "parameters": {"feature": "score", "target": "target"},
                "output": {"directory": "outputs", "name": "stats", "overwrite": False},
            },
        ),
        (
            "hsreport",
            {
                "version": "1",
                "operation": "auto_feature_analysis",
                "inputs": {"data": {"kind": "file", "path": "sample.xlsx", "sheet_name": "样本"}},
                "parameters": {"features": ["score"], "target": "target"},
                "output": {"directory": "outputs", "name": "report", "overwrite": False},
            },
        ),
        (
            "hsmodel",
            {
                "version": "1",
                "operation": "model_fit",
                "inputs": {"data": {"kind": "file", "path": "sample.csv"}},
                "parameters": {"model": "LogisticRegression", "target": "target"},
                "output": {"directory": "outputs", "name": "model", "overwrite": False},
            },
        ),
        (
            "hsrule",
            {
                "version": "1",
                "operation": "rule_report",
                "inputs": {"data": {"kind": "file", "path": "sample.csv"}},
                "parameters": {"rules": ["score < 560"], "target": "target"},
                "output": {"directory": "outputs", "name": "rules", "overwrite": False},
            },
        ),
        (
            "hsselect",
            {
                "version": "1",
                "operation": "selector_fit",
                "inputs": {"data": {"kind": "file", "path": "sample.csv"}},
                "parameters": {"selector": "IVSelector", "selector_params": {"threshold": 0.02}},
                "output": {"directory": "outputs", "name": "selection", "overwrite": False},
            },
        ),
        (
            "hsviz",
            {
                "version": "1",
                "operation": "plot",
                "inputs": {"data": {"kind": "file", "path": "sample.csv"}},
                "parameters": {"plot": "hist_plot"},
                "output": {"directory": "outputs", "name": "hist", "format": "png", "overwrite": False},
            },
        ),
        (
            "hsexcel",
            {
                "version": "1",
                "operation": "dataframe_to_excel",
                "inputs": {"data": {"kind": "file", "path": "sample.csv"}},
                "parameters": {},
                "output": {"directory": "outputs", "name": "table", "overwrite": False},
            },
        ),
    ],
)
def test_skill_request_schema_accepts_a_real_request(skill, request_payload):
    """防止发布的 Schema 与真实运行时信封不一致。"""
    schema_path = ROOT / "skills" / skill / "schemas" / "request.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    errors = list(Draft202012Validator(schema).iter_errors(request_payload))

    assert errors == []
