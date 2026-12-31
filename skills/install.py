"""从当前仓库安装已实现的 hscredit Skills。"""

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

RUNTIME_SKILLS = ("hscredit", "hsbin", "hsreport", "hsmodel", "hsrule", "hsselect", "hsviz", "hsexcel")
INSTRUCTION_SKILLS = ("hswriter",)
IMPLEMENTED_SKILLS = RUNTIME_SKILLS + INSTRUCTION_SKILLS


def _default_target() -> Path:
    codex_home = os.environ.get("CODEX_HOME")
    base = Path(codex_home).expanduser() if codex_home else Path.home() / ".codex"
    return base / "skills"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="安装 hscredit Agent Skills")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--suite", choices=["hscredit"], help="安装当前已实现的整套 Skill")
    selection.add_argument("--skills", nargs="+", choices=IMPLEMENTED_SKILLS, help="安装指定 Skill")
    parser.add_argument("--target-dir", default=str(_default_target()), help="Agent Skills 目标目录")
    parser.add_argument("--upgrade", action="store_true", help="先备份再更新已安装的 HSCredit 技能，未安装的技能直接安装")
    parser.add_argument("--prepare", action="store_true", help="安装前预建隔离环境，选中 hsmodel 时同时准备调参依赖")
    return parser


def _check_directory(path: Path, *, recursive=False) -> None:
    """不跟随链接，也拒绝 Windows 联接点和其他重解析点。"""
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"技能安装路径不支持链接或联接点：{path}")
    if stat.S_ISDIR(info.st_mode):
        if recursive:
            for child in path.iterdir():
                _check_directory(child, recursive=True)
    elif not recursive or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"技能安装路径类型不正确：{path}")


def _check_skill(directory: Path) -> None:
    _check_directory(directory, recursive=True)
    runtime = directory / "runtime.json"
    if not (directory / "SKILL.md").is_file() or not runtime.is_file():
        raise ValueError(f"无法确认这是 HSCredit 技能目录：{directory}")
    config = json.loads(runtime.read_text(encoding="utf-8"))
    package = config.get("hscredit") if isinstance(config, dict) else None
    if not isinstance(package, dict) or package.get("package") != "hscredit" or config.get("skill") != directory.name:
        raise ValueError(f"技能名称或运行时不匹配：{directory}")
    if directory.name in INSTRUCTION_SKILLS and config.get("kind") != "instructions":
        raise ValueError(f"技能类型不匹配：{directory}")


def _preflight(target: Path, selected: Sequence[str], upgrade: bool) -> list:
    for parent in (*reversed(target.parents), target):
        if os.path.lexists(parent):
            _check_directory(parent)
    existing = []
    for name in selected:
        destination = target / name
        if os.path.lexists(destination):
            if not upgrade:
                raise ValueError(f"Skill 目标目录已存在，未执行覆盖：{destination}")
            _check_skill(destination)
            existing.append(name)
    if existing:
        backups = target.parent / "skill-backups"
        if backups == target:
            raise ValueError("技能目录不能同时用作备份目录")
        if os.path.lexists(backups):
            _check_directory(backups)
    return existing


def _publish(stage: Path, target: Path, selected: Sequence[str], existing: Sequence[str]) -> Optional[Path]:
    backup = None
    if existing:
        root = target.parent / "skill-backups"
        root.mkdir(mode=0o700, exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("hscredit-%Y%m%d-%H%M%S-"), dir=root))
    # 暂存、备份都在扫描目录外。每次改名成功才登记其逆操作，旧版不会随暂存目录清理。
    undo = []
    try:
        for name in selected:
            destination = target / name
            if name in existing:
                destination.rename(backup / name)
                undo.append((backup / name, destination))
            (stage / name).rename(destination)
            undo.append((destination, stage / name))
    except BaseException as exc:
        failed = []
        for current, original in reversed(undo):
            try:
                current.rename(original)
            except OSError:
                failed.append(current.name)
        if failed:
            location = f"。旧版备份位于 {backup}" if backup else ""
            raise RuntimeError(f"以下技能未能完整恢复，请检查安装目录：{'、'.join(failed)}{location}") from exc
        if backup:
            backup.rmdir()
        raise
    return backup


def _install(source: Path, target: Path, selected: Sequence[str], *, upgrade: bool, prepare: bool) -> Optional[Path]:
    existing = _preflight(target, selected, upgrade)
    target = target.resolve()
    if target == target.parent or target.is_relative_to(source) or any(source.is_relative_to(target / name) for name in selected):
        raise ValueError("请使用与技能源码分开的目标目录")
    for name in selected:
        _check_skill(source / name)
        required = ("references/operations.md", "agents/openai.yaml", "scripts/check_references.py") if name in INSTRUCTION_SKILLS else ("scripts/run.py",)
        for filename in required:
            if not (source / name / filename).is_file():
                raise ValueError(f"技能缺少文件：{name}/{filename}")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hscredit-stage-", dir=target.parent) as folder:
        stage = Path(folder)
        for name in selected:
            shutil.copytree(source / name, stage / name, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            _check_skill(stage / name)
        runtime = next((name for name in selected if name in RUNTIME_SKILLS), None)
        if prepare and runtime:
            command = [sys.executable, "-I", "-X", "utf8", str(stage / runtime / "scripts/run.py"), "--prepare"]
            if "hsmodel" in selected:
                command.append("--tune")
            if subprocess.run(command, cwd=stage, check=False).returncode:
                raise RuntimeError("隔离环境准备失败，未更改已安装的技能")
        # 预建可能耗时。换入前重新核对目录，拒绝其间新增、移除的安装和链接。
        if _preflight(target, selected, upgrade) != existing:
            raise ValueError("技能目录在准备过程中发生变化，请重新安装")
        target.mkdir(exist_ok=True)
        return _publish(stage, target, selected, existing)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    selected = IMPLEMENTED_SKILLS if args.suite else tuple(dict.fromkeys(args.skills))
    try:
        target = Path(args.target_dir).expanduser().absolute()
        backup = _install(Path(__file__).resolve().parent, target, selected, upgrade=args.upgrade, prepare=args.prepare)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"技能安装失败：{exc}", file=sys.stderr)
        return 1
    if backup:
        print(f"旧版技能已备份至 {backup}")
    for name in selected:
        print(f"已安装 {name}：{target / name}")
    print("Skill 将在 Agent 的下一轮对话中可用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
