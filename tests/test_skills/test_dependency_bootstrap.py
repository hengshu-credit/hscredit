"""Skills 依赖隔离和引导测试。"""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from hscredit.skills_runtime import standalone
from hscredit.skills_runtime.bootstrap import ensure_environment, install_requirement
from hscredit.skills_runtime.dependencies import environment_key, plan_environment, resolve_required_extras
from hscredit.skills_runtime.errors import SkillExecutionError


def test_current_environment_install_requires_explicit_permission():
    """防止缺失依赖时静默修改当前代码环境。"""
    request = {"environment": {"mode": "current", "install_missing": False}}

    with pytest.raises(SkillExecutionError) as exc_info:
        plan_environment("hsmodel", "model_tune", request, missing_extras=("tune",))

    assert exc_info.value.code == "DEPENDENCY_MISSING"


def test_object_ref_cannot_be_moved_to_an_isolated_interpreter():
    """防止实时 Python 对象被错误假定为可跨解释器传递。"""
    request = {
        "inputs": {"binner": {"kind": "object_ref", "ref": "binner:fitted"}},
        "environment": {"mode": "isolated", "install_missing": True},
    }

    with pytest.raises(SkillExecutionError) as exc_info:
        plan_environment(
            "hsbin",
            "optimal_binning_transform",
            request,
        )

    assert exc_info.value.code == "OBJECT_REF_REQUIRES_CURRENT_ENV"


def test_parquet_input_uses_only_the_operation_extras():
    """防止请求把任意包名注入自动安装列表。"""
    request = {
        "inputs": {"data": {"kind": "file", "path": "sample.parquet"}},
        "parameters": {"extras": ["malicious-package"]},
    }

    extras = resolve_required_extras("hsbin", "feature_bin_stats", request)

    assert extras == ()
    assert resolve_required_extras("hsmodel", "model_tune", request) == ("tune",)


@pytest.mark.parametrize("skill", ["hscredit", "hsbin", "hsreport", "hsmodel", "hsrule", "hsselect", "hsviz", "hsexcel"])
def test_standalone_launchers_use_base_parquet_dependency_and_verified_commit(skill):
    """相同版本号的旧标签不含本次技能能力。八个独立包必须锁定同一份已复核的精确归档。"""
    directory = Path(__file__).parents[2] / "skills" / skill
    assert (directory / "scripts/run.py").read_text(encoding="utf-8") == Path(standalone.__file__).read_text(encoding="utf-8")
    launcher = runpy.run_path(str(directory / "scripts" / "run.py"))
    request = {"operation": "capabilities", "inputs": {"data": {"kind": "file", "path": "sample.parquet"}}}
    extras = launcher["_extras"](request)
    assert extras == ()
    assert launcher["_extras"]({**request, "operation": "model_tune"}) == ("tune",)
    config = json.loads((directory / "runtime.json").read_text(encoding="utf-8"))
    assert config["extras"] == (["tune"] if skill == "hsmodel" else [])
    assert config["skill"] == skill
    source = launcher["_source"](config)
    assert source == "https://codeload.github.com/hengshu-credit/hscredit/tar.gz/088c75bb3469559f46790721af0110382822aabe#sha256=d83cdaf18fd4e58108f61bbb2880fe6bda323f9e9c670577d4544faab85e4557"
    assert launcher["_requirement"](source, extras) == f"hscredit @ {source}"
    assert launcher["_requirement"](source, ("tune",)) == f"hscredit[tune] @ {source}"
    assert launcher["_requirement"](str(directory), extras) == str(directory)
    assert launcher["_requirement"](str(directory), ("tune",)) == f"{directory}[tune]"
    assert "_repo_root" not in launcher


def test_locked_sources_and_operation_extras_cannot_be_injected():
    request = {"operation": "model_tune", "parameters": {"model_type": "xgb", "extras": ["other-package"], "index_url": "https://invalid.local"}}
    assert standalone._extras(request) == resolve_required_extras("hsmodel", "model_tune", request) == ("boost", "tune")
    assert standalone._extras({"operation": "model_fit", "parameters": {"model": "CatBoost"}}) == ("boost",)
    config = json.loads((Path(__file__).parents[2] / "skills/hsmodel/runtime.json").read_text(encoding="utf-8"))
    for key, value in [("ref", "main"), ("ref", "v0.1.7"), ("repository", "https://invalid.local"), ("sha256", "")]:
        with pytest.raises(standalone.LauncherError):
            standalone._source({"hscredit": {**config["hscredit"], key: value}})


def test_isolation_preserves_venv_entrypoint_and_excludes_cwd(tmp_path, monkeypatch):
    interpreter = tmp_path / "隔离环境" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    if os.name != "nt":
        interpreter.symlink_to(sys.executable)
    calls = []
    monkeypatch.setattr(standalone.subprocess, "run", lambda command, **kwargs: calls.append(command) or subprocess.CompletedProcess(command, 0))
    standalone.run_in_environment(interpreter, "hsbin", tmp_path / "请求.json")
    assert calls[0][:6] == [str(interpreter), "-I", "-X", "utf8", "-m", "hscredit.skills_runtime"]


def test_isolated_cache_is_shared_and_never_installs_when_forbidden(tmp_path, monkeypatch):
    config = json.loads((Path(__file__).parents[2] / "skills/hsmodel/runtime.json").read_text(encoding="utf-8"))
    calls = []

    def install(directory, requirement):
        calls.append(requirement)
        python = standalone._venv_python(directory)
        python.parent.mkdir(parents=True)
        (directory / "pyvenv.cfg").touch()
        python.touch()
        return python

    monkeypatch.setattr("hscredit.skills_runtime.bootstrap.install_requirement", install)
    source = standalone._source(config)
    with pytest.raises(standalone.LauncherError, match="禁止安装"):
        standalone.ensure_isolated(source, (), install_missing=False, cache_root=tmp_path, install=install)
    assert not calls and not list(tmp_path.iterdir())
    prepared = ensure_environment(config, {"operation": "model_tune"}, cache_root=tmp_path)
    assert standalone.ensure_isolated(source, (), install_missing=False, cache_root=tmp_path) == prepared
    assert len(calls) == 1
    assert ensure_environment(config, {"operation": "model_tune", "environment": {"reuse": False}}, cache_root=tmp_path) != prepared
    assert len(calls) == 2
    with pytest.raises(standalone.LauncherError, match="禁止安装"):
        standalone.ensure_isolated(source + "changed", (), install_missing=False, cache_root=tmp_path, install=install)


def test_environment_key_is_order_independent():
    """防止相同依赖集合重复创建隔离环境。"""
    first = environment_key("C:/repo", ("boost", "tune"), "3.14")
    second = environment_key("C:/repo", ("tune", "boost"), "3.14")

    assert first == second
    assert len(first) == 16


def test_install_requirement_uses_a_real_isolated_venv(tmp_path):
    """防止隔离安装只创建目录却仍从当前解释器导入依赖。"""
    package_dir = tmp_path / "tiny_dep"
    module_dir = package_dir / "hscredit_skill_test_dep"
    module_dir.mkdir(parents=True)
    (module_dir / "__init__.py").write_text("VALUE = 73\n", encoding="utf-8")
    (package_dir / "pyproject.toml").write_text(
        "\n".join(
            [
                "[build-system]",
                'requires = ["setuptools>=77"]',
                'build-backend = "setuptools.build_meta"',
                "",
                "[project]",
                'name = "hscredit-skill-test-dep"',
                'version = "0.0.1"',
            ]
        ),
        encoding="utf-8",
    )
    environment_dir = tmp_path / "venv"

    python = install_requirement(environment_dir, str(package_dir))
    result = subprocess.run(
        [str(python), "-c", "import hscredit_skill_test_dep as dep; print(dep.VALUE)"],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, json.dumps({"stdout": result.stdout, "stderr": result.stderr})
    assert result.stdout.strip() == "73"
    assert str(python) != sys.executable


@pytest.mark.parametrize("skill", ["hsbin", "hsreport"])
def test_self_contained_launcher_exposes_help_without_importing_hscredit(skill):
    """防止在线安装后的 launcher 在查看用法时就要求预装 hscredit。"""
    result = subprocess.run(
        [sys.executable, f"skills/{skill}/scripts/run.py", "--help"],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "request" in result.stdout
    assert "--debug" in result.stdout
