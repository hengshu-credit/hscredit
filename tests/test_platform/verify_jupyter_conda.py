"""用平台与 Conda base 两个真实内核验收跨环境取数。

从 base 以外、已安装 Web 依赖的解释器执行
``python -m pytest tests/test_platform/verify_jupyter_conda.py -s``。
可用基于 base 的 --system-site-packages 测试 venv，两边都需有 ipykernel 与取数依赖。
"""

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pandas as pd
from jupyter_client.session import Session
from websockets.sync.client import connect

import hscredit
from hscredit.web import launch
from tests.test_platform.test_jupyter_kernel import _shell


def _check_kernel(client, name, executable, prefix, dataset_id):
    """从内核自身取回解释器、环境和版本，避免仅凭内核名称判断环境。"""
    created = client.post("/jupyter/api/kernels", json={"name": name}, timeout=60)
    assert created.status_code == 201, created.text
    path = "/jupyter/api/kernels/" + created.json()["id"]
    try:
        assert created.json()["name"] == name
        kernel = Session()
        request = client.build_request("GET", path + "/channels", params={"session_id": kernel.session})
        with connect(
            str(request.url.copy_with(scheme="ws")),
            origin=client.headers["Origin"],
            additional_headers={"Cookie": request.headers["cookie"]},
            proxy=None,
            open_timeout=30,
            close_timeout=5,
        ) as socket:
            info = _shell(socket, kernel, "kernel_info", {}, timeout=45)
            assert info["language_info"]["name"] == "python", info
            code = f"""import sys, platform, hscredit
from hscredit.web import list_datasets, read_dataset

item = list_datasets().set_index("数据集ID").loc[{dataset_id!r}]
assert item["版本"] == 2
old = read_dataset(item.name, revision=1)
assert "审核金额" not in old.columns
current = read_dataset(item.name, revision=item["版本"], columns=["审核金额", "FPD"])
assert current.columns.tolist() == ["审核金额", "FPD"]
assert current["审核金额"].tolist() == old["放款金额"].tolist() == [100, 200, 250]
assert int(current.loc[current["FPD"] == 1, "审核金额"].sum()) == 350
"""
            content = {
                "code": code,
                "silent": False,
                "allow_stdin": False,
                "user_expressions": {"环境": "(sys.executable, sys.prefix, platform.python_version(), hscredit.__version__)"},
            }
            result = _shell(socket, kernel, "execute", content, timeout=60)
            assert result["status"] == "ok", (name, result)
            env = result["user_expressions"]["环境"]
            assert env["status"] == "ok", env
            actual, root, python_version, version = ast.literal_eval(env["data"]["text/plain"])
            assert Path(actual).samefile(executable), (name, actual, executable)
            # Unix venv 的 Python 可链接到 base，必须另外核对 sys.prefix。
            assert Path(root).samefile(prefix), (name, root, prefix)
            assert python_version == info["language_info"]["version"]
            assert version == hscredit.__version__
            print(f"{name} 使用 {actual}，Python {python_version}，hscredit {version}，历史版与当前版取数通过")
    finally:
        deleted = client.delete(path)
        assert deleted.status_code == 204, deleted.text


def test_conda_and_platform_kernels_read_same_workspace(tmp_path, monkeypatch):
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    assert conda, "请确保本机已安装 Conda 并能通过 PATH 或 CONDA_EXE 找到它"
    base = Path(subprocess.check_output([conda, "info", "--base"], text=True, timeout=30).strip())
    assert not base.samefile(sys.prefix), "请从 Conda base 以外的 Python 环境启动本测试"
    base_python = base / ("python.exe" if os.name == "nt" else "bin/python")
    assert base_python.is_file(), base_python

    monkeypatch.chdir(tmp_path)
    server = launch(port=0, data_dir=tmp_path / "平台数据", background=True, open_browser=False)
    try:
        origin = server.url.rstrip("/")
        with httpx.Client(base_url=origin, headers={"Origin": origin}, trust_env=False, timeout=30) as client:
            session = client.post("/api/jupyter/session", timeout=60)
            assert session.status_code == 200, session.text
            response = client.get("/jupyter/api/kernelspecs", timeout=60)
            assert response.status_code == 200, response.text
            specs = response.json()["kernelspecs"]
            assert {"python3", "conda-base-py"} <= specs.keys(), sorted(specs)

            frame = pd.DataFrame({"放款金额": [100, 200, 250], "FPD": [1, 0, 1]})
            dataset_id = server.add_dataset(frame, "跨环境取数")["id"]
            rule = {"target": "审核金额", "mode": "add", "expression": {"kind": "FIELD", "name": "放款金额"}}
            changed = client.post(f"/api/datasets/{dataset_id}/processing/apply", json={"expected_revision": 1, "rules": [rule]})
            assert changed.status_code == 200, changed.text
            assert changed.json()["revision"] == 2
            _check_kernel(client, "python3", sys.executable, sys.prefix, dataset_id)
            _check_kernel(client, "conda-base-py", base_python, base, dataset_id)
    finally:
        server.stop()
