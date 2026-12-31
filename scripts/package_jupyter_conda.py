"""从本地 conda-forge 制品离线重建内嵌 JupyterLab 的私有插件包。

将下列四个 noarch 文件放到同一目录，在装有 conda-package-handling
的发布环境运行 python scripts/package_jupyter_conda.py <制品目录>。
仅提取文件，不执行 conda 安装脚本。
"""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

SOURCE = "https://conda.anaconda.org/conda-forge/noarch/"
OUTPUT = Path(__file__).resolve().parents[1] / "hscredit/resources/jupyter/conda-plugins.zip"
# 每对依次为 Unix 和 Windows 制品。核对运行文件一致后保留 Unix 原件。
PACKAGES = (
    (
        ("nb_conda-2.2.1-pyh707e725_7.conda", "983953615c10c53ac907fb76e34d746320e789ff0a34d0a4d1c1c2e1e8748185"),
        ("nb_conda-2.2.1-pyh7428d3b_7.conda", "93bde7c8449a34c3618f924c6b75049ccc2b6f76532557acec77b08735919996"),
    ),
    (
        ("nb_conda_kernels-2.5.1-pyh707e725_2.conda", "2aaf48824b2bba5af5fe6c36c3d2a8314fee52b3b86e9f84c6009817ba19309c"),
        ("nb_conda_kernels-2.5.1-pyh7428d3b_2.conda", "32d8154a030300928978311717e666ea4bb913a99a994bccd952c15183cd8dd9"),
    ),
)


def _runtime_files(directory, filename, digest):
    from conda_package_handling.api import extract

    archive = directory / filename
    if not archive.is_file():
        raise FileNotFoundError(f"缺少本地制品 {archive}，官方来源为 {SOURCE}{filename}")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{filename} 的 SHA256 与官方制品不一致")
    name, version, _ = filename.split("-")
    with TemporaryDirectory() as temp:
        extract(str(archive.resolve()), dest_dir=temp, components=["pkg"])
        site = Path(temp) / "site-packages"
        package = site / name
        metadata = site / f"{name}-{version}.dist-info"
        # 两个插件的运行模块均在包根目录，排除测试、构建机路径和失效的安装清单。
        files = [metadata / "LICENSE", metadata / "METADATA", *package.glob("*.py")]
        files.extend(path for path in (package / "static").rglob("*") if path.is_file())
        return {path.relative_to(site).as_posix(): path.read_bytes() for path in files}


def build(directory, output):
    files = {}
    for unix, windows in PACKAGES:
        source = _runtime_files(directory, *unix)
        other = _runtime_files(directory, *windows)
        if source.keys() != other.keys():
            raise ValueError(f"两个平台的插件文件清单不一致，差异为 {sorted(source.keys() ^ other.keys())}")
        for name, content in source.items():
            if content.replace(b"\r\n", b"\n") != other[name].replace(b"\r\n", b"\n"):
                raise ValueError(f"{name} 存在换行符以外的平台差异")
        files.update(source)

    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w") as archive:
        # 固定顺序、时间和权限，不依赖构建机的系统或压缩库版本。
        for name, content in sorted(files.items()):
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content)
    print(f"已生成 {output}，共 {len(files)} 个文件，SHA256 为 {hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="本地官方 .conda 制品所在目录")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="输出 ZIP 路径")
    args = parser.parse_args()
    build(args.directory, args.output)
