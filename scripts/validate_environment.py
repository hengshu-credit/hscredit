"""验证 hscredit 开发环境的基础可用性."""

import importlib
from importlib import metadata
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


REQUIRED_MODULES = [
    "numpy",
    "pandas",
    "packaging",
    "scipy",
    "sklearn",
    "statsmodels.api",
    "matplotlib",
    "openpyxl",
    "hscredit",
    "shap",
]


def main() -> int:
    failures = []
    for module_name in REQUIRED_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            failures.append(f"{module_name}: {exc}")

    # 可选驱动/模型只有已安装才验证；不能把存在但二进制损坏当作可用。
    for module_name in ("catboost", "xgboost", "lightgbm", "ngboost"):
        if importlib.util.find_spec(module_name) is not None:
            try:
                importlib.import_module(module_name)
            except Exception as exc:
                failures.append(f"{module_name}: {exc}")

    from packaging.requirements import Requirement

    try:
        loaded = sys.modules.get("hscredit")
        if loaded is not None:
            from hscredit.utils.environment import check_environment

            requirements = []
            for entry in metadata.requires("hscredit") or []:
                requirement = Requirement(entry)
                if not requirement.marker or requirement.marker.evaluate({"extra": ""}):
                    requirements.append(entry)
                elif requirement.name in {"catboost", "xgboost", "lightgbm", "ngboost"} and requirement.marker.evaluate({"extra": "boost"}) and importlib.util.find_spec(requirement.name) is not None:
                    requirements.append(entry)
            for row in check_environment(requirements)["依赖"]:
                if row["状态"] != "正常":
                    failures.append(f"{row['依赖']}{row['要求']}：{row['状态']}（安装 {row['安装版本']}，导入 {row['导入版本']}）")
            if metadata.version("hscredit") != loaded.__version__:
                failures.append("源码与安装元数据版本不一致，请在当前解释器执行 pip install -e .")
    except metadata.PackageNotFoundError:
        failures.append("当前解释器尚未安装 hscredit，请执行 pip install -e .")

    if failures:
        print("环境验证失败:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    import hscredit

    print(f"环境验证通过，hscredit 版本: {hscredit.__version__}")
    print(f"Python 版本: {sys.version.split()[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
