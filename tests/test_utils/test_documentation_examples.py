"""公开文档示例可执行性测试."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from hscredit.core.selectors import PSISelector

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_examples_only_publish_notebook_demonstrations():
    """项目演示只允许 Notebook；已有运行产物不算演示源文件。"""
    from scripts.validate_examples import discover_examples

    examples = discover_examples(PROJECT_ROOT / "examples", include_python=True)
    python_demos = [path.relative_to(PROJECT_ROOT).as_posix() for path in examples if path.suffix == ".py"]
    assert not python_demos, f"examples 不允许 Python 演示或并行副本，请迁移为 .ipynb: {python_demos}"


def test_published_notebooks_load_projected_cash_loan_data():
    """每本发布教程均按列读取公开数据，防止示例重新依赖本地业务工作簿。"""
    import ast
    from IPython.core.inputtransformer2 import TransformerManager
    from scripts.validate_examples import discover_examples

    transformer = TransformerManager()
    for path in discover_examples(PROJECT_ROOT / "examples"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = "\n".join(transformer.transform_cell("".join(cell["source"])) for cell in notebook["cells"] if cell["cell_type"] == "code")
        calls = [node for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Call)]
        loads = [call for call in calls if getattr(call.func, "id", None) == "hscredit_dataset" or getattr(call.func, "attr", None) == "hscredit_dataset"]
        assert loads and all(any(kw.arg == "columns" for kw in call.keywords) for call in loads), path.name
        assert "hscredit_yyp.xlsx" not in code and not any(getattr(call.func, "id", None) == "germancredit" for call in calls), path.name


def test_published_notebooks_do_not_store_warning_streams():
    """仓库中直接预览的输出也应与修复后的运行结果一致。"""
    from scripts.validate_examples import discover_examples

    for path in discover_examples(PROJECT_ROOT / "examples"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"], start=1):
            for output in cell.get("outputs", []):
                if output["output_type"] == "stream":
                    text = "".join(output["text"])
                    assert not re.search(r"\b\w+Warning:\s|^Warning:|\[LightGBM\] \[Warning\]", text, re.MULTILINE), (path.name, index)


def test_model_notebooks_are_self_contained_and_valid():
    import nbformat

    for name in (
        "model_training_chain",
        "model_family_validation",
        "single_validation_workflow",
        "net_models",
        "net_training_tuning",
        "tabnet_workflow",
        "pretraining_and_continuation",
        "all_model_workflow_validation",
    ):
        notebook = nbformat.read(PROJECT_ROOT / "examples" / f"{name}.ipynb", as_version=4)
        nbformat.validate(notebook)
        cells = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
        assert len(cells) >= 5
        assert all("argparse" not in source and "__file__" not in source for source in cells)
        for index, source in enumerate(cells):
            compile(source, f"{name}.ipynb:代码单元格{index + 1}", "exec")


def test_full_chain_notebook_covers_public_model_families():
    import ast
    import nbformat
    from hscredit.core.models import _LAZY_BOOSTING_MODELS, _LAZY_NET_MODELS
    from hscredit.core.models.classical import __all__ as classical_models

    book = nbformat.read(PROJECT_ROOT / "examples/all_model_workflow_validation.ipynb", as_version=4)
    source = next(cell.source for cell in book.cells if cell.cell_type == "code" and cell.source.startswith("BASE_NAMES"))
    declared = ast.literal_eval(ast.parse(source).body[0].value)
    expected = set(classical_models) | set(_LAZY_BOOSTING_MODELS) | set(_LAZY_NET_MODELS)
    expected |= {"ScoreCard", "RoundScoreCard", "ProbabilityScoreCard", "RulesClassifier"}
    assert set(declared) == expected
    assert not any(cell.get("outputs") for cell in book.cells if cell.cell_type == "code")


def test_showcase_feature_description_example_executes():
    text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    section = text.split("### 单字段与分组描述\n", 1)[1].split("\n### ", 1)[0]
    (block,) = re.findall(r"```python\n(.*?)```", section, flags=re.S)
    namespace = {"sample": pd.DataFrame({"流量渠道": ["A", "A", "B"], "loan_amt": [100, 200, 300]})}
    exec(compile(block, "README.md:单字段与分组描述", "exec"), namespace)
    assert namespace["amount_profile"]["50%"] == 200
    assert namespace["channel_profile"].loc[("loan_amt", "50%"), "A"] == 150


def test_readme_overdue_band_keeps_missing_and_unobserved_samples_separate():
    import ast

    text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    section = text.split("### DataFrame 与 Series 的并行 apply\n", 1)[1].split("\n### ", 1)[0]
    (block,) = re.findall(r"```python\n(.*?)```", section, flags=re.S)
    functions = [node for node in ast.parse(block).body if isinstance(node, ast.FunctionDef)]
    namespace = {"pd": pd}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "README.md:逾期档位", "exec"), namespace)
    classify = namespace["overdue_band"]
    assert [classify(value) for value in [None, np.nan, -1, 0, 1, 30, 31]] == ["缺失或未观测", "缺失或未观测", "缺失或未观测", "0天", "1至30天", "1至30天", "超过30天"]


def test_executable_quickstart_notebook(tmp_path, monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT)
    monkeypatch.setenv("HSCREDIT_EXAMPLE_OUTPUT", str(tmp_path))
    notebook = json.loads((PROJECT_ROOT / "examples" / "00_quickstart.ipynb").read_text(encoding="utf-8"))
    from IPython.display import display

    namespace = {"__name__": "__notebook_example__", "display": display}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), "00_quickstart.ipynb", "exec"), namespace)
    result = namespace["result"]

    assert result["train_rows"] == 300
    assert result["test_rows"] == 100
    assert result["calibration_rows"] == 60
    assert len(result["scores"]) == 100
    assert Path(result["artifact_path"]).exists()


def test_public_docs_do_not_use_removed_example_parameters():
    text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "save_path=" not in text
    assert not re.search(r"extract_rules\([^)]*(top_n|metric)", text)


def test_active_docs_and_examples_use_new_model_subpackages():
    """公开入口不能继续推荐已删除的 evaluation 包或不存在的示例文件。"""
    paths = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "docs" / "articles" / "model-interpretability.md",
        PROJECT_ROOT / "examples" / "00_quickstart.ipynb",
        PROJECT_ROOT / "examples" / "27_model_interpretability.ipynb",
        PROJECT_ROOT / "examples" / "28_model_workflow.ipynb",
    ]
    text = "\n".join(path.read_text(encoding="utf-8") for path in paths)

    assert "models.evaluation" not in text
    assert "examples/27_model_interpretability.py" not in text
    assert "examples/27_model_interpretability.ipynb" in text
    assert not (PROJECT_ROOT / "examples" / "27_model_interpretability.py").exists()
    assert not (PROJECT_ROOT / "examples" / "00_quickstart.py").exists()
    assert (PROJECT_ROOT / "examples" / "27_model_interpretability.ipynb").is_file()


def test_model_interpretability_notebook_uses_new_explainability_api():
    """模型解释 notebook 必须使用新子包且不保留已删除的反事实参数。"""
    notebook = json.loads((PROJECT_ROOT / "examples" / "27_model_interpretability.ipynb").read_text(encoding="utf-8"))
    sources = [cell.get("source", []) for cell in notebook["cells"]]
    source_texts = ["".join(source) if isinstance(source, list) else source for source in sources]
    all_source = "\n".join(source_texts)
    counterfactual_source = "\n".join(text for text in source_texts if "CounterfactualExplainer(" in text)
    error_outputs = [output for cell in notebook["cells"] for output in cell.get("outputs", []) if output.get("output_type") == "error"]
    output_text = "\n".join("".join(output.get("text", [])) if isinstance(output.get("text", []), list) else output.get("text", "") for cell in notebook["cells"] for output in cell.get("outputs", []))

    assert "hscredit.core.models.evaluation" not in all_source
    assert "hscredit.core.models.explainability" in all_source
    assert "random_state=" not in counterfactual_source
    assert error_outputs == []
    assert str(PROJECT_ROOT) not in output_text


def test_selectors_notebook_psi_example_compares_unequal_train_and_oot_splits():
    """PSI 教程应能直接比较样本量不同的训练集与 OOT 集。"""
    import matplotlib.pyplot as plt

    notebook_path = PROJECT_ROOT / "examples" / "03_selectors.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    psi_cells = ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell.get("cell_type") == "code" and "selector = PSISelector(" in "".join(cell.get("source", []))]
    numeric_features = ["数值特征", "稳定特征"]
    df_model = pd.DataFrame(
        {
            "数值特征": np.arange(264, dtype=float),
            "稳定特征": np.tile([0.0, 1.0], 132),
        }
    )
    train = df_model.iloc[:158]
    validation = df_model.iloc[158:]
    namespace = {
        "PSISelector": PSISelector,
        "train": train.assign(标签=(train["数值特征"] % 3 == 0).astype(int)),
        "validation": validation,
        "features": numeric_features,
        "target": "标签",
        "np": np,
        "pd": pd,
        "plt": plt,
        "display": lambda value: None,
        "init_setting": lambda: None,
        "metric_comparison_plot": lambda *args, **kwargs: None,
    }

    assert len(psi_cells) == 1
    source = "selector = PSISelector(" + psi_cells[0].split("selector = PSISelector(", 1)[1]
    exec(compile(source, str(notebook_path), "exec"), namespace)

    selector = namespace["selector"]
    assert selector.n_features_in_ == 2
    assert selector.scores_.index.tolist() == numeric_features
    assert selector.oot_df.equals(validation)
    assert np.isfinite(selector.scores_.to_numpy()).all()
    assert selector.selected_features_ == ["稳定特征"]
    pd.testing.assert_frame_equal(selector.transform(validation), validation[["稳定特征"]])
