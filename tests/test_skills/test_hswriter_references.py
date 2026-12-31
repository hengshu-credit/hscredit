"""在仓库外检查真实安装的写作技能和交付示例。"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
TABLE = "## 参考引用\n\n| 参考内容 | 引用地址 |\n| --- | --- |\n"


@pytest.fixture(scope="module")
def writer(tmp_path_factory):
    folder = tmp_path_factory.mktemp("公众号")
    subprocess.run([sys.executable, ROOT / "skills/install.py", "--skills", "hswriter", "--target-dir", folder], check=True)
    return folder / "hswriter"


def run(writer, markdown, style="auto"):
    return subprocess.run(
        [sys.executable, "-I", "-S", "-X", "utf8", "scripts/check_references.py", "-", "--style", style],
        cwd=writer,
        input=markdown,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_installed_examples_pass_and_styles_are_distinct(writer):
    guide = (writer / "references/operations.md").read_text(encoding="utf-8")
    examples = re.findall(r"```md\n(## 参考(?:资料|引用)\n.*?)\n```", guide, re.S)
    assert len(examples) == 2
    for sample, style, other in zip(examples, ["list", "table"], ["table", "list"]):
        assert run(writer, sample, style).returncode == 0
        assert run(writer, sample, other).returncode == 1


def test_fenced_examples_and_license_do_not_become_references(writer, tmp_path):
    article = tmp_path / "文章.md"
    article.write_text(
        "```md\n## 参考资料\n- https://example.org/sample\n```\n\n" + TABLE + "| 说明 | https://example.org/doc?id=2#demo |\n\n## 开源许可（MIT License）\n\nhttps://example.org/LICENSE",
        encoding="utf-8-sig",
    )
    before = article.read_bytes()
    subprocess.run([sys.executable, "-I", "-S", writer / "scripts/check_references.py", article, "--style", "table"], cwd=tmp_path, check=True)
    assert article.read_bytes() == before
    assert run(writer, "## 参考资料\n\n- https://mp.weixin.qq.com/s/item\n- https://example.org/manual\n\n![落款](footer.png)").returncode == 0


def test_mixed_old_link_formats_are_reported_by_line_without_echoing_secrets(writer):
    result = run(writer, "## 参考资料\n\n[旧文](https://mp.weixin.qq.com/s/id)\n\n项目地址　https://example.org/\n\n- https://mp.weixin.qq.com/s/id?token=private")
    assert result.returncode == 1
    assert re.findall(r"第 (\d+) 行", result.stdout) == ["3", "5", "7"]
    assert "private" not in result.stdout + result.stderr


@pytest.mark.parametrize(
    "markdown",
    [
        "## 参考资料\n",
        "## 参考资料\n- https://example.org/test\n- https://example.org/test",
        "## 参考资料\n- http://127.0.0.1/report",
        "## 参考资料\n- https://example.org/abc\u200bdef",
        "## 参考资料\n- https://example.org/文档。",
        "## 参考资料\n- https://example.org/doc\n" + TABLE + "| 图 | https://example.org/img |",
        TABLE.replace("引用地址", "链接") + "| 文档 | https://example.org |",
        TABLE + "| 文档 | [查看](https://example.org) |",
        TABLE + "| `**说明**` | https://example.org/doc |",
        TABLE + "| 文档 | https://example.org |\n\n| 示例 | https://example.org/demo |",
        TABLE + "| 文档 | https://example.org | 说明 |",
    ],
)
def test_invalid_reference_sections(writer, markdown):
    result = run(writer, markdown)
    assert result.returncode == 1 and "行" in result.stdout
