"""核对内置技能的仓库来源、随包资源优先级和缺失时的行为。"""

import runpy
import shutil
from pathlib import Path

import pytest

from hscredit.web import assistant_skill_sources as sources

ROOT = Path(__file__).resolve().parents[2]


def test_sources_match_installable_suite_and_operation_references():
    names = runpy.run_path(str(ROOT / "skills" / "install.py"))["IMPLEMENTED_SKILLS"]
    result = sources.get_skill_sources()
    assert tuple(result) == names
    assert len(sources.SKILL_FILES) == len(names) * 2
    for name in names:
        folder = ROOT / "skills" / name
        text = (folder / "SKILL.md").read_text(encoding="utf-8")
        assert result[name]["body"] == text.split("---", 2)[2].strip()
        assert f'description: {result[name]["description"]}\n' in text
        assert result[name]["operations"] == (folder / "references" / "operations.md").read_text(encoding="utf-8").strip()
    result["hsbin"]["body"] = "外部修改"
    assert sources.get_skill_sources()["hsbin"]["body"] != "外部修改"


def test_installed_resources_ignore_other_skills_and_current_directory(tmp_path, monkeypatch):
    package = tmp_path / "site-packages" / "hscredit"
    monkeypatch.setattr(sources, "__file__", str(package / "web" / "assistant_skill_sources.py"))
    monkeypatch.chdir(ROOT)
    with pytest.raises(ValueError, match="缺少内置技能资源"):
        sources.get_skill_sources()
    for path in sources.SKILL_FILES:
        destination = package / "resources" / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, destination)
    personal = package / "resources" / "skills" / "personal"
    personal.mkdir()
    (personal / "SKILL.md").write_text("不得加载其他技能", encoding="utf-8")
    result = sources.get_skill_sources()
    assert tuple(result) == sources.SKILL_NAMES
    assert "capabilities" in result["hscredit"]["operations"]


@pytest.mark.parametrize("invalid", ["缺失操作参考", "名称不符"])
def test_invalid_bundled_skill_does_not_fall_back_to_source_tree(tmp_path, monkeypatch, invalid):
    monkeypatch.setattr(sources, "__file__", str(tmp_path / "hscredit" / "web" / "assistant_skill_sources.py"))
    folder = tmp_path / "hscredit" / "resources" / "skills" / "hscredit"
    shutil.copytree(ROOT / "skills" / "hscredit", folder)
    if invalid == "缺失操作参考":
        (folder / "references" / "operations.md").unlink()
    else:
        (folder / "SKILL.md").write_text("---\nname: personal\ndescription: 其他技能\n---\n正文", encoding="utf-8")
    with pytest.raises(ValueError, match="内置技能 hscredit"):
        sources.get_skill_sources()
