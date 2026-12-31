"""读取随 HSCredit 发布的技能说明，不扫描工作区或个人技能目录。"""

from functools import lru_cache
from pathlib import Path

# 构建时由 setup.py 直接读取。保持纯标准库依赖，避免构建阶段导入建模库。
SKILL_NAMES = ("hscredit", "hsbin", "hsreport", "hsmodel", "hsrule", "hsselect", "hsviz", "hsexcel", "hswriter")
SKILL_FILES = tuple(Path("skills") / name / file for name in SKILL_NAMES for file in ("SKILL.md", "references/operations.md"))


def _source_root():
    package = Path(__file__).resolve().parents[1]
    bundled = package / "resources" / "skills"
    if bundled.is_dir():
        return bundled
    # 仅源码和开发安装使用项目根目录。不能回退到进程当前目录或 site-packages 中的其他技能包。
    if (package.parent / "pyproject.toml").is_file() and (package.parent / "setup.py").is_file():
        return package.parent / "skills"
    raise ValueError("缺少内置技能资源，请重新安装 HSCredit")


@lru_cache(maxsize=1)
def _sources(root):
    result = {}
    for name in SKILL_NAMES:
        folder = root / name
        try:
            source = (folder / "SKILL.md").read_text(encoding="utf-8")
            operations = (folder / "references" / "operations.md").read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            raise ValueError(f"无法读取内置技能 {name} 的说明或操作参考，请重新安装 HSCredit") from None
        # 仓库的头部只有 name 和单行 description。按首个冒号分隔，保留说明文字中的标点。
        header, _, body = source.partition("\n---\n")
        fields = {}
        for line in header.splitlines()[1:]:
            key, _, value = line.partition(":")
            fields[key] = value.strip()
        if not header.startswith("---\n") or fields.get("name") != name or not fields.get("description") or not body.strip() or not operations:
            raise ValueError(f"内置技能 {name} 的说明或操作参考格式不正确")
        result[name] = {"description": fields["description"], "body": body.strip(), "operations": operations}
    return result


def get_skill_sources():
    """按内置目录返回各技能的原始描述、Markdown 正文及操作参考。"""
    return {name: dict(item) for name, item in _sources(_source_root()).items()}
