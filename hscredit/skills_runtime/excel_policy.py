"""HSCredit 技能写入 Excel 的工作簿级主题约定。"""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import replace

from ..utils.colors import PRIMARY_COLORS
from .errors import SkillExecutionError

# 与 docs/assets/brand/hscredit-color-card.svg 的 data-swatch 一一对应。
# 分箱条件色、图表色阶及其浅色衍生值不作为工作簿主题。
THEME_COLORS = (
    PRIMARY_COLORS[0],
    "#F76E6C",
    "#BADC58",
    "#E52DD0",
    "#E52B88",
    "#EF4638",
    "#D4145A",
    "#C00000",
    "#EC2D59",
    "#FF8BCE",
    "#C56CF0",
    "#FD79A8",
    "#FE7715",
    "#E15F41",
    "#ED4C67",
)


def normalize_theme_color(value=None):
    """返回 ExcelWriter 使用的六位十六进制色值。"""
    if value is None or (isinstance(value, str) and value.lower() == "default"):
        return THEME_COLORS[0][1:]
    if isinstance(value, str):
        color = value.upper().removeprefix("#")
        if "#" + color in THEME_COLORS:
            return color
    raise ValueError("Excel 主题色请用 default 或衡枢色卡中的颜色：" + "、".join(THEME_COLORS))


def _settings(request):
    """兼容历史写入器和表块选项，不修改调用者的嵌套字典。"""
    params = dict(request.parameters)
    colors = set()

    def extract(options, field):
        if "theme_color" in options:
            try:
                colors.add(normalize_theme_color(options.pop("theme_color")))
            except ValueError as exc:
                raise SkillExecutionError(code="SCHEMA_INVALID", message=str(exc), field=field) from None

    extract(params, "parameters.theme_color")
    if isinstance(params.get("writer_params"), Mapping):
        params["writer_params"] = dict(params["writer_params"])
        extract(params["writer_params"], "parameters.writer_params.theme_color")
    if request.skill == "hsexcel" and isinstance(params.get("blocks"), list):
        blocks = []
        for index, block in enumerate(params["blocks"]):
            if isinstance(block, Mapping) and isinstance(block.get("options"), Mapping):
                block = {**block, "options": dict(block["options"])}
                extract(block["options"], f"parameters.blocks[{index}].options.theme_color")
            blocks.append(block)
        params["blocks"] = blocks
    if len(colors) > 1:
        raise SkillExecutionError(code="SCHEMA_INVALID", message="同一工作簿只能使用一种主题色，请统一 theme_color", field="parameters.theme_color")
    return replace(request, parameters=params), next(iter(colors), normalize_theme_color())


@contextmanager
def excel_scope(request):
    """在领域操作开始前确定主题，报告内部创建的写入器也继承同一设置。"""
    if request.skill not in {"hsexcel", "hsbin", "hsselect", "hsmodel", "hsrule", "hsreport"}:
        yield request, None
        return

    from ..excel.writer import workbook_theme

    normalized, color = _settings(request)
    with workbook_theme(color):
        yield normalized, color
