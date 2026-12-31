# hscredit 总入口操作

Excel 写入默认使用 `hsexcel`。查询 `capabilities` 时省略 `parameters.skill` 或指定 `hsexcel`，即可从 `summary.excel` 读取默认操作、默认主题色及色卡。

`capabilities` 只读查询独立版 Python 注册表。公众号写作直接使用 `$hswriter`，它不在 Python 操作白名单中。省略 `parameters.skill` 时返回全部已登记的技能及操作。指定 `hsmodel`、`hsselect` 或 `hsviz` 时还返回模型、筛选器或绘图白名单。可选模型能否实际运行还取决于所在环境的依赖。

```json
{"version":"1","operation":"capabilities","parameters":{"skill":"hsviz"}}
```

将请求保存为 UTF-8 JSON，在本技能目录执行 `python scripts/run.py 请求.json`。操作名取自 `summary.skills`，上述示例的绘图名取自 `summary.plot`。工作台使用 `hscredit_skills` 发现当前工具，通过 `section=operations` 查独立版说明。
