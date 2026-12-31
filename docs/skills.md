# Agent Skills

hscredit 提供可被 AI Agent 发现和调用的 Skills。Agent 负责理解分析目标、组装数据与参数，
计算类技能校验请求、调用真实 hscredit API，交付 Excel、图片、JSON 或可复用制品。写作技能由对话模型根据材料直接完成。

当前提供九个可独立安装的技能。

| Skill | 适用任务 | 主要产物 |
|:---|:---|:---|
| `$hsbin` | 变量分箱、分箱统计、效率评估、分箱器拟合与分箱图 | Excel、PNG/SVG、规则 JSON、分箱器 artifact |
| `$hsreport` | 特征分析、模型评估和策略迭代完整报告 | 多 Sheet Excel 报告及报告图片 |
| `$hscredit` | 查询操作、模型、筛选器及绘图白名单 | 能力目录摘要 |
| `$hsmodel` | 模型训练、调参、Loss、评分卡、校准和解释 | 模型/tuner artifact、预测和解释表 |
| `$hsrule` | Rule、RuleFlow、规则报告和 Swap 分析 | 规则分析 Excel |
| `$hsselect` | 无标签筛选、单一逾期口径、监督筛选及组合筛选 | 选中特征 Excel、JSON 报告 |
| `$hsviz` | 模型、评分、策略、稳定性、图数据和树图 | 静态 PNG/SVG 或交互式 HTML |
| `$hsexcel` | 各类 Excel 的创建、写入、另存、模板追加、单元格修改、公式及多表排版 | 样式 Excel |
| `$hswriter` | 金融风控公众号风格研究、提纲、写作、改稿与审校 | 中文文章或提纲，支持 Article Studio 楷体红 Markdown |

其他尚未拆分为独立 Skill 的方向见 `skills/ROADMAP.md`。

独立版和工作台使用不同的输入。独立版可接收已授权的文件或同进程对象。工作台通过当前会话的引用读取指定数据版本，按[工作台工具说明](platform.md)调用。工作台还提供 `/hsflow` 创建和校验画布、`/hsguide` 查用法和 Python 签名。

查询八个 Python 技能时，使用 `hscredit` 的 `capabilities` 操作。省略 `parameters.skill` 查看全部操作，指定 `hsmodel`、`hsselect` 或 `hsviz` 还会返回 `model`、`selector` 或 `plot` 的允许值。具体环境中的可选依赖可能不同。

计算类技能需要 Python 3.9–3.15 及其标准库 `venv` 和 `ensurepip`。安装器和启动器可在仓库外运行。首次准备需要联网访问 GitHub 和 Python 包索引。这八个技能共用 `runtime.json` 中固定的官方提交和归档 SHA256，pip 在安装前校验下载内容。运行时装入用户缓存，工作目录中的同名 Python 包不会替代它。

普通文件请求保留默认隔离模式。显式选择 `environment.mode="current"` 时使用当前解释器已安装的版本，适用于开发调试。主题看板通过 `hscredit dashboard` 启动，原生透视表通过 `ExcelWriter` Python API 创建。

## 两种技术路线

两条路线都能造工具，区别在于从哪里开始：**模型驱动先设计**，强模型参考知识库提出做法，根据验收反馈迭代；**工具驱动先复用**，已有工具按说明调用，有缺口时再由模型补建、验证。

[![Agent Skills 两条技术路线对照：模型驱动的验收迭代，以及工具驱动的复用与补建分支](assets/brand/agent-skills-routes.png)](assets/brand/agent-skills-routes.svg)

## 安装 Skills

### 独立安装和升级

拿到包含 `install.py` 和九个技能目录的独立包后，在解压目录运行以下命令。它预先安装基础和调参依赖，通过导入检查后才发布技能文件。只复制单个计算类技能目录时，首次调用也会自动创建运行环境。

```bash
python install.py --suite hscredit --prepare
```

如已安装旧版，运行 `python install.py --suite hscredit --upgrade --prepare`。安装器会将选中的旧版移到技能目录旁的 `skill-backups`，成功后显示备份路径。默认遇到重名目录时停止。工作台内置技能随平台升级。

从 Git 仓库根目录运行时将 `install.py` 写为 `skills/install.py`。也可以只安装所需技能。

```bash
python skills/install.py --skills hsbin
python skills/install.py --skills hsreport
python skills/install.py --skills hsmodel
python skills/install.py --skills hsrule
python skills/install.py --skills hsselect
python skills/install.py --skills hsviz
python skills/install.py --skills hsexcel
python skills/install.py --skills hswriter
```

指定 Agent 的 Skills 目录：

```bash
python skills/install.py --skills hsbin hsreport --target-dir /path/to/agent/skills
```

未指定 `--target-dir` 时，安装器优先使用 `$CODEX_HOME/skills`，否则使用
`~/.codex/skills`。更新前可用 `--target-dir` 指向独立测试目录验证。

安装完成后，在 Agent 的下一轮对话中调用 Skill。

### 让 Agent 从 GitHub 安装

支持从 GitHub 路径安装 Skill 的 Agent，可以直接接收以下任务：

```text
请从 GitHub 仓库 hengshu-credit/hscredit 的 main 分支安装：
skills/hscredit
skills/hsbin
skills/hsreport
skills/hsmodel
skills/hsrule
skills/hsselect
skills/hsviz
skills/hsexcel
skills/hswriter
```

也可以只安装需要的目录：

```text
请安装 hengshu-credit/hscredit 中的 skills/hsbin。
```

公开仓库可直接下载；私有仓库需要 Agent 已具备相应 Git 凭证或访问令牌。Skill 目录是独立安装单位，
每个目录都包含 `SKILL.md` 和操作参考。计算类技能另附请求 Schema 和启动脚本。

### OpenAI 项目 Skills API

OpenAI Skills API 支持以文件目录集合或 ZIP 创建 Skill，并提供独立的 Skill ID 和版本管理。
发布时分别上传每个 `skills/<skill-name>` 目录，不要把多个目录合并成一个不可区分的 Skill。

参考 [OpenAI Skills API](https://developers.openai.com/api/reference/python/resources/skills/methods/create)。

## 在 Agent 中调用

### 公众号写作

`$hswriter` 在当前对话里使用衡枢风控实验室的写作方法。独立安装时无需预建 Python 环境，也无需下载旧文章。AI 工作台输入 `/hswriter`，可以直接附上已有汇总表、脱敏截图或文稿。

- 研究阶段可以问“$hswriter 这份回测适合讲哪一次规则调整？先列判断依据和缺少的素材，不写正文。”
- 成稿阶段可以问“$hswriter 根据已核实的回测表写一篇给策略同学看的文章。用同一批订单讲清新增命中与规模代价，按 Article Studio 公众号·楷体红排版。”
- 校对时可以问“$hswriter 核对文稿和附表里的件数、金额、分母及百分点，只标出疑点和建议改法。”

写稿无需选择数据集。需要补算时，用相应专业技能取得汇总结果后再写。默认在对话内交付，不自动保存或发布。写作技能不提供 Python JSON 操作，`capabilities` 只查询计算类技能。

### 分箱分析

直接描述数据位置、字段角色、分析目标和输出要求：

```text
$hsbin 读取 data/credit.xlsx 的“建模样本”工作表，
对 score 和 age 按 target 做等频分箱，最多 5 箱，
生成分箱统计 Excel 和分箱图，保存到 outputs/。
```

```text
$hsbin 使用训练好的 outputs/binner.joblib，
把 data/oot.parquet 转换为 WOE，制品是可信的，
结果保存为 outputs/oot_woe.xlsx。
```

Agent 会根据任务选择 `feature_bin_stats`、`optimal_binning_fit`、`bin_plot` 等具体操作。
已有分箱表可直接用 `$hsexcel` 编排，单独绘制模型或评分曲线可用 `$hsviz`。

### 完整报告

```text
$hsreport 读取 data/credit.xlsx，使用 target 作为坏样本标签，
分析 score、age 和 debt_ratio，按 apply_date 查看月度趋势，
生成完整特征分析报告并保存为 outputs/特征分析报告.xlsx。
```

```text
$hsreport 使用可信模型 artifacts/model.joblib，
对 train.parquet 和 oot.parquet 生成模型报告，
目标字段是 target，不显示控制台报告，结果保存到 outputs/。
```

```text
$hsreport 分析规则“score < 560”和“age < 25”，
同时输出订单与 amount 金额口径、按 apply_date 的月度稳定性，
生成策略迭代报告。
```

`$hsreport` 只提供以下完整报告入口：

- `auto_feature_analysis`
- `auto_model_report`
- `swap_out_report`

### 组合 Excel 工作簿

在能自动发现技能的宿主中，`hsexcel` 默认承接各行业的 Excel 写入和保存。无需指定技能名或提供风控数据。其他 AI 宿主可将 `skills/hsexcel/references/host-instructions.md` 中的规则放入自己的项目指令。安装器不改写全局指令。只允许一个写入通道时，宿主需要在工具权限中将 Excel 写入限定到该入口。仅安装技能无法阻止其他模型使用宿主开放的脚本或文件工具。

独立版可直接传入 `kind="table"` 的列名和行数据，用 `parameters.template` 引用已有工作簿，用 `parameters.cells` 更新单元格或显式写公式。普通字符串按原文保存。工作台使用 `hscredit_export_workbook` 的 `table` 块生成新文件，保持原有数据访问边界。

所有技能的 Excel 输出默认使用主题蓝 `#2639E9`。指定颜色时只接受[品牌色卡](assets/brand/hscredit-color-card.svg)中的 15 个实色，独立版用 `parameters.theme_color`，工作台工具用顶层 `theme_color`。指标色阶与主题分别处理。已有模板保留原有内容的样式，新增表格使用本次主题。完整分析报告沿用原引擎生成目录和图表，并与普通工作簿共用发布前回读流程。

```text
$hsexcel 把目录.csv 和分析结果.xlsx 中的“统计”按上下顺序放在总览页，
再把“字段”写入字段明细页。保留百分比格式，导出一份 Excel。
```

使用 `workbook` 一次交付全部表格。默认按输入名分表。混排时按顺序填写 `parameters.blocks`。每块用 `input` 选择输入，用 `sheet_name` 指定工作表，用 `title` 和 `options` 设置标题和样式。同名工作表自动纵向追加并留空一行。平台数据集总览可直接在[本机工作台](platform.md)中使用 `/hsexcel`。

## 数据输入

### 文件输入

文件模式适合普通 Chat、CLI 和独立 Agent 进程：

| 格式 | 配置 |
|:---|:---|
| CSV | 可指定 `encoding` 和 `separator` |
| XLSX | 可指定 `sheet_name` |
| Parquet | 默认由基础依赖 `pyarrow` 支持 |
| hscredit/joblib artifact | 必须显式声明 `trusted=true` |

Pickle 和 joblib 反序列化可能执行代码。只对自己生成或已经验证来源的制品使用可信模式。

### 同进程对象

Python、Notebook 或常驻 Agent 可以把 `DataFrame`、模型或分箱器放入对象注册表：

```python
from hscredit.skills_runtime import execute_skill

request = {
    "version": "1",
    "operation": "feature_bin_stats",
    "inputs": {"data": {"kind": "object_ref", "ref": "data:train"}},
    "parameters": {
        "feature": "score",
        "target": "target",
        "method": "quantile",
        "max_n_bins": 5,
        "n_jobs": 1,
    },
    "output": {
        "directory": "outputs",
        "name": "score_stats",
        "overwrite": False,
    },
    "environment": {"mode": "current", "install_missing": False},
}

result = execute_skill("hsbin", request, objects={"data:train": train_df})
```

`object_ref` 只存在于当前 Python 进程，不能自动传入新的隔离解释器。缺少依赖时，先把对象保存为可信
artifact，或者在用户明确同意后使用当前环境安装。

## 运行环境

默认 `environment.mode` 是 `isolated`：

1. Skill 在用户缓存目录创建专用 venv。
2. 安装 hscredit 及该版本执行当前操作所需的扩展。
3. 后续请求按 Python 版本、归档地址与校验值、依赖组复用缓存。已预装扩展的环境也可以执行基础操作。只允许使用已有缓存时设置 `"install_missing": false`。

文件路径以执行命令时的目录为准。运行 `python /path/to/hsmodel/scripts/run.py --prepare --tune --boost` 可预装调参和 Boosting 依赖。在默认隔离模式下，选择对应的训练模型也会按需安装扩展。安装其他工具生成的模型制品所需的可选依赖时，应先确认模型来源和类型。

首次运行需要创建环境和安装依赖，耗时通常明显高于后续复用。Skill 不接受请求提供的任意包名、
包索引或 Git URL。

只有用户明确要求修改当前代码环境时，才使用：

```json
{
  "environment": {
    "mode": "current",
    "install_missing": true
  }
}
```

## 高级：手工 JSON 调用

普通 Agent 使用时不需要手写 JSON。调试、自动化或其他 Agent 适配器可以直接运行 Skill launcher。

`hsbin` 请求示例：

```json
{
  "version": "1",
  "operation": "feature_bin_stats",
  "inputs": {
    "data": {"kind": "file", "path": "data/credit.csv"}
  },
  "parameters": {
    "feature": ["score", "age"],
    "target": "target",
    "method": "quantile",
    "max_n_bins": 5,
    "n_jobs": 1
  },
  "output": {
    "directory": "outputs",
    "name": "变量分箱统计",
    "overwrite": false
  },
  "environment": {"mode": "isolated", "reuse": true}
}
```

```bash
python skills/hsbin/scripts/run.py request.json
```

launcher 输出一个 JSON 信封：

- `status`：执行状态。
- `summary`：行列信息、数据集名称或报告结束位置等紧凑摘要。
- `artifacts`：Excel、图片、JSON 或制品的绝对路径。
- `warnings`：非阻断警告。
- `environment`：实际 Python、hscredit 版本和 extras。

## 常见错误

| 错误码 | 含义 | 处理方式 |
|:---|:---|:---|
| `SCHEMA_INVALID` | 请求字段或参数不符合契约 | 检查对应 Skill 的 `schemas/request.schema.json` |
| `OPERATION_NOT_ALLOWED` | Skill 不支持该操作 | 改用已登记操作或正确的 Skill |
| `INPUT_NOT_FOUND` | 文件、工作表或对象引用不存在 | 检查路径、Sheet 名和对象注册表 |
| `COLUMN_MISSING` | 分析所需字段缺失 | 明确特征、目标、日期和金额字段 |
| `ARTIFACT_UNTRUSTED` | 未授权加载 pickle/joblib | 验证来源后显式设置 `trusted=true` |
| `ARTIFACT_EXISTS` | 输出文件已存在 | 更换名称，或明确设置 `overwrite=true` |
| `OBJECT_REF_REQUIRES_CURRENT_ENV` | 命令行无法获取进程内对象 | 在同一进程调用 `execute_skill` 或先保存可信制品 |
| `DEPENDENCY_INSTALL_FAILED` | 隔离依赖安装失败 | 检查网络、Python 版本和精简后的 pip 日志 |

## 查看完整操作契约

八个 Python 技能使用相同的目录结构。将 `<技能名>` 换成上表中的名称（不含美元符号），在 `skills/<技能名>/references/operations.md` 查看输入和产物，在 `skills/<技能名>/schemas/request.schema.json` 查看请求结构。

安装后可用 `capabilities` 核对操作清单。若旧技能的说明或操作落后，请用新版安装器加 `--upgrade --prepare` 更新。预建回执提供实际解释器位置和所用提交号。单凭 Python 包版本号无法区分同版本的不同提交。
