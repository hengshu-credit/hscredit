# 数据获取算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## pandas 数据表 `pandas_frame`

将已登记的 DataFrame 或上传表格作为流程起点。

- 输入　无上游端口
- 输出　数据表

在取数面板选定数据集及版本。多来源流程分别保存各自的快照。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `dataset_id` | `''` | 数据集标识 |
| `revision` | `1` | 快照版本 |
| `acquisition` | 见节点初始配置 | 用于重新取数的类型、文件名、SQL 或格式等信息。 |

**调用示例**

```python
source_data = sources.read_snapshot(workspace, asset['id'], asset['revision'])
```

## Pickle 数据表 `load_pickle`

读取可信的本地 Pickle，并将表格登记为可重放快照。

- 输入　无上游端口
- 输出　数据表

在取数面板选择文件并确认来源。回放默认读快照。刷新来源时使用原文件或 HSCREDIT_FLOW_FILE。

底层 API　`hscredit.utils.io.load_pickle`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `dataset_id` | `''` | 数据集标识 |
| `revision` | `1` | 快照版本 |
| `acquisition` | 见节点初始配置 | 用于重新取数的类型、文件名、SQL 或格式等信息。 |

**调用示例**

```python
source_data = sources.read_snapshot(workspace, asset['id'], asset['revision'], source='load_pickle',
                                    acquisition={'filename': 'loans.pkl'})
```

## 衡枢内置数据集 `load_datasets`

用内置数据集建立训练或演示流程。

- 输入　无上游端口
- 输出　数据表

builtin 决定刷新时读取的数据集。登记后使用同一快照版本验证模型。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `dataset_id` | `''` | 数据集标识 |
| `revision` | `1` | 快照版本 |
| `acquisition` | 见节点初始配置 | 用于重新取数的类型、文件名、SQL 或格式等信息。 |

**调用示例**

```python
source_data = sources.load_datasets('hscredit_dataset')
```

## 链接下载 `download_table`

下载 HTTP(S) 表格并登记快照，适用于按文件发布的渠道数据。

- 输入　无上游端口
- 输出　数据表

配置 GET 或 POST、请求头和请求体。下载后可用本机 Python 或 Bash 将原始文件转换为 CSV、Excel 或 Parquet，再按输出文件读取。脚本的前两个参数是输入和输出路径。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `dataset_id` | `''` | 数据集标识 |
| `revision` | `1` | 快照版本 |
| `acquisition` | 见节点初始配置 | 用于重新取数的类型、文件名、SQL 或格式等信息。 |

**调用示例**

```python
source_data = sources.read_snapshot(workspace, asset['id'], asset['revision'], source='download_table')
```

## 数据库直连 `query_database`

执行 SQL 或 NoSQL 只读查询，将文档、键值或图查询结果作为表格传给下游节点。

- 输入　无上游端口
- 输出　数据表

先在右栏测试连接再取数。快照可离线回放。重新查询时从 HSCREDIT_FLOW_DB_CONNECTION 读取连接配置。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `dataset_id` | `''` | 数据集标识 |
| `revision` | `1` | 快照版本 |
| `acquisition` | 见节点初始配置 | 用于重新取数的类型、文件名、SQL 或格式等信息。 |

**调用示例**

```python
source_data = sources.read_snapshot(workspace, asset['id'], asset['revision'], source='query_database',
                                    acquisition={'sql': 'SELECT age_year, loan_amt FROM loans'})
```

## 图数据集 `graph_dataset`

读取已登记的图快照。

- 输入　无上游端口
- 输出　带任务的图数据集

选择图数据资产，也可以在数据管理导入图 JSON。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `dataset_id` | `''` | 数据集标识 |
| `revision` | `1` | 快照版本 |
| `acquisition` | 见节点初始配置 | 用于重新取数的类型、文件名、SQL 或格式等信息。 |

**调用示例**

```python
graph = sources.read_snapshot(workspace, asset['id'], asset['revision'], source='graph_dataset')
```

## 自定义数据获取 `custom_source`

在节点属性选定输入快照，run(frame) 对其副本取数或加工。

- 输入　任务输入快照传给 `frame`
- 输出　`out` 数据表（数据表）

在右栏保留入口签名 def run(frame):，按端口返回约定的 Python 对象。 改变表结构时，在节点中填写完整输出字段。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `code` | 见节点编辑器 | 使用本类别预定义的 run 签名，完整示例见下方。 |
| `output_columns` | `[]` | 输出字段 |
| `dataset_id` | `''` | 输入快照 |
| `revision` | `1` | 快照版本 |

**调用示例**

```python
code = """def run(frame):
    return frame.copy()
"""
result = custom.run_operator('custom_source', code, frame=data)
```
