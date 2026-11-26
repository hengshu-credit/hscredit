# 数据合并算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 横向拼接 `merge_frames`

按业务键横向补充字段，适用于主表关联客户属性。

- 输入　`left` → `left`。`right` → `right`。接收 数据表
- 输出　数据表

同名键用 on，异名键成对设置 left_on 和 right_on。右表一键多行会扩展结果行数。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `how` | `'inner'` | inner 只保留匹配行。left 保留全部左表记录。outer 保留两侧记录。 可选 inner、left、right、outer。 |
| `on` | `[]` | 两表同名的关联列，可按顺序填写复合键。 |
| `left_on` | `[]` | 左表异名键，按位置与 right_on 配对。 |
| `right_on` | `[]` | 右表异名键，数量与 left_on 相同。 |
| `suffixes` | `('_x', '_y')` | 两侧重名的非键字段分别追加的后缀。 |

**调用示例**

```python
attributes = data[['用户编码', 'age_year']].drop_duplicates('用户编码')
joined_data = flow.merge_frames(data[['用户编码', 'loan_amt']], attributes, on=['用户编码'], how='left')
```

## 纵向拼接 `concat_frames`

按行追加两张表，左表记录排在右表之前。

- 输入　`left` → `left`。`right` → `right`。接收 数据表
- 输出　数据表

join='inner' 取共同列，'outer' 保留两侧全部字段并补空值。检查两个输入是否包含相同记录。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `join` | `'outer'` | inner 取共同列，outer 取两侧并集，left 或 right 沿用一侧的列。 可选 inner、left、right、outer。 |

**调用示例**

```python
stacked_data = flow.concat_frames(left=train, right=test, join='inner')
```

## 自定义数据合并 `custom_merge`

连接左右两张表，字段与左表不同时请声明输出字段。

- 输入　`left` 左数据表（数据表）。`right` 右数据表（数据表）
- 输出　`out` 合并数据表（数据表）

在右栏保留入口签名 def run(left, right):，按端口返回约定的 Python 对象。 改变表结构时，在节点中填写完整输出字段。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `code` | 见节点编辑器 | 使用本类别预定义的 run 签名，完整示例见下方。 |
| `output_columns` | `[]` | 输出字段 |

**调用示例**

```python
code = """def run(left, right):
    import pandas as pd
    return pd.concat([left, right], ignore_index=True)
"""
result = custom.run_operator('custom_merge', code, left=train, right=test)
```
