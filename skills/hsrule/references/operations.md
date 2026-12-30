# hsrule 操作

共同输入使用 `inputs.data`。规则可以是字符串、带 `expr` 和 `name` 的对象、`{"input":"已声明的规则对象"}` 或多条规则的列表。

| 操作 | 参数 | 产物 |
|---|---|---|
| `rule_report` | `rules`，可选 `prior_rules`、`amount`、`long_format` | 一个 Excel，每条规则一个工作表 |
| `ruleset_analysis` | `rules`，可选 `amount`、`long_format`、`n_jobs` | 规则集效果表 |
| `rule_swap_analysis` | `score` 和换入 `rules_in`、换出 `rules_out`、基准 `rules_base` 中实际需要的规则，提供目标或逾期口径 | 置换过程、结果等工作表 |
| `rule_flow_report` | `rules`，`mode` 默认 `serial`，可选 `parallel`，按需传 `date`、`freq`、`group` 和 `n_jobs` | 流转与命中汇总表 |

## 多规则及多标签

```json
{
  "version": "1", "operation": "rule_report",
  "inputs": {"data": {"kind": "file", "path": "examples/hscredit_yyp.xlsx"}},
  "parameters": {
    "rules": [
      {"name": "低分", "expr": "衡枢鉴真分老客版 < 600"},
      {"name": "多头", "expr": "近六个月非银多头机构数 > 4"}
    ],
    "overdue": ["MOB1"], "dpds": [7, 3, 0], "overdue_operator": ">",
    "amount": "放款金额"
  },
  "output": {"directory": "outputs", "name": "规则分析"}
}
```

前三项操作用 `target` 指定目标，或用 `overdue` 与 `dpds` 生成标签，两种方式互斥。`overdue_operator` 支持 `>`、`>=`、`<`、`<=`，默认 `>`。逾期口径回执列出比较符、剔灰配置和实际标签组合。`handle_missing_target` 可选 `drop`、`positive`、`negative`、`raise`。置换分析可用 `inputs.reference_data`、`inputs.bin_table` 或 `inputs.original_pass` 传入参考数据、分箱表或原始决策。

规则流只计算命中与流转。用 `{"rules":["衡枢鉴真分老客版 < 600","近六个月非银多头机构数 > 4"],"mode":"parallel","date":"放款时间","group":"商品类别"}` 作为 `parameters` 即可生成分组报告。
