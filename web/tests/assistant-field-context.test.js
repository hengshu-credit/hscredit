import assert from 'node:assert/strict'
import {test} from 'node:test'
import {apply} from '../../hscredit/resources/assistant/plugin/index.js'

const name = 'mcp__hscredit__hscredit_fields'
const rows = [
  {字段: '评分', 中文名: '', 类型: '数值', 缺失数: 0, 唯一值数: 4, 用途: ''},
  {字段: 'MOB1', 中文名: '逾期"天数"', 类型: '数值', 缺失数: 1, 唯一值数: 2, 用途: '仅作标签'},
]
const receipt = {数据版本: 3, 样本数: 5, 字段数: 9, 匹配数: 5, 页码: 2, 字段列表: rows}
const content = value => [{type: 'text', text: JSON.stringify(value)}]

async function plugin(config) {
  const hooks = {}
  await apply({provide() {}, inject() {}, on(key, fn) { hooks[key] = fn }}, config)
  return async (decision, exec = {}, result = {}) => {
    let count = 0
    const reply = await hooks['tools/post-execute']({name, ...exec}, {isError: false, content: content(receipt), ...result},
      async () => { count++; return decision })
    assert.equal(count, 1)
    return reply
  }
}

test('工作区和绑定表格的字段目录只发一次表头，模型可还原全部字段及分页信息', async () => {
  for (const config of [{referenced: ['hscredit_fields']}, {bound: true}]) {
    const run = await plugin(config)
    const decision = {kind: 'accept', additionalContexts: [{text: '保留原有提示'}]}
    const original = content(receipt)
    const result = await run(decision, {}, {content: original})
    assert.equal(result.additionalContexts, decision.additionalContexts)
    assert.deepEqual(original, content(receipt))
    assert.equal(result.content[0].type, 'text')
    assert.ok(result.content[0].text.length < original[0].text.length)
    const {列顺序, 字段列表, ...meta} = JSON.parse(result.content[0].text)
    assert.deepEqual(列顺序, Object.keys(rows[0]))
    const restored = 字段列表.map(row => Object.fromEntries(列顺序.map((key, index) => [key, row[index]])))
    assert.deepEqual({...meta, 字段列表: restored}, receipt)
  }
})

test('保留程序嵌套调用、其他工具、取消和下游插件的决定', async () => {
  const run = await plugin({bound: true})
  const accept = {kind: 'accept'}
  for (const exec of [{parent: {}}, {name: 'mcp__other__hscredit_fields'}, {signal: AbortSignal.abort()}]) {
    assert.equal(await run(accept, exec), accept)
  }
  for (const decision of [{kind: 'block'}, {...accept, content: []}, {...accept, value: null}]) {
    assert.equal(await run(decision), decision)
  }
})

test('失败、非标准、无节省和已有表头的字段回执保持原样', async () => {
  const run = await plugin({bound: true})
  const accept = {kind: 'accept'}
  for (const result of [
    {isError: true}, {content: [{type: 'text', text: '{'}]}, {content: [{type: 'image'}]},
    {content: [...content(receipt), ...content(receipt)]}, {content: content({...receipt, 列顺序: []})},
  ]) assert.equal(await run(accept, {}, result), accept)
  for (const 字段列表 of [[], [rows[0]], [rows[0], null], [rows[0], {...rows[1], 新列: 1}],
    [{字段: '甲'}, {字段: '乙'}], [rows[0], {不同: 1}]]) {
    assert.equal(await run(accept, {}, {content: content({...receipt, 字段列表})}), accept)
  }
})
