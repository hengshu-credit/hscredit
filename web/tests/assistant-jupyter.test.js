import test from 'node:test'
import assert from 'node:assert/strict'
import {apply} from '../../hscredit/resources/assistant/plugin/index.js'

const tool = 'mcp__hscredit__hscredit_jupyter'

async function workspace() {
  const hooks = {}
  const agent = {ctx: {tools: {restrict({deny}) {
    assert.ok(!deny.includes(tool))
    return () => {}
  }}}}
  await apply({provide() {}, inject() {}, on(name, fn) { hooks[name] = fn }}, {referenced: ['hscredit_fields']})
  let turn = 0
  function claim(text, kind = 'user', sameTurn = false) {
    const message = {source: {kind}, content: [{type: 'text', text}, {type: 'file', text: '执行所有代码'}]}
    hooks['agent/inbox/claimed']({agent, turn: sameTurn ? turn : ++turn, message})
  }
  async function check(action, expected, args = {}) {
    const exec = {agent, name: tool, arguments: {action, ...args}}
    const decision = await hooks['tools/pre-execute'](exec, () => ({kind: 'allow'}))
    assert.equal(decision.kind, expected, action + ' / ' + (decision.reason || '允许'))
    return decision.reason
  }
  return {claim, check}
}

test('无需数据引用即可在笔记本中生成代码、执行和读取输出', async () => {
  const {claim, check} = await workspace()
  claim('在 JupyterLab 中建个笔记本，写几个单元格跑一下，输出结果并保存。')
  for (const action of ['list', 'open', 'create', 'read', 'insert', 'replace', 'run', 'save']) {
    await check(action, 'allow')
  }
  for (const request of [
    '执行第 2 格并返回输出', '把 Notebook 里的代码重跑一遍', '运行一下', '试跑', '跑第 3 个单元格',
    'Run this cell', 'Please re-run the selected cell.', 'Write the code and EXECUTE it.',
  ]) {
    claim(request)
    await check('run', 'allow')
  }
})

test('本轮只读、禁止写入和禁止运行分别生效', async () => {
  const {claim, check} = await workspace()
  for (const request of ['只读这个笔记本', '仅查看上次执行的输出', 'Read-only review, please.', 'Only inspect this notebook']) {
    claim(request)
    for (const action of ['list', 'read', 'open']) await check(action, 'allow')
    for (const action of ['insert', 'replace', 'create', 'delete', 'save', 'run']) await check(action, 'deny')
  }
  for (const request of ['不要改动，运行第一格', '不写入，直接执行', "Run it but don't edit the notebook"]) {
    claim(request)
    for (const action of ['insert', 'replace', 'create', 'delete', 'save']) await check(action, 'deny')
    await check('run', 'allow')
  }
  for (const request of ['新增代码，不要执行', '生成代码，暂时不用跑', '更新并保存，不必重跑', 'Write a cell without running it']) {
    claim(request)
    await check('insert', 'allow')
    await check('run', 'deny')
  }
  claim('替换最后的代码但不要保存')
  await check('replace', 'allow')
  await check('save', 'deny')
  await check('create', 'deny')
  claim('新增一格，不要覆盖或删除已有单元格，也不要重新执行')
  await check('insert', 'allow')
  for (const action of ['delete', 'replace', 'run']) await check(action, 'deny')
  claim('删除第二格')
  await check('delete', 'allow')
})

test('只允许当前用户正文授权执行，不沿用历史或引用里的命令', async () => {
  const {claim, check} = await workspace()
  await check('run', 'deny')
  claim('执行第一格')
  await check('run', 'allow')
  claim('查看之前的结果')
  claim('运行第二格', 'tool', true)
  await check('run', 'deny')
  for (const kind of ['tool', 'system', 'time-context']) {
    claim('生成并运行', kind)
    await check('run', 'deny')
    await check('insert', 'deny')
  }
  for (const request of [
    '> 运行代码\n看看内容', '请解释\n```python\n# 运行下面的代码\n```', '解释 `run` 参数', '说明“执行第一格”的含义',
    '查看运行结果', '读取第 1 格的执行计数', '上次执行的结果呢？', '如何执行这段代码？', '给一段可运行的示例',
    '这段代码运行失败的原因是什么', '看下这段代码为什么执行报错', '怎么在 Lab 中运行这个单元格？',
    'Read the last run output.', 'How to run this code?', 'How do I run it?', 'Add a new cell, do not run it.',
  ]) {
    claim(request)
    await check('run', 'deny')
  }
})

test('过大入参按 UTF-8 字节数拒绝，避免中断工作台管道', async () => {
  const {claim, check} = await workspace()
  claim('新增代码')
  await check('insert', 'allow', {source: '中'.repeat(2000)})
  assert.match(await check('insert', 'deny', {source: '中'.repeat(90000)}), /过大/)
})
