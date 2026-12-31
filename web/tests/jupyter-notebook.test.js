import test from 'node:test'
import assert from 'node:assert/strict'
import {operateNotebook} from '../../hscredit/resources/jupyter/labextensions/hscredit-snippets/static/assistant-notebook.js'

const path = '分析/样本.ipynb'

function lab(version = 4) {
  let serial = 0
  function cell({source, cell_type = 'code'}) {
    const value = {text:source}
    return {
      id:String(++serial), type:cell_type, value, metadata:{}, outputs:[],
      sharedModel:version === 4 ? {getSource:() => value.text, setSource:text => { value.text = text }} : null,
      toJSON() { return {outputs:this.outputs, metadata:this.metadata} },
      clearExecution() { this.outputs = []; this.executionCount = null },
    }
  }
  const cells = [cell({source:'x = 42'}), cell({source:'print(x)'})]
  cells.get = index => cells[index]
  const model = {cells, dirty:true, sharedModel:{}}
  if (version === 3) {
    const make = args => cell(args.cell)
    model.contentFactory = {createCodeCell:make, createMarkdownCell:make}
    cells.insert = (i, item) => cells.splice(i, 0, item)
    cells.remove = i => cells.splice(i, 1)
    cells.set = (i, item) => cells.splice(i, 1, item)
  } else {
    model.sharedModel = {
      transact:fn => fn(),
      insertCell:(i, data) => cells.splice(i, 0, cell(data)),
      deleteCell:i => cells.splice(i, 1),
    }
  }
  const sessionContext = {session:{kernel:{name:'测试内核'}}}
  const panel = {
    sessionContext, context:{path, save:async () => { model.dirty = false }},
    content:{model, activeCellIndex:1, deselectAll() {}, get widgets() { return cells.map(model => ({model})) }},
  }
  const shell = {
    currentWidget:panel,
    widgets() {
      const items = [{}, panel]
      return version === 3 ? {next:() => items.shift()} : items.values()
    },
  }
  const calls = []
  const contents = {get:async () => ({content:[
    {type:'notebook', path}, {type:'file', path:'私有.csv'}, {type:'directory', path:'分析'},
  ]})}
  const app = {shell, serviceManager:{contents}, commands:{execute:async (...args) => { calls.push(args); return panel }}}
  const CodeCell = {async execute({model}, session) {
    assert.equal(session, sessionContext)
    calls.push(model.value.text)
    model.executionCount = calls.length
    model.outputs = [{output_type:'stream', name:'stdout', text:'42'}]
    return {content:{status:'ok'}}
  }}
  function call(action, args = {}) {
    return operateNotebook(app, {action, ...args}, async name => {
      assert.equal(name, '@jupyterlab/cells')
      return {CodeCell}
    })
  }
  return {panel, cells, app, calls, call, CodeCell, contents}
}

for (const version of [3, 4]) {
  test('Lab ' + version + ' 使用已打开的未保存模型，按版本增删改并保存', async () => {
    const {app, panel, call, cells} = lab(version)
    assert.deepEqual(await call('list'), {当前笔记本:path, 已打开:[path], 目录:'', 子目录:['分析'], 笔记本:[path]})
    const first = await call('read')
    assert.equal(first.已修改, true)
    assert.equal(first.选中单元格, 2)
    assert.equal(first.单元格[1].源码, 'print(x)')
    app.shell.currentWidget = {}
    await assert.rejects(call('read'), /选择笔记本/)
    app.shell.currentWidget.isHidden = true
    panel.isVisible = true
    assert.equal((await call('read')).笔记本, path)
    const inserted = await call('insert', {path, revision:first.版本, index:2, cell_type:'markdown', source:'# 说明'})
    assert.equal(inserted.单元格总数, 3)
    assert.equal(cells[1].type, 'markdown')
    const changed = await call('replace', {path, revision:inserted.版本, index:2, cell_type:'code', source:'x += 2'})
    assert.equal(cells[1].type, 'code')
    cells[1].outputs = [{output_type:'stream', name:'stdout', text:'旧结果'}]
    const next = await call('replace', {path, revision:changed.版本, index:2, source:'x += 3'})
    assert.deepEqual(cells[1].outputs, [])
    const removed = await call('delete', {path, revision:next.版本, index:2})
    assert.equal(removed.版本, first.版本)
    assert.equal((await call('save', {path, revision:removed.版本})).已修改, false)
    cells[1].value.text = '用户新输入'
    for (const action of ['replace', 'insert', 'delete', 'run', 'save']) {
      await assert.rejects(call(action, {path, revision:removed.版本, index:2}), /版本/)
    }
    assert.equal(cells[1].value.text, '用户新输入')
    panel.content.model.readOnly = true
    await assert.rejects(call('delete', {path, revision:(await call('read', {path})).版本, index:1}), /只读/)
    panel.content.model.readOnly = false
    cells.splice(1)
    const last = await call('delete', {path, revision:(await call('read')).版本, index:1})
    assert.equal(last.单元格总数, 1)
    const empty = await call('read')
    assert.equal(empty.版本, last.版本)
    assert.equal(empty.单元格[0].源码, '')
  })
}

test('只新建不存在的路径，复用 JupyterLab 文档管理器打开默认内核', async () => {
  const {call, contents, calls} = lab()
  await assert.rejects(call('create', {path}), /同名文件/)
  contents.get = async () => ({content:[]})
  contents.newUntitled = async options => { calls.push(options); return {path:'分析/Untitled.ipynb'} }
  contents.rename = async (...args) => calls.push(args)
  await call('create', {path})
  await call('open', {path})
  assert.deepEqual(calls, [
    {type:'notebook', path:'分析'}, ['分析/Untitled.ipynb', path],
    ['docmanager:open', {path, factory:'Notebook', kernel:{name:'python3'}}],
    ['docmanager:open', {path, factory:'Notebook'}],
  ])
})

test('按原内核执行并读取实际输出，失败立即停止后续单元格', async () => {
  const {call, calls, CodeCell} = lab()
  const args = {path, revision:(await call('read')).版本, index:1, count:2, confirm:async preview => {
    assert.deepEqual(preview, {path, code:'x = 42\n\nprint(x)'})
    return true
  }}
  const done = await call('run', args)
  assert.deepEqual(calls, ['x = 42', 'print(x)'])
  assert.equal(done.执行状态, '成功')
  assert.equal(done.单元格[1].输出, '[stdout] 42')
  assert.equal(done.单元格[1].执行计数, 2)
  CodeCell.execute = async ({model}) => {
    calls.push('失败')
    model.outputs = [{output_type:'error', traceback:['\x1b[31mValueError\x1b[0m', '参数不合法']}]
    return {content:{status:'error'}}
  }
  const failure = await call('run', args)
  assert.equal(failure.执行状态, '失败')
  assert.equal(failure.失败单元格, 1)
  assert.equal(failure.单元格[0].输出, '[error] ValueError\n参数不合法')
  assert.equal(calls.length, 3)
})

test('未确认、确认后变更源码或连接取消时均不继续执行', async () => {
  const {call, calls, CodeCell, cells} = lab()
  const args = {path, revision:(await call('read')).版本, index:1, count:2}
  await assert.rejects(call('run', args), /取消运行/)
  await assert.rejects(call('run', {...args, confirm:async () => false}), /取消运行/)
  const ctrl = new AbortController()
  const execute = CodeCell.execute
  CodeCell.execute = (...values) => { ctrl.abort(); return execute(...values) }
  await assert.rejects(call('run', {...args, confirm:async () => true, signal:ctrl.signal}), {name:'AbortError'})
  await assert.rejects(call('run', {...args, confirm:async () => { cells[0].value.text = '用户修改'; return true }}), /内容已变化/)
  assert.deepEqual(calls, ['x = 42'])
})

test('富媒体只回文本和类型，按 Unicode 字符续读，转义后回执仍有界', async () => {
  const {cells, call} = lab()
  cells[0].value.text = 'a🌍b'
  cells[0].outputs = [
    {output_type:'display_data', data:{'image/png':'隐藏二进制', 'text/plain':'🌙'}},
    {output_type:'execute_result', data:{'application/json':{值:'🧮'}}},
    {output_type:'stream', name:'stderr', text:['警告', '！']},
  ]
  const first = (await call('read', {index:1, count:1, limit:2})).单元格[0]
  assert.equal(first.源码, 'a🌍')
  assert.equal(first.下一偏移, 2)
  const tail = (await call('read', {index:1, count:1, offset:first.下一偏移})).单元格[0]
  assert.equal(tail.源码, 'b')
  assert.equal(tail.输出, '[display_data · image/png, text/plain] 🌙\n[execute_result · application/json] {"值":"🧮"}\n[stderr] 警告！')
  cells[0].value.text = '\0'.repeat(20000)
  const page = await call('read')
  assert.ok(JSON.stringify(page).length < 18000)
  assert.ok(page.单元格[0].下一偏移 > 0)
  assert.equal(page.下一单元格, 2)
})
