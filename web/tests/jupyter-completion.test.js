import assert from 'node:assert/strict'
import {setImmediate} from 'node:timers/promises'
import test from 'node:test'
import {bindCompletion} from '../../hscredit/resources/jupyter/labextensions/hscredit-theme/static/completion.js'

function fixture(t, version) {
  t.mock.timers.enable({apis:['setTimeout']})
  globalThis.window = new EventTarget()
  globalThis.document = new EventTarget()
  const controller = new AbortController()
  t.after(() => {
    controller.abort()
    delete globalThis.window
    delete globalThis.document
  })
  const settings = {composite:{autoCompletion:true}}
  const calls = []
  const editor = {
    model:{value:{text:'pri'}, mimeType:'text/x-python'},
    hasFocus:() => true,
    host:{contains:target => target === document, classList:new Set()},
    getOffsetAt:() => 3, getCursorPosition:() => ({line:0,column:3}),
  }
  editor.host.classList.contains = name => editor.host.classList.has(name)
  const cell = {model:{type:'code'},editor}
  const panel = {content:{activeCell:cell}, sessionContext:{session:{kernel:{}}}}
  const app = {
    version, shell:{currentWidget:panel},
    commands:{hasCommand:() => true, execute:name => calls.push(name)},
    resolveOptionalService:() => ({load:id => {
      assert.equal(id, '@jupyterlab/completer-extension:manager')
      return settings
    }}),
  }
  const requests = []
  class Connector {
    fetch(request) { return new Promise(resolve => requests.push({request,resolve})) }
  }
  class Completer {
    hide() { this.isVisible = false }
    dispose() { calls.push('销毁列表') }
    selectActive() { calls.push('确认选择') }
  }
  class CompletionHandler {
    static ICompletionItemsResponseType = 'ICompletionItemsReply'
    constructor({completer}) { this.completer = completer }
    async invoke() {
      const result = await this.connector.fetch()
      calls.push([this.connector.responseType, result.items])
      this.completer.isVisible = true
    }
    dispose() { calls.push('销毁处理器') }
  }
  const share = exports => ({[version]:{loaded:true,get:async () => () => exports}})
  const shared = {
    '@jupyterlab/settingregistry':share({ISettingRegistry:{}}),
    '@lumino/widgets':share({Widget:{attach(){}}}),
    '@jupyterlab/completer':share({Completer,CompleterModel:class {dispose(){}},CompletionHandler,
      CompletionConnector:Connector, ContextConnector:Connector}),
  }
  const input = (data, extra) => document.dispatchEvent(Object.assign(
    new Event('input'), {inputType:'insertText', data}, extra
  ))
  const wait = async () => { t.mock.timers.tick(200); await setImmediate() }
  const keydown = (key, extra) => {
    const event = Object.assign(new Event('keydown',{cancelable:true}), {key}, extra)
    Object.defineProperty(event, 'target', {value:document})
    return window.dispatchEvent(event)
  }
  return {app, panel, cell, editor, calls, requests, input, wait, settings, controller, keydown,
    bind:() => bindCompletion(app, shared, controller.signal)}
}

for (const version of ['4.2.0', '4.5.2', '4.6.0', '4.7.0']) {
  test('Lab '+version+' 只补充缺少的输入触发，保留原生设置和手动补全', async t => {
    const {bind, calls, input, wait, settings, editor, controller} = fixture(t, version)
    await bind()
    const [trigger, native] = Number(version.split('.')[1]) >= 6 ? ['.', 'a'] : ['a', '.']
    input(native)
    await wait()
    assert.deepEqual(calls, [])
    input(trigger)
    input(trigger)
    await wait()
    assert.deepEqual(calls, ['completer:invoke-notebook'])
    input(trigger)
    settings.composite.autoCompletion = false
    await wait()
    settings.composite.autoCompletion = true
    editor.host.classList.add('jp-mod-completer-active')
    input(trigger)
    await wait()
    editor.host.classList.clear()
    input(trigger)
    controller.abort()
    await wait()
    input(trigger)
    await wait()
    assert.equal(calls.length, 1)
  })
}

test('Lab 4 仅在当前代码编辑器的候选列表打开时接管 Tab，并只确认高亮项一次', async t => {
  const {bind, editor, calls, keydown, controller} = fixture(t, '4.7.0')
  await bind()
  assert.equal(keydown('Tab'),true)
  editor.host.classList.add('jp-mod-completer-active')
  assert.equal(keydown('Tab',{shiftKey:true}),true)
  assert.equal(keydown('Tab',{isComposing:true}),true)
  assert.equal(keydown('Enter'),true)
  assert.equal(keydown('Tab'),false)
  assert.deepEqual(calls,['completer:select-notebook'])
  controller.abort()
  assert.equal(keydown('Tab'),true)
})

test('跳过输入法组合、粘贴及非代码区，控制台与文件编辑器分别使用对应命令', async t => {
  const {bind, app, cell, editor, calls, input, wait} = fixture(t, '4.7.0')
  await bind()
  input('.', {isComposing:true})
  await wait()
  input('.', {inputType:'insertFromPaste'})
  await wait()
  cell.model.type = 'markdown'
  input('.')
  await wait()
  app.shell.currentWidget = null
  input('.')
  await wait()
  app.shell.currentWidget = {console:{promptCell:{editor}}}
  input('.')
  await wait()
  app.shell.currentWidget = {content:{editor,hasClass:name => name === 'jp-FileEditor'}}
  input('.')
  await wait()
  editor.model.mimeType = 'text/plain'
  input('.')
  await wait()
  assert.deepEqual(calls, ['completer:invoke-console','completer:invoke-file'])
})

test('Lab 3 唯一候选只展示，确认后才选择，取消后不再响应按键', async t => {
  const {bind, calls, input, wait, requests, controller, keydown} = fixture(t, '3.6.3')
  await bind()
  input('i')
  await wait()
  assert.deepEqual(requests[0].request, {text:'pri',offset:3})
  requests[0].resolve({start:0, end:3, matches:['print','print']})
  await setImmediate()
  assert.deepEqual(calls, [['ICompletionItemsReply',[{label:'print'}]]])
  assert.equal(keydown('Enter', {shiftKey:true}), true)
  assert.equal(keydown('Enter', {isComposing:true}), true)
  assert.equal(keydown('Enter'), false)
  controller.abort()
  assert.equal(keydown('Enter'), true)
  assert.deepEqual(calls.slice(1), ['确认选择','销毁处理器','销毁列表'])
})

test('Lab 3 输入 im 后按 Tab 只由可见候选列表处理，不让默认命令再次写入 import', async t => {
  const {bind, calls, input, wait, requests, controller, keydown, editor} = fixture(t, '3.6.3')
  await bind()
  assert.equal(keydown('Tab'), true)
  editor.model.value.text = 'im'
  editor.getOffsetAt = () => 2
  input('m')
  await wait()
  requests[0].resolve({start:0, end:2, matches:['import']})
  await setImmediate()
  // 模拟比 window 捕获更晚执行的 Lab 快捷键。若两条路径都执行，就会按旧的 0..2 范围写两次。
  let native = 0
  window.addEventListener('keydown', () => { native++ })
  editor.model.value.text = 'impo'
  input('o')
  assert.equal(keydown('Tab'), false)
  await wait()
  assert.equal(requests.length, 1, '确认后不得再次弹出旧输入触发的提示')
  assert.equal(native, 0)
  assert.deepEqual(calls, [['ICompletionItemsReply',[{label:'import'}]], '确认选择'])
  assert.equal(keydown('Tab', {isComposing:true}), true)
  controller.abort()
  assert.equal(keydown('Tab'), true)
})

test('Lab 3 识别不同来源的 Tab，输入法选词时保留默认行为且不提交代码', async t => {
  const {bind, calls, input, wait, requests, keydown, editor} = fixture(t, '3.6.3')
  await bind()
  editor.model.value.text = 'im'
  editor.getOffsetAt = () => 2
  input('m')
  await wait()
  requests[0].resolve({start:0, end:2, matches:['import']})
  await setImmediate()
  let native = 0
  window.addEventListener('keydown', () => { native++ })
  for (const event of [{code:'Tab',keyCode:9,isComposing:true},{code:'Tab',keyCode:229}]) {
    assert.equal(keydown('Unidentified',event),true)
  }
  assert.equal(keydown('Tab',{repeat:true}),false)
  assert.equal(calls.length,1)
  assert.equal(native,0)
  for (const event of [{code:'Tab'},{keyCode:9},{code:'Tab',keyCode:9}]) {
    const before = calls.length
    assert.equal(keydown('Unidentified',event),false)
    assert.deepEqual(calls.slice(before),['确认选择'])
    assert.equal(native,0)
  }
})

test('Lab 3 迟到的内核结果、光标移动、失焦和卸载均不显示旧提示', async t => {
  const {bind, calls, input, wait, editor, panel, requests, controller} = fixture(t, '3.6.3')
  await bind()
  const reply = {start:0, end:3, matches:['print']}
  for (const invalidate of [
    () => document.dispatchEvent(new Event('keydown')),
    () => { editor.getOffsetAt = () => 2 },
    () => document.dispatchEvent(new Event('focusout')),
    () => { panel.sessionContext.session = {kernel:{}} },
    () => { editor.model.value.text = 'print' },
    () => controller.abort(),
  ]) {
    input('i')
    await wait()
    invalidate()
    requests.shift().resolve(reply)
    await setImmediate()
  }
  assert.deepEqual(calls, ['销毁处理器','销毁列表'])
})
