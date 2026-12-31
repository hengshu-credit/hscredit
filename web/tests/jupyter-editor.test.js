import test from 'node:test'
import assert from 'node:assert/strict'
import {createSnippetEditor} from '../../hscredit/resources/jupyter/labextensions/hscredit-snippets/static/editor.js'

function fixture(t, version) {
  const calls = [], changes = [], input = {}, attributes = new Map()
  const host = Object.assign(new EventTarget(), {
    clientWidth:300, clientHeight:150,
    getAttribute:key => attributes.get(key),
    setAttribute:(key, value) => attributes.set(key, value),
    removeAttribute:key => attributes.delete(key),
    replaceChildren:() => calls.push('清空宿主'),
  })
  let frame, resize, listener, options, text = ''
  globalThis.ResizeObserver = class {
    constructor(callback) { resize = callback }
    observe(target) { assert.equal(target, host) }
    disconnect() { resize = null }
  }
  globalThis.requestAnimationFrame = callback => (frame = callback)
  globalThis.cancelAnimationFrame = () => { frame = null }
  t.after(() => {
    delete globalThis.ResizeObserver
    delete globalThis.requestAnimationFrame
    delete globalThis.cancelAnimationFrame
  })
  const source = {
    getSource:() => text,
    setSource(value) { text = value; listener(source, {sourceChange:[{insert:value}]}) },
    changed:{connect:fn => { listener = fn }, disconnect:fn => { assert.equal(fn, listener); listener = null }},
    dispose() { calls.push('释放文档'); this.isDisposed = true },
  }
  class Model {
    constructor({mimeType}) {
      assert.equal(mimeType, 'text/x-python')
      if (version === 3) this.modelDB = {}
      this.sharedModel = source
    }
    dispose() { if (version === 4) source.dispose() }
  }
  input.setAttribute = (name, value) => { input[name] = value }
  const editor = {
    editor:version === 3 ? {getInputField:() => input} : {contentDOM:input, requestMeasure:() => calls.push('重绘')},
    refresh:version === 3 ? () => calls.push('重绘') : undefined,
    focus:() => calls.push('聚焦'),
    getPositionAt:offset => offset,
    setSelection:range => calls.push(range),
    setCursorPosition:pos => calls.push(pos),
    clearHistory:() => calls.push('清除历史'),
    undo:() => calls.push('撤销'),
    redo:() => calls.push('重做'),
    dispose:() => calls.push('销毁编辑器'),
  }
  const services = {factoryService:{newInlineEditor(config) { options = config; return editor }}}
  const api = createSnippetEditor(host, services, {Model}, code => changes.push(code))
  return {api, source, changes, calls, options, host, attributes, input, resize, paint:() => frame?.()}
}

for (const version of [3, 4]) {
  test('Lab '+version+' 独立 Python 片段可编辑，模板更新不触发手动变更，隐藏后可恢复布局', t => {
    const {api, source, changes, calls, options, host, attributes, input, resize, paint} = fixture(t, version)
    assert.equal(options.host, host)
    assert.equal(options.config.lineNumbers, true)
    assert.equal(options.config.lineWrap, version === 3 ? 'on' : true)
    assert.equal(input['aria-label'], 'Python 代码编辑器')
    assert.ok(attributes.has('data-lm-suppress-shortcuts'))
    api.setValue('import pandas')
    api.setValue('import pandas')
    assert.deepEqual(calls, ['清除历史', {line:0, column:0}])
    assert.deepEqual(changes, [])
    const edited = 'import pandas\nprint("金额")'
    source.setSource(edited)
    assert.deepEqual(changes, [edited])
    assert.equal(api.getValue(), edited)
    api.selectAll()
    assert.deepEqual(calls.slice(-2), ['聚焦', {start:{line:0, column:0}, end:edited.length}])
    host.clientWidth = 0
    resize()
    paint()
    assert.ok(!calls.includes('重绘'))
    host.clientWidth = 380
    resize()
    paint()
    assert.equal(calls.at(-1), '重绘')
    api.refresh()
    api.dispose()
    api.dispose()
    paint()
    assert.deepEqual(calls.slice(-3), ['销毁编辑器','释放文档','清空宿主'])
    assert.ok(!attributes.has('data-lm-suppress-shortcuts'))
  })
}

test('仅消费编辑器自身的撤销和重做，Shift+Enter 与剪贴板保留本地默认行为', t => {
  const {api, host, calls} = fixture(t, 4)
  const dispatch = (type, extra) => host.dispatchEvent(Object.assign(new Event(type, {cancelable:true}), extra))
  for (const type of ['paste','copy','cut']) assert.equal(dispatch(type), true)
  assert.equal(dispatch('keydown', {key:'Enter', shiftKey:true}), true)
  assert.equal(dispatch('keydown', {key:'z', ctrlKey:true}), false)
  assert.equal(dispatch('keydown', {key:'Z', shiftKey:true, metaKey:true}), false)
  assert.equal(dispatch('keydown', {key:'y', ctrlKey:true}), false)
  assert.equal(dispatch('keydown', {key:'z', ctrlKey:true, isComposing:true}), true)
  assert.deepEqual(calls, ['撤销','重做','重做'])
  api.dispose()
  assert.equal(dispatch('keydown', {key:'z', ctrlKey:true}), true)
})
