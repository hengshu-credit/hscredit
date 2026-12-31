import test from 'node:test'
import assert from 'node:assert/strict'
import {bindHeight} from '../../hscredit/resources/jupyter/labextensions/hscredit-snippets/static/resize.js'

function grip({key='fields', saved=new Map(), blocked=false}={}) {
  const view = new EventTarget(), frames = new Map(), attrs = new Map()
  const handle = new EventTarget(), captures = new Set()
  let id = 0, top = 80, updates = 0
  const target = {style:{height:''}, get offsetHeight() { return parseFloat(this.style.height) || 120 }}
  const form = {
    getBoundingClientRect:() => ({top:100, bottom:500}),
    get scrollTop() { return top },
    // 初始已滚到表单底部，只有目标变高才会留出更多滚动空间。
    set scrollTop(value) { top = Math.max(0, Math.min(value, target.offsetHeight - 40)) },
  }
  Object.assign(view, {
    requestAnimationFrame(fn) { frames.set(++id, fn); return id },
    cancelAnimationFrame(n) { frames.delete(n) },
    innerHeight:800,
  })
  Object.defineProperty(view, 'localStorage', {get() {
    if (blocked) throw new Error('浏览器禁用存储')
    return {getItem:k => saved.get(k) ?? null, setItem:(k, v) => saved.set(k, String(v)), removeItem:k => saved.delete(k)}
  }})
  Object.assign(handle, {
    ownerDocument:{defaultView:view}, closest:selector => selector === '.hs-form' ? form : null,
    dataset:{}, classList:{add(){}, remove(){}}, focus(){}, scrollIntoView(){},
    setPointerCapture:n => captures.add(n), hasPointerCapture:n => captures.has(n),
    releasePointerCapture:n => captures.delete(n), setAttribute:(k, v) => attrs.set(k, String(v)),
  })
  function send(type, options={}) {
    handle.dispatchEvent(Object.assign(new Event(type, {cancelable:true}), options))
  }
  const dispose = bindHeight(target, handle, {key,min:80,max:280,onResize:() => updates++})
  return {
    target, form, view, attrs, captures, frames, saved, dispose, send, updates:() => updates,
    pointer:(type, clientY, pointerId=1) => send(type, {pointerId, clientY, clientX:40, button:0, isPrimary:true}),
    tick() {
      const callbacks = [...frames.values()]
      frames.clear()
      for (const fn of callbacks) fn()
    },
  }
}

test('拖到内层表单底部后停住指针仍持续向下扩展，反向拖动立即终止下滚', () => {
  const {target, form, pointer, tick, frames, captures, attrs, saved, updates} = grip()
  pointer('pointerdown', 470)
  assert.ok(captures.has(1))
  pointer('pointermove', 495, 2)
  assert.equal(target.style.height, '')
  pointer('pointermove', 495)
  assert.equal(target.offsetHeight, 145)
  for (let i = 0; i < 8; i++) tick()
  assert.ok(form.scrollTop > 105)
  assert.equal(target.offsetHeight, 145 + form.scrollTop - 80)
  assert.ok(updates() > 1)
  const before = form.scrollTop
  pointer('pointermove', 490)
  tick()
  assert.equal(form.scrollTop, before)
  pointer('pointerup', 490)
  assert.equal(captures.size, 0)
  assert.equal(frames.size, 0)
  assert.equal(attrs.get('aria-valuenow'), String(target.offsetHeight))
  assert.equal(saved.get('fields'), String(target.offsetHeight))
})

test('上下边缘到达高度限制后停止滚动，取消与销毁还原原高度、捕获和滚动位置', () => {
  const {target, form, pointer, tick, frames, captures, send, saved, dispose} = grip()
  pointer('pointerdown', 470)
  pointer('pointermove', 510)
  for (let i = 0; i < 50; i++) tick()
  assert.equal(target.offsetHeight, 280)
  assert.equal(frames.size, 0)
  send('keydown', {key:'Escape'})
  assert.equal(target.style.height, '')
  assert.equal(form.scrollTop, 80)
  assert.equal(captures.size, 0)
  for (const reason of ['pointercancel','lostpointercapture','dispose']) {
    pointer('pointerdown', 124)
    pointer('pointermove', 104)
    for (let i = 0; i < 10; i++) tick()
    assert.equal(target.offsetHeight, 80)
    assert.equal(frames.size, 0)
    if (reason === 'dispose') dispose()
    else pointer(reason, 104)
    assert.equal(target.style.height, '')
    assert.equal(saved.size, 0)
  }
  send('keydown', {key:'ArrowDown'})
  assert.equal(target.style.height, '')
})

test('键盘和双击分别调整、持久化、重置代码与字段高度', () => {
  const fields = grip()
  const editor = grip({key:'code', saved:fields.saved})
  fields.send('keydown', {key:'ArrowDown'})
  editor.send('keydown', {key:'ArrowUp'})
  assert.equal(grip({saved:fields.saved}).target.style.height, '136px')
  assert.equal(grip({key:'code', saved:fields.saved}).target.style.height, '104px')
  fields.send('dblclick')
  assert.equal(fields.target.style.height, '')
  assert.deepEqual([...fields.saved], [['code','104']])
  editor.send('keydown', {key:'Home'})
  assert.equal(editor.target.style.height, '')
  assert.equal(fields.saved.size, 0)
})

test('异常缓存夹取或忽略，禁用存储也可拖动、取消、恢复', () => {
  assert.equal(grip({saved:new Map([['fields','880']])}).target.style.height, '280px')
  assert.equal(grip({saved:new Map([['fields','abc']])}).target.style.height, '')
  const {pointer, send, view, target} = grip({blocked:true})
  pointer('pointerdown', 250)
  pointer('pointerup', 300)
  assert.equal(target.style.height, '170px')
  pointer('pointerdown', 300)
  pointer('pointermove', 325)
  view.dispatchEvent(new Event('blur'))
  assert.equal(target.style.height, '170px')
  send('dblclick')
  assert.equal(target.style.height, '')
})
