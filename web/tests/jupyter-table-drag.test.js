import assert from 'node:assert/strict'
import test from 'node:test'
import {bindDrag} from '../../hscredit/resources/jupyter/labextensions/hscredit-theme/static/drag.js'

// 模拟 Lab 输出区内外两个独立滚动容器，初始处于最右和最底端。
function setup(axis = 'height', full = true) {
  const view = new EventTarget(), frame = new EventTarget()
  const state = {value:160, resolved:0, canceled:0, reset:0}
  const frames = new Map(), captures = new Set(), attrs = new Map()
  let serial = 0, top = full ? 60 : 0, left = 60
  const notebook = {
    get scrollHeight() { return 400 + Math.max(0,state.value-(full ? 100 : 170)) },
    clientHeight:400, matches:selector => selector.includes('.jp-Notebook'),
    getBoundingClientRect:() => ({top:100,bottom:500}),
    get scrollTop() { return top },
    set scrollTop(v) { top = Math.max(0,Math.min(v,this.scrollHeight - this.clientHeight)) },
  }
  const table = {
    getBoundingClientRect:() => ({left:100,right:500}),
    get scrollLeft() { return left },
    set scrollLeft(v) { left = Math.max(0,Math.min(v,state.value - 100)) },
  }
  Object.assign(view,{
    innerHeight:800, innerWidth:1200, getComputedStyle:() => ({overflowY:'auto'}),
    requestAnimationFrame(callback) { frames.set(++serial,callback); return serial },
    cancelAnimationFrame(id) { frames.delete(id) },
  })
  frame.ownerDocument = {defaultView:view}
  const handle = {
    dataset:{hsResize:axis}, parentElement:{parentElement:notebook}, ownerDocument:frame.ownerDocument,
    classList:{add(){},remove(){}}, focus(){}, scrollIntoView(){},
    closest(selector) { return selector === '.hs-table-scroll' ? table : this },
    setAttribute:(k,v) => attrs.set(k,v), removeAttribute:k => attrs.delete(k),
    setPointerCapture:id => captures.add(id), hasPointerCapture:id => captures.has(id),
    releasePointerCapture:id => captures.delete(id),
  }
  const dispose = bindDrag(frame, element => {
    assert.equal(element,handle)
    state.resolved++
    const start = state.value
    return {
      value:start, min:100, max:320,
      set(value) { state.value = value },
      reset() { state.value = 160; state.reset++ },
      cancel() { state.value = start; state.canceled++ },
    }
  })
  function send(type, options={}, target=handle) {
    const e = Object.assign(new Event(type,{cancelable:true}),options)
    Object.defineProperty(e,'target',{value:target})
    return frame.dispatchEvent(e)
  }
  return {
    view, state, frames, captures, attrs, handle, send, dispose,
    offset:() => [top,left],
    pointer:(type,pos,id=1) => send(type,{pointerId:id,button:0,isPrimary:true,
      clientY:axis === 'height' ? pos : 300, clientX:axis === 'column' ? pos : 300}),
    tick() {
      const pending = [...frames.values()]
      frames.clear()
      for (const cb of pending) cb(16 * serial)
    },
  }
}

test('起拖前尚无纵向溢出时，拉高到边缘应继续滚动笔记本', () => {
  const {state,pointer,offset,tick,dispose} = setup('height',false)
  pointer('pointerdown',470)
  pointer('pointermove',495)
  for (let i=0;i<5;i++) tick()
  assert.ok(offset()[0]>0)
  assert.equal(state.value,185+offset()[0])
  dispose()
})

for (const axis of ['height','column']) {
  test(axis + ' 以起点为基准，靠近边缘继续增长，反向立即停止且不影响另一轴', () => {
    const {state, pointer, frames, captures, tick, offset, handle} = setup(axis)
    pointer('pointerdown',460)
    assert.ok(captures.has(1))
    pointer('pointermove',480,2)
    assert.equal(state.value,160)
    pointer('pointermove',490)
    pointer('pointermove',495)
    assert.equal(state.value,195)
    for (let i=0;i<6;i++) tick()
    assert.ok(state.value>195)
    assert.deepEqual(offset(),axis==='height' ? [state.value-135,60] : [60,state.value-135])
    assert.equal(handle.dataset.size,state.value+' px')
    const position = offset()
    pointer('pointermove',490)
    tick()
    assert.deepEqual(offset(),position)
    pointer('pointerup',480)
    assert.equal(state.resolved,1)
    assert.equal(captures.size,0)
    assert.equal(frames.size,0)
    assert.equal(handle.dataset.size,undefined)
    assert.equal(state.canceled,0)
  })
}

test('Esc、意外失焦、捕获丢失和销毁还原尺寸及滚动位置，释放全部监听', () => {
  for (const reason of ['Escape','blur','pointercancel','lostpointercapture','dispose']) {
    const {view,state,pointer,frames,captures,tick,offset,dispose,send} = setup()
    pointer('pointerdown',460)
    pointer('pointermove',499)
    tick()
    if (reason === 'Escape') view.dispatchEvent(Object.assign(new Event('keydown'),{key:'Escape'}))
    else if (reason === 'blur') view.dispatchEvent(new Event('blur'))
    else if (reason === 'dispose') dispose()
    else pointer(reason,499)
    assert.deepEqual(offset(),[60,60])
    assert.equal(state.value,160)
    assert.equal(state.canceled,1)
    assert.equal(frames.size,0)
    assert.equal(captures.size,0)
    dispose()
    send('keydown',{key:'Home'})
    assert.equal(state.resolved,1)
  }
})

test('双击与 Home 复位，方向键按轴步进；上下限、普通单元格和右键均得到保护', () => {
  const {send,state,pointer,attrs} = setup('column')
  assert.equal(send('pointerdown',{button:2,isPrimary:true}),true)
  assert.equal(send('dblclick',{},{}),true)
  assert.equal(send('keydown',{key:'ArrowDown'}),true)
  assert.equal(state.resolved,0)
  assert.equal(send('keydown',{key:'ArrowRight',shiftKey:true}),false)
  assert.equal(state.value,184)
  send('keydown',{key:'ArrowLeft'})
  assert.equal(attrs.get('aria-valuenow'),176)
  send('dblclick')
  assert.equal(state.value,160)
  pointer('pointerdown',140)
  pointer('pointermove',540)
  assert.equal(state.value,320)
  pointer('pointerup',0)
  assert.equal(state.value,100)
  send('keydown',{key:'Home'})
  assert.equal(state.value,160)
  assert.equal(state.reset,2)
})
