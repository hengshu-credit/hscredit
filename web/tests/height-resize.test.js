import test from 'node:test'
import assert from 'node:assert/strict'
import {dragAxis,draggedHeight,edgeScrollStep} from '../src/height-resize.js'

test('按下、轻微抖动和横向拖动不启动高度调整',()=>{
  assert.equal(dragAxis(0,0),null)
  assert.equal(dragAxis(1,-3),null)
  assert.equal(dragAxis(160,3),'horizontal')
  assert.equal(dragAxis(-15,-8),'horizontal')
  assert.equal(dragAxis(2,-8),'vertical')
})

test('底部缩表只按指针位移计算，松手和停留不会重复缩小',()=>{
  const drag={start:164,startClientY:623,clientY:609,scrolled:0,min:128,direction:-1}
  assert.equal(draggedHeight(drag),150)
  assert.equal(edgeScrollStep(drag,0,620),0)
  assert.equal(draggedHeight({...drag,clientY:510}),128)
  assert.equal(edgeScrollStep({...drag,clientY:510},510,720),0)
})

test('按可见区域边缘滚动，补偿实际滚动距离并在反向时停止',()=>{
  const drag={start:164,startClientY:540,clientY:598,scrolled:25,min:128,direction:1}
  assert.equal(draggedHeight(drag),247)
  assert.equal(edgeScrollStep(drag,0,720),0)
  assert.ok(edgeScrollStep(drag,160,600)>edgeScrollStep({...drag,clientY:560},160,600))
  assert.equal(edgeScrollStep({...drag,direction:-1},160,600),0)
  assert.equal(edgeScrollStep({...drag,clientY:534,direction:-1},534,720),-8)
})
