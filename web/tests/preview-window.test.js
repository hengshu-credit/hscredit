import test from 'node:test'
import assert from 'node:assert/strict'
import {columnWidth,previewWindow,previewSlots} from '../src/preview-window.js'

test('两千列滚动只渲染窗口，首尾、跨区和超宽屏均取到对应数据',()=>{
  const cols=Array.from({length:2000},(_,i)=>({name:'字段'+i}))
  for(const width of [320,1200,7680]){
    for(const left of [0,1,16*columnWidth,957*columnWidth+4,2000*columnWidth-width]){
      const r=previewWindow(cols.length,left,width)
      assert.ok(r.from<=r.start&&r.to>=r.end&&r.to<=cols.length)
      const slots=previewSlots(cols,r,new Set())
      assert.equal(slots.reduce((total,s)=>total+s.width,0),columnWidth*cols.length)
      assert.ok(slots.length<=Math.ceil(width/columnWidth)+9)
      assert.deepEqual(slots.filter(s=>s.column).map(s=>s.column),cols.slice(r.start,r.end))
    }
  }
})

test('已固定的字段概况在滚出视口后保留，空隙不改变实际列坐标',()=>{
  const cols=Array.from({length:200},(_,i)=>({name:String(i)}))
  const r=previewWindow(200,120*columnWidth,1000)
  const slots=previewSlots(cols,r,new Set(['0','119','199']))
  let offset=0
  for(const s of slots){
    if(s.column)assert.equal(offset,s.index*columnWidth)
    offset+=s.width
  }
  assert.equal(offset,200*columnWidth)
  assert.deepEqual(slots.filter(s=>s.column).map(s=>s.column.name),['0',...cols.slice(r.start,r.end).map(c=>c.name),'199'])
})
