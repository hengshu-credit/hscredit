import assert from 'node:assert/strict'
import test from 'node:test'
import {headerLayout,measureColumns} from '../../hscredit/resources/jupyter/labextensions/hscredit-theme/static/tables.js'

const cell = (left,right,colSpan=1,rowSpan=1) => ({
  colSpan,rowSpan,getBoundingClientRect:() => ({left,right,width:right-left}),
})
const row = (...cells) => ({cells})

test('多级表头将跨行索引和跨列分组的右边缘映射到正确的列', () => {
  const layout = headerLayout([
    row(cell(-50,-20,1,0), cell(-20,210,2), cell(210,280,1,2)),
    row(cell(-20,68.25), cell(68.25,210)),
  ])
  assert.equal(layout.count,4)
  assert.deepEqual(layout.cells.map(({start,end}) => [start,end]),[[0,1],[1,3],[3,4],[1,2],[2,3]])
  const table = {...cell(-50,280), tBodies:[]}
  assert.deepEqual(measureColumns(table,layout),[30,88.25,141.75,70])
})

test('合并标题缺少的边界优先从正文读取，没有正文时只均分未测得的宽度', () => {
  const layout = headerLayout([row(cell(100,120),cell(120,300,2),cell(300,330))])
  const table = {...cell(100,330), tBodies:[]}
  assert.deepEqual(measureColumns(table,layout),[20,90,90,30])
  table.tBodies.push({rows:[row(cell(100,120),cell(120,180),cell(180,300),cell(300,330))]})
  assert.deepEqual(measureColumns(table,layout),[20,60,120,30])
})

test('593 列数据及索引按原始宽度布局，滚到最右列时无需扫描正文', () => {
  const cells = Array.from({length:594},(_,i) => cell(80*i-47000,80*i-46920))
  const layout = headerLayout([row(...cells)])
  const table = {...cell(-47000,520), tBodies:[{rows:[row({getBoundingClientRect:assert.fail,colSpan:594})]}]}
  assert.equal(layout.count,594)
  assert.deepEqual(measureColumns(table,layout),Array(594).fill(80))
})
