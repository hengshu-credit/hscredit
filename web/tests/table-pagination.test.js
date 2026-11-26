import test from 'node:test'
import assert from 'node:assert/strict'
import {useTablePagination} from '../src/table-pagination.js'
import {pivotWindow, slicePivot} from '../src/pivot-pagination.js'

test('末页切换每页条数后从筛选结果的第一条开始', () => {
  const rows = Array.from({length:53}, (_, i) => i * 2)
  const {page, pageSize, pageRows} = useTablePagination()
  page.value = 3
  assert.deepEqual(pageRows(rows), rows.slice(40))
  pageSize.value = 50
  assert.equal(page.value, 1)
  assert.deepEqual(pageRows(rows), rows.slice(0,50))
  page.value = 2
  assert.deepEqual(pageRows(rows), [100,102,104])
})

test('透视表末页的行列、单元格与合计同时对齐', () => {
  const window = pivotWindow(5, 5, 10, 4)
  assert.deepEqual([window.page,window.columnPage], [2,2])
  const rows = Array.from({length:13}, (_, i) => i+30), columns = [12,13,14,15,16,17]
  const data = {row_keys:rows, column_keys:columns, row_totals:rows.map(r=>r*10),
    column_totals:columns.map(c=>c*10), values:rows.map(r=>columns.map(c=>r*100+c)), total:12345}
  assert.deepEqual(slicePivot(data,window), {row_keys:[40,41,42],column_keys:[16,17],
    row_totals:[400,410,420],column_totals:[160,170],values:[[4016,4017],[4116,4117],[4216,4217]],total:12345})
})
