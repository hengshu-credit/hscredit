import test from 'node:test'
import assert from 'node:assert/strict'
import {useTablePagination} from '../src/table-pagination.js'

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
