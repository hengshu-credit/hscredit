import test from 'node:test'
import assert from 'node:assert/strict'
import {formatServiceJson} from '../src/service-json.js'

test('调用报文缩进保留长整型、重复键、历史中文键和无效原文',()=>{
  const raw='{"预测":9876543210987654321,"预测":1.0,"说明":"a, b"}'
  assert.equal(formatServiceJson(raw),'{\n  "预测": 9876543210987654321,\n  "预测": 1.0,\n  "说明": "a, b"\n}')
  assert.equal(formatServiceJson('服务暂不可用'),null)
})
