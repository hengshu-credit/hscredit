import test from 'node:test'
import assert from 'node:assert/strict'
import {formatServiceJson,serviceBody} from '../src/service-json.js'

test('调用报文缩进保留长整型、重复键、历史中文键和无效原文',()=>{
  const raw='{"预测":9876543210987654321,"预测":1.0,"说明":"a, b"}'
  assert.equal(formatServiceJson(raw),'{\n  "预测": 9876543210987654321,\n  "预测": 1.0,\n  "说明": "a, b"\n}')
  assert.equal(formatServiceJson('服务暂不可用'),null)
})

test('调试响应和历史正文根据实际内容选择编辑器语言，格式化保留数值原文',()=>{
  assert.deepEqual(serviceBody('{"data":[9876543210987654321,1.0]}'),{
    language:'json',text:'{\n  "data": [\n    9876543210987654321,\n    1.0\n  ]\n}',
  })
  assert.deepEqual(serviceBody('null'),{language:'json',text:'null'})
  for(const text of ['','服务暂不可用','{"data":']){
    assert.deepEqual(serviceBody(text),{language:'plaintext',text})
  }
  assert.deepEqual(serviceBody('1234','base64'),{language:'plaintext',text:'1234'})
})
