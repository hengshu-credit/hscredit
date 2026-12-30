import assert from 'node:assert/strict'
import test from 'node:test'
import {apply} from '../../hscredit/resources/assistant/model-context.mjs'

function install(llm) {
  let dispose
  apply({llm, effect: start => { dispose = start() }})
  return dispose
}

test('只过滤模型副本中的时间快照，保留原生适配、其他来源和冻结轨迹', () => {
  const message = kind => ({role: 'user', source: {kind}, content: [{type: 'text', text: 'time-context'}]})
  const clock = message('time-context')
  const retained = [message('user'), message('runtime-context'), message('hscredit-guide'), {role: 'tool'}]
  const messages = Object.freeze([clock, ...retained, clock])
  const request = Object.freeze({messages, tools: [], signal: new AbortController().signal})
  const llm = Object.create({
    forAdapter(options, adapter) {
      assert.equal(this, llm)
      return Object.freeze({...options, adapter})
    },
  })
  const dispose = install(llm)
  const result = llm.forAdapter(request, '本机模型')
  assert.deepEqual(result, {...request, messages: retained, adapter: '本机模型'})
  assert.ok(Object.isFrozen(result) && Object.isFrozen(result.messages))
  assert.equal(result.messages[0], retained[0])
  assert.equal(result.signal, request.signal)
  assert.deepEqual(request.messages, [clock, ...retained, clock])
  dispose()
  assert.ok(!Object.hasOwn(llm, 'forAdapter'))
  assert.equal(llm.forAdapter(request).messages, messages)
})

test('无时间快照时复用请求，卸载时保留其他插件后来安装的方法', () => {
  const original = options => options
  const llm = {forAdapter: original}
  const dispose = install(llm)
  const request = {messages: [{role: 'user', source: {kind: 'user'}}]}
  assert.equal(llm.forAdapter(request), request)
  dispose()
  assert.equal(llm.forAdapter, original)
  const cleanup = install(llm)
  const replacement = () => null
  llm.forAdapter = replacement
  cleanup()
  assert.equal(llm.forAdapter, replacement)
})
