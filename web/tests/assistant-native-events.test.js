import assert from 'node:assert/strict'
import test from 'node:test'
import {nativeShareEvents} from '../../hscredit/resources/assistant/shared-events.mjs'
import {shareEvents} from '../../hscredit/resources/assistant/plugin/share-events.js'

const row = (kind, title, text = '') => ({kind, title, text})
const timed = rows => rows.map((event, i) => ({...event, time: 1700000000000 + i * 100}))

test('原生回放还原轮次、步骤和中间消息，两项工具交错返回时各自指向正确的调用', () => {
  const snapshot = timed([
    row('step', '第 1 步开始'),
    row('question', '提问', '核对样本'),
    row('message', '助手消息', '先查样本量。'),
    row('tool', '调用工具 · profile', '{"字段":"评分"}'),
    row('tool', '调用工具 · target', '{"标签":"FPD"}'),
    row('result', '工具结果 · target · 100 毫秒', '{"坏样本":136}'),
    row('result', '工具结果 · profile · 300 毫秒', '{"样本数":970}'),
    row('step', '第 1 步结束 · 700 毫秒'),
    row('step', '第 2 步开始'),
    row('answer', '回答', '共 970 笔，其中坏样本 136 笔。'),
    row('step', '第 2 步结束 · 200 毫秒'),
    row('finish', '本轮已完成 · 1.1 秒'),
  ])
  const events = nativeShareEvents(snapshot, 'public')
  assert.deepEqual(events.map(item => item.seq), events.map((_, i) => i))
  assert.deepEqual(events.map(item => item.type), [
    'turn/start', 'step/start', 'user/message', 'assistant/message', 'tool/call', 'tool/call',
    'tool/result', 'tool/result', 'step/end', 'step/start', 'assistant/message', 'step/end', 'turn/end',
  ])
  const [intro, final] = events.filter(item => item.type === 'assistant/message')
  assert.deepEqual(intro.data.message.content.map(block => block.type), ['text', 'tool-call', 'tool-call'])
  assert.deepEqual(final.data.message.content, [{type:'text', text:snapshot[9].text}])
  assert.equal(final.data.step, 2)
  assert.equal(events[2].data.source.kind, 'user')
  for (const [head, result] of [[events[4], events[7]], [events[5], events[6]]]) {
    const {message} = result.data
    assert.equal(message.toolCallId, head.data.callId)
    assert.equal(message.source.callId, message.toolCallId)
    assert.equal(result.surfaceOp, 'append')
    assert.deepEqual(result.sourceEventSeqs, [head.seq])
    assert.ok(intro.data.message.content.some(block => block.id === message.toolCallId))
  }
  assert.deepEqual(shareEvents(events).map(item => [item.kind, item.title, item.time]),
    snapshot.map(item => [item.kind, item.title, item.time]))
})

test('原生重试和失败使用已发布的错误摘要；下一轮重新计步', () => {
  const failure = '请求过于频繁，请稍后重试（RATE_LIMIT） · HTTP 429'
  const events = nativeShareEvents(timed([
    row('question', '提问', '查询'),
    row('retry', '模型请求重试 1/5', failure),
    row('retry', '模型请求重试 2/5', failure),
    row('error', '本轮运行失败', failure),
    row('question', '提问', '继续'),
    row('answer', '回答', '已处理'),
  ]))
  const attempts = events.filter(event => event.type === 'llm/retry').map(event => event.data)
  assert.equal(attempts[0].retryId, attempts[1].retryId)
  assert.deepEqual(attempts.map(item => [item.retry, item.maxRetries]), [[1, 5], [2, 5]])
  assert.deepEqual(events.filter(event => event.type === 'llm/retry-started').map(event => event.data.retry), [1, 2])
  const ends = events.filter(event => event.type === 'turn/end')
  assert.deepEqual(ends[0].data.reason, {kind:'error', error:{message:failure, code:'RATE_LIMIT', status:429}})
  assert.deepEqual(ends[1].data, {turn:2, reason:{kind:'completed'}})
  assert.deepEqual(events.filter(event => event.type === 'step/start').map(event => event.data.step), [1, 1])
})

test('仅分享结果时仍能定位调用，缺失的请求和原始私有字段不会被补回', () => {
  const input = [
    {...row('result', '工具调用失败 · test', '失败信息'), time:0, data:{headers:'私有信息'}, sessionId:'原始编号'},
    row('event', '已用工具', '可见说明'),
    row('message', '助手消息', '处理中'),
    row('answer', '回答', '已处理'),
  ]
  const copy = structuredClone(input)
  const events = nativeShareEvents(input)
  assert.deepEqual(input, copy)
  assert.equal(events[0].time, 0)
  assert.equal(events.find(event => event.type === 'tool/call').data.arguments, '')
  assert.equal(events.find(event => event.type === 'tool/result').data.message.isError, true)
  const body = JSON.stringify(events)
  assert.match(body, /可见说明/)
  assert.match(body, /处理中/)
  assert.match(body, /已处理/)
  assert.doesNotMatch(body, /私有信息|原始编号|request\/header|system\/message|reasoning|developer\/message/)
  assert.deepEqual(nativeShareEvents([]), [])
})

test('同名工具并发时保留原生配对，不外发调用 ID，剔除一项输入后不会串用另一项参数', () => {
  const call = id => ({type:'tool/call', data:{callId:'私有编号'+id, name:'target', arguments:id}})
  const result = id => ({type:'tool/result', surfaceOp:'append', data:{
    message:{toolCallId:'私有编号'+id, content:[{type:'text', text:'结果'+id}]},
  }})
  const rows = shareEvents([call('甲'), call('乙'), result('乙'), result('甲')])
  assert.deepEqual(rows.map(row=>row.pair), [1,2,2,1])
  assert.doesNotMatch(JSON.stringify(rows), /私有编号/)
  function pairs(input) {
    const log = nativeShareEvents(input)
    return log.filter(e=>e.type==='tool/result').map(event=>[
      log[event.sourceEventSeqs[0]].data.arguments, event.data.message.content[0].text,
    ])
  }
  assert.deepEqual(pairs(rows), [['乙','结果乙'],['甲','结果甲']])
  assert.deepEqual(pairs(rows.filter((_,i)=>i!==1)), [['','结果乙'],['甲','结果甲']])
  assert.deepEqual(pairs(shareEvents([call('甲'),result('甲'),call('乙'),result('乙')])), [['甲','结果甲'],['乙','结果乙']])
})
