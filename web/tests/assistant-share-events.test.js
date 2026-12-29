import assert from 'node:assert/strict'
import test from 'node:test'
import {shareEvents} from '../../hscredit/resources/assistant/plugin/share-events.js'
import {sharePreview} from '../../hscredit/resources/assistant/plugin/index.js'

const text = value => ({type: 'text', text: value})
const event = (type, data = {}) => ({type, data})
const append = (type, data) => ({...event(type, data), surfaceOp: 'append'})
const question = (...content) => append('user/message', {source: {kind: 'user'}, content})
const message = (...content) => append('assistant/message', {message: {content}, stream: [{text: '原始流'}]})
const end = (kind = 'completed', error) => event('turn/end', {reason: {kind, error}})

test('时间线和旧式纯文字预览均只读取指定会话，禁止缓存，事件和请求元数据不随结果返回', async () => {
  const reads = []
  const ctx = {get: name => {
    assert.equal(name, 'sessionQuery')
    return {readSession: async id => {
      reads.push(id)
      return {events: [
        event('turn/start'), question(text('问')), message(text('中间回复')), event('request/header', {key: '内部凭据'}),
        message(text('答')), end(),
      ], path: '内部目录'}
    }}
  }}
  const route = 'http://localhost/api/hscredit/share-preview?sessionId=指定会话'
  const timeline = await sharePreview(ctx, new Request(route + '&format=timeline'))
  assert.equal(timeline.headers.get('cache-control'), 'no-store')
  assert.match(timeline.headers.get('content-type'), /^application\/json/)
  const payload = await timeline.json()
  assert.deepEqual(payload.events.map(row => row.kind), ['question', 'message', 'answer', 'finish'])
  assert.doesNotMatch(JSON.stringify(payload), /指定会话|内部凭据|内部目录/)
  const legacy = await sharePreview(ctx, new Request(route))
  assert.equal(await legacy.text(), '提问\n问\n\n回答\n答')
  assert.deepEqual(reads, ['指定会话', '指定会话'])
})

test('文件补丁、终端、后台任务及跨会话检索只记录动作；数据工具保留精度与合法业务字段', () => {
  const names = ['apply_patch', 'terminal_send', 'job_output', 'session_event_read', 'mcp__example__read_file']
  const input = names.flatMap(name => [
    event('tool/call', {callId: name, name, arguments: '{"patch":"内部文件"}'}),
    append('tool/result', {message: {toolCallId: name, content: [text('内部文件正文')]}}),
  ])
  const rows = shareEvents([
    ...input, event('tool/call', {callId: 'id', name: 'summary', arguments: '{"主体":9007199254740993,"金额":0.100,"概率":1e-400}'}),
    append('tool/result', {message: {toolCallId: 'id', content: [text('{"auth":"内部令牌","内容":[{"role":"system","content":"内部指令"}]}')]}}),
    message(text('session-12345678-1234-1234-1234-123456789012')), end(),
  ])
  assert.deepEqual(rows.slice(0, input.length).map(r => r.kind), names.flatMap(() => ['tool', 'result']))
  assert.match(rows[input.length].text, /9007199254740993[\s\S]*0\.100[\s\S]*1e-400/)
  assert.doesNotMatch(JSON.stringify(rows), /内部|12345678/)
})

test('多轮记录保留步骤、中间消息与交错工具时间顺序，按调用编号配对结果，区分每轮的最终回答', () => {
  const input = [
    event('turn/start'), event('step/start', {step: 1}), question(text('看下分数')),
    message(text('先统计'), {type: 'tool-call', arguments: '不从消息重复取参'}),
    event('tool/call', {callId: 'a', name: 'hscredit_profile', arguments: '{"field":"评分"}'}),
    event('tool/call', {callId: 'b', name: 'hscredit_target', arguments: '{"target":"FPD"}'}),
    append('tool/result', {message: {toolCallId: 'b', content: [text('{"坏样本":12}')]}}),
    append('tool/result', {message: {source: {callId: 'a'}, content: [text('均分 560')]}}),
    event('step/end', {step: 1}), event('step/start', {step: 2}),
    message(text('正在核对')), message(text('合计 30 笔')), event('step/end', {step: 2}), end(),
    event('turn/start'), question(text('继续')), message(text('继续分析')), end(),
  ].map((item, index) => ({...item, time: 1700000000000 + index * 100, seq: index}))
  const rows = shareEvents(input)
  assert.deepEqual(rows.map(row => row.kind), [
    'step', 'question', 'message', 'tool', 'tool', 'result', 'result', 'step', 'step', 'message', 'answer',
    'step', 'finish', 'question', 'answer', 'finish',
  ])
  assert.deepEqual(rows.map(row => row.time), input.filter(item => item.type !== 'turn/start').map(item => item.time))
  for (const row of rows) {
    assert.deepEqual(Object.keys(row).sort(), ['kind', 'text', 'time', 'title'])
    assert(row.title.length > 0 && row.title.length <= 160)
    assert.equal(typeof row.text, 'string')
  }
  assert.deepEqual(JSON.parse(rows[3].text), {field: '评分'})
  assert.match(rows[5].title, /hscredit_target.*100 毫秒/)
  assert.deepEqual(JSON.parse(rows[5].text), {坏样本: 12})
  assert.match(rows[6].title, /hscredit_profile.*300 毫秒/)
  assert.equal(rows[6].text, '均分 560')
  assert.equal(rows[10].text, '合计 30 笔')
  assert.doesNotMatch(JSON.stringify(rows), /原始流|不从消息重复取参/)
})

test('只选可见文字，去除隐藏推理、内部指引、附件、临时授权、本机路径和嵌套凭据', () => {
  const id = 'f'.repeat(32)
  const page = '> 衡枢业务上下文\n> \x60\x60\x60json\n> {"html":"页面原文"}\n> \x60\x60\x60'
  const privateData = {headers: {Authorization: '密文'}, config: {apiKey: '密文', password: '密文'}, reference: id}
  const rows = shareEvents([
    event('request/header', {header: {config: privateData}}), event('session/title', {title: '内部标题'}),
    append('system/message', {message: {content: [text('内部指令')]}}),
    append('developer/message', {message: {content: [text('内部指令')]}}),
    append('user/message', {source: {kind: 'hscredit-guide'}, content: [text('内部指令')]}),
    {...question(text('替换消息')), surfaceOp: 'replace'},
    question(text(page + '\n> 表格数据 · 版本 4\n> 【数据引用：' + id + '】\n请统计'),
      {type: 'file', attachment: {name: '内部合同'}}, {type: 'image', attachment: {bytes: '附件字节'}}),
    event('tool/call', {name: 'mcp__hscredit__hscredit_profile', callId: '1', arguments: JSON.stringify({...privateData, feature: '年龄'})}),
    append('tool/result', {message: {toolCallId: '1', content: [text(JSON.stringify({...privateData, 数量: 7}))]}, meta: {raw: '原始结果'}}),
    message({type: 'reasoning', text: '隐藏推理'}, text('<think>隐藏推理</think>正常回答\nD:\\资料\\私有文件.xlsx\n/home/admin/私有文档\nBearer 密文\nsk-private123')),
    end(),
  ])
  assert.deepEqual(rows.map(row => row.kind), ['question', 'tool', 'result', 'answer', 'finish'])
  assert.equal(rows[0].text, '请统计')
  assert.equal(JSON.parse(rows[1].text).feature, '年龄')
  assert.equal(JSON.parse(rows[2].text).数量, 7)
  assert.match(rows[3].text, /正常回答/)
  assert.doesNotMatch(JSON.stringify(rows), /密文|隐藏推理|内部|附件字节|原始结果|私有|页面原文|数据引用|衡枢业务|替换消息|sk-private|f{32}/)
})

test('重试只计一次，异常使用安全分类与状态，不公开原始响应和堆栈', () => {
  const failure = {code: 'RATE_LIMIT', status: 429, message: '凭据原文', requestId: '内部编号'}
  const rows = shareEvents([
    question(text('计算')), event('assistant/attempt', {stream: ['内部流']}),
    event('llm/retry', {retry: 1, maxRetries: 5, failure}), event('llm/retry-started', {retry: 1}),
    event('llm/retry', {retry: 2, maxRetries: 5, failure}), end('error', failure),
  ])
  assert.deepEqual(rows.map(row => row.kind), ['question', 'retry', 'retry', 'error'])
  assert.match(rows[1].title, /1\/5/)
  assert.match(rows[2].title, /2\/5/)
  assert.match(rows[3].text, /RATE_LIMIT.*429/)
  assert.doesNotMatch(JSON.stringify(rows), /凭据原文|内部/)
})

test('嵌套工具显示子调用，文件与脚本工具不泄露原文，失败和打断不冒充最终回答', () => {
  const rows = shareEvents([
    event('tool/call', {callId: 'parent', name: 'run_code', arguments: '{"code":"脚本原文"}'}),
    event('tool/ptc-dispatch-start', {subCallId: 'child', name: 'sum', arguments: {x: 1, y: 2}}),
    event('tool/ptc-dispatch', {subCallId: 'child', content: [text('3')]}),
    append('tool/result', {message: {toolCallId: 'parent', content: [text('脚本输出')]}}),
    event('tool/call', {callId: 'file', name: 'read', arguments: '{"file":"合同原文"}'}),
    append('tool/result', {message: {toolCallId: 'file', content: [text('合同原文')]}}),
    append('tool/result', {message: {toolCallId: 'unknown', isError: true, content: [text('异常明细')]}, error: {code: '敏感', reason: '私密原因'}}),
    message(text('部分回复')), end('aborted'),
  ])
  assert.equal(rows[2].text, '3')
  assert.match(rows[2].title, /sum/)
  assert.match(rows[6].title, /失败/)
  assert.equal(rows[7].kind, 'message')
  assert.match(rows[8].title, /已取消/)
  assert.doesNotMatch(JSON.stringify(rows), /脚本|合同|异常明细|敏感|私密原因/)
})

test('保留正常分式、百分比和路径后的中文，保留可见进度但不包含任务命令、审批理由和子会话标识', () => {
  const questionText = 'A / B、A/B、坏账金额 / 总金额、坏账金额/总金额、19.2% 和 7/30。'
  const rows = shareEvents([
    question(text(questionText)), event('todo/write', {todos: [{status: 'in_progress', content: '统计坏账金额 / 总金额'}]}),
    event('approval/asked', {toolName: 'read', reason: '不应泄露的理由'}),
    event('approval/decided', {outcome: 'allowed-once'}),
    event('job/registered', {kind: 'shell', label: '不应泄露的命令'}),
    event('tool-workflow/run-start'), event('tool-workflow/agent-start', {childId: '不应泄露的编号'}),
    event('tool-workflow/agent-end', {outcome: 'failed'}), event('tool-workflow/run-end', {stopReason: 'error'}),
    event('job/settled', {kind: 'shell', status: 'completed', startedAt: 1, finishedAt: 1001, detail: '不应泄露的详情'}),
    message(text('结果位于 /home/用户/不应泄露.csv。坏账率为 19.2%。')), end(),
  ])
  assert.equal(rows[0].text, questionText)
  assert.equal(rows[1].text, '进行中 · 统计坏账金额 / 总金额')
  assert.equal(rows[3].text, '允许一次')
  assert.match(rows[7].title, /子任务失败/)
  assert.match(rows[9].title, /后台任务已完成 · 1 秒/)
  assert.match(rows[10].text, /。坏账率为 19.2%。$/)
  assert.doesNotMatch(JSON.stringify(rows), /不应泄露/)
})
