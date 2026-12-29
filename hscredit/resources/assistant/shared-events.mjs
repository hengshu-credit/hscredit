// 将已经勾选、编辑和脱敏的分享记录转成 DSH 的只读 SessionEvent 序列。
// 只构造已知字段。消息与调用编号属于访客会话，不读取或引用原会话的日志、请求头和文件。
const textBlock = text => ({type: 'text', text})
const model = Object.freeze({kind: 'model', provider: 'hscredit', model: '分享会话'})

function failure(text) {
  const code = text.match(/（([A-Z_]+)）/)?.[1] || 'UNKNOWN'
  const status = text.match(/HTTP ([45]\d\d)/)?.[1]
  return {code, message: text, ...(status ? {status: Number(status)} : {})}
}

function outcome(title) {
  if (title.startsWith('本轮已取消')) return {kind: 'aborted', reason: {kind: 'legacy'}}
  if (title.startsWith('本轮已中断')) return {kind: 'interrupted'}
  if (title.startsWith('本轮已阻止')) return {kind: 'blocked'}
  if (title.startsWith('达到输出长度上限')) return {kind: 'max-tokens'}
  if (title.startsWith('会话已分叉')) return {kind: 'forked'}
  return {kind: 'completed'}
}

export function nativeShareEvents(rows, sessionId = 'share') {
  const events = []
  const calls = new Map()
  let turn = 0, step = 0, inTurn = false, inStep = false
  let assistant, retry = 0, answered = false
  let time = rows.find(row => Number.isSafeInteger(row.time))?.time ?? 0
  const id = kind => sessionId + '-' + kind + '-' + events.length
  function append(type, data, surface = false) {
    const event = {type, seq: events.length, time, data}
    if (surface) event.surfaceOp = 'append'
    events.push(event)
    return event
  }
  function closeStep() {
    if (inStep) append('step/end', {turn, step})
    inStep = false
    assistant = undefined
    retry = 0
    calls.clear()
  }
  function closeTurn(reason = {kind: 'completed'}) {
    closeStep()
    if (inTurn) append('turn/end', {turn, reason})
    inTurn = answered = false
    step = 0
  }
  function startStep() {
    if (inStep) return
    append('step/start', {turn, step: ++step})
    inStep = true
  }
  function reply(content) {
    // 一个原生步骤只能有一次助手消息结算。旧快照可能没有保留步骤边界。
    if (assistant) {
      closeStep()
      startStep()
    }
    assistant = {id: id('assistant'), role: 'assistant', source: model, content}
    append('assistant/message', {turn, step, message: assistant, stream: []}, true)
  }
  function call(name, args) {
    const callId = id('call')
    const block = {type: 'tool-call', id: callId, name, arguments: args}
    if (assistant) assistant.content.push(block)
    else reply([block])
    return append('tool/call', {turn, step, callId, name, arguments: args})
  }
  for (const {kind, title, text, pair, time: stamp} of rows) {
    const startsStep = kind === 'step' && title.includes('开始')
    if (answered && (startsStep || kind === 'question')) closeTurn()
    if (Number.isSafeInteger(stamp)) time = stamp
    if (!inTurn) {
      append('turn/start', {turn: ++turn})
      inTurn = true
    }
    if (kind === 'finish' || kind === 'error') {
      closeTurn(kind === 'error' ? {kind: 'error', error: failure(text || title)} : outcome(title))
      continue
    }
    if (kind === 'step' && title.includes('结束')) {
      closeStep()
      continue
    }
    if (startsStep) closeStep()
    startStep()
    if (startsStep) continue
    if (kind === 'question') {
      append('user/message', {id: id('user'), role: 'user', source: {kind: 'user'}, content: [textBlock(text)]}, true)
    } else if (kind === 'answer' || kind === 'message') {
      reply([textBlock(text)])
      answered = kind === 'answer'
    } else if (kind === 'tool' || kind === 'result') {
      // 历史快照只保留了工具名。同名调用按先后取用，交错返回的不同工具按名称配对。
      const name = title.match(/^(?:调用工具|工具结果|工具调用失败) · ([\w.-]+)(?: · |$)/)?.[1] || '分享工具'
      const key = pair ? name + ':' + pair : name
      const queue = calls.get(key) || []
      if (kind === 'tool') {
        queue.push(call(name, text))
        calls.set(key, queue)
      } else {
        // 分享者可只勾选结果，补一个没有入参的调用头供两个原生视图定位。
        const head = queue.shift() || call(name, '')
        const {callId} = head.data
        const message = {
          id: id('tool'), role: 'tool', source: {kind: 'tool', callId}, toolCallId: callId,
          content: [textBlock(text)], isError: title.startsWith('工具调用失败'),
        }
        append('tool/result', {turn, step, message}, true).sourceEventSeqs = [head.seq]
      }
    } else if (kind === 'retry') {
      const max = Number(title.match(/\/(\d+)$/)?.[1])
      const attempt = {turn, step, retryId: sessionId + '-retry-' + turn + '-' + step, retry: ++retry}
      append('llm/retry', {
        ...attempt, provider: model.provider, policyKey: 'share', delayMs: 0, failure: failure(text),
        ...(Number.isSafeInteger(max) ? {mode: 'normal', maxRetries: max} : {mode: 'always'}),
      })
      append('llm/retry-started', attempt)
    } else {
      // 仅剩文字的审批、任务等记录以只读通知呈现，不重建真实操作或交互请求。
      append('user/message', {
        id: id('notice'), role: 'user', source: {kind: 'share', form: 'notice', summary: title.slice(0, 120)},
        content: [textBlock([title, text].filter(Boolean).join('\n'))],
      }, true)
    }
  }
  closeTurn()
  return events
}
