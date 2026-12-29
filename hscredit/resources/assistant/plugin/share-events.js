// 从 DSH 已提交的 SessionEvent 构造公开时间线。只选择可见字段，不复制消息对象、原始流或请求头。
const hidden = '【已隐藏】'
const privateKey = /token|secret|password|passwd|credential|authorization|cookie|(?:api|private|access)[-_]?key|headers?|reference|session[-_]?id|attachment|base64|reasoning|thinking|prompt|path|directory|cwd|^auth$|^env$|^system$|^developer$|工作目录|路径|密钥|口令|密码|令牌|数据引用|附件/i
// 本地文件、终端及跨会话查询可能返回大段原文。保留动作和状态，隐藏输入与输出。
const privateTools = new Set([
  'skill', 'read', 'read_image', 'read_file', 'write', 'edit', 'file_read', 'file_write', 'apply_patch',
  'str_replace_editor', 'grep', 'glob', 'list_dir', 'bash', 'pwsh', 'shell', 'run_code', 'exec_command',
  'write_stdin', 'terminal', 'cordis_inspect', 'list_host', 'change_host', 'present', 'subagent',
  'send_message', 'wait_agent', 'list_agents', 'interrupt_agent', 'load_workspace_dependencies',
])
function privateTool(name) {
  const tool = name.split('__').at(-1).toLowerCase()
  return privateTools.has(tool) || /^(?:session|job|terminal|document|schedule)_/.test(tool)
}

function cleanText(text) {
  return text.replace(/\r\n?/g, '\n')
    .replace(/^(?:> )?衡枢业务上下文[^\n]*\n(?:> )?\x60{3}json\n[\s\S]*?(?:^(?:> )?\x60{3}(?=\s|$)|(?![\s\S]))/gm, '')
    .replace(/^(?:(?:> )?(?:表格|图)数据 · 版本 \d+\n)?(?:> )?【数据引用：[a-f0-9]{32}】$/gim, '')
    .replace(/<think(?:ing)?>[\s\S]*?(?:<\/think(?:ing)?>|$)/gi, '')
    .replace(/(?:-----BEGIN [A-Z ]*PRIVATE KEY-----)[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)/g, hidden)
    .replace(/\b(?:bearer|basic)\s+[^\s"'，；。]+|\b(?:sk|ghp|github_pat)[-_][\w.-]+|\b[a-f0-9]{32,}\b/gi, hidden)
    .replace(/(?:authorization|cookie|(?:api|private|access)[-_]?key|token|password|passwd|secret|session[-_]?id|密钥|密码|令牌)["']?\s*[:=：]\s*[^\n，；。]+/gi, hidden)
    .replace(/\bsession-[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}\b/gi, hidden)
    .replace(/(?:https?:\/\/|file:\/+|[A-Za-z]:[\\/]|\\\\|(?:^|(?<=[\s("'：=]))(?:~|\.{1,2})?\/(?=\S))[^\n"'<>，；。)]+/gm, hidden)
    .replace(/data:[\w.+/-]+;base64,\S+/gi, hidden)
    .replaceAll('\0', '').trim()
}

function visibleText(content) {
  if (!Array.isArray(content)) return ''
  return cleanText(content.filter(block => block.type === 'text' && typeof block.text === 'string').map(block => block.text).join('\n'))
}

// 工具参数和 MCP 结果常为 JSON，按键移除凭据、文件定位、临时授权和非公开上下文。
function toolText(raw) {
  if (raw == null || raw === '') return ''
  let value = raw
  if (typeof raw === 'string') {
    // 保留 JSON 数值的原始表示，避免长整型、金额和极小概率在中间格式化时改变。
    try {
      value = JSON.parse(raw, (_, item, ctx) => typeof item === 'number' && ctx?.source && JSON.rawJSON
        ? JSON.rawJSON(ctx.source) : item)
    }
    catch { return cleanText(raw) }
  }
  return JSON.stringify(value, (key, item) => {
    if (privateKey.test(key) || ['file', 'image', 'reasoning'].includes(item?.type) ||
        ['system', 'developer'].includes(item?.role)) return hidden
    if (typeof item === 'string') return cleanText(item)
    return item
  }, 2)
}

const failures = new Map(Object.entries({
  RATE_LIMIT: '请求过于频繁，请稍后重试', TIMEOUT: '请求超时', TRANSPORT: '连接失败', SERVER: '模型服务暂不可用',
  AUTH: '身份验证失败', QUOTA: '可用额度不足', ACCOUNT_QUOTA: '可用额度不足', CONTENT_REFUSED: '请求被拒绝',
  CONTEXT_WINDOW_EXCEEDED: '超过模型上下文限制', INVALID_REQUEST: '请求参数异常', INVALID_TOOL_ARGUMENTS: '工具参数异常',
  STREAM_CLOSED: '连接中断', EMPTY_RESPONSE: '模型未返回内容', MALFORMED_RESPONSE: '模型响应格式异常',
}))

// 厂商的原始异常可能包含完整请求、认证信息和堆栈，只保留已知类别与 HTTP 状态。
function failureText(failure) {
  const {code, status} = failure || {}
  const message = failures.has(code) ? failures.get(code) + '（' + code + '）' : '请求失败'
  return Number.isInteger(status) && status >= 400 && status < 600 ? message + ' · HTTP ' + status : message
}

const outcomes = new Map(Object.entries({
  completed: '本轮已完成', aborted: '本轮已取消', interrupted: '本轮已中断', blocked: '本轮已阻止',
  'max-tokens': '达到输出长度上限', forked: '会话已分叉',
}))
const progress = new Map(Object.entries({
  pending: '待处理', in_progress: '进行中', completed: '已完成', failed: '失败', error: '失败',
  killed: '已停止', cancelled: '已取消', 'allowed-once': '允许一次', rejected: '已拒绝', unavailable: '无法审批',
}))

function safeName(value) {
  return typeof value === 'string' && /^[\w.-]{1,120}$/.test(value) ? cleanText(value) : ''
}

function elapsed(start, end) {
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || end < start) return ''
  const ms = end - start
  return ' · ' + (ms < 1000 ? ms + ' 毫秒' : Number((ms / 1000).toFixed(2)) + ' 秒')
}

export function shareEvents(events) {
  const rows = [], calls = new Map(), byName = new Map()
  let turnStart, stepStart, answer
  for (const {type, data = {}, surfaceOp, time} of events) {
    const add = (kind, title, text = '') => {
      const row = {kind, title: title.slice(0, 160), text}
      if (Number.isSafeInteger(time) && time >= 0 && time <= 253402214399999) row.time = time
      rows.push(row)
      return row
    }
    if (type === 'turn/start') {
      turnStart = time
      calls.clear()
      byName.clear()
      answer = undefined
    } else if (type === 'step/start' || type === 'step/end') {
      const label = Number.isSafeInteger(data.step) ? '第 ' + data.step + ' 步' : '步骤'
      if (type === 'step/start') {
        stepStart = time
        byName.clear()
        answer = undefined
        add('step', label + '开始')
      } else add('step', label + '结束' + elapsed(stepStart, time))
    } else if (type === 'user/message' && surfaceOp === 'append' && data.source?.kind === 'user') {
      answer = undefined
      const text = visibleText(data.content)
      if (text) add('question', '提问', text)
    } else if (type === 'assistant/message' && surfaceOp === 'append') {
      const blocks = data.message.content
      const text = visibleText(blocks)
      const row = text ? add('message', '助手消息', text) : undefined
      answer = data.interrupted || blocks.some(block => block.type === 'tool-call') ? undefined : row
    } else if (type === 'tool/call' || type === 'tool/ptc-dispatch-start') {
      answer = undefined
      const name = safeName(data.name)
      const row = add('tool', name ? '调用工具 · ' + name : '调用工具', !name || privateTool(name) ? hidden : toolText(data.arguments))
      // 同一步并行调用同名工具时，只用本次分组中的序号关联结果，原调用 ID 不进入分享。
      const call = {name, time, row}
      const first = byName.get(name)
      if (first) {
        first.row.pair = 1
        if (first.result) first.result.pair = 1
        row.pair = ++first.count
      } else {
        call.count = 1
        byName.set(name, call)
      }
      calls.set(data.subCallId ?? data.callId, call)
    } else if ((type === 'tool/result' && surfaceOp === 'append') || type === 'tool/ptc-dispatch') {
      answer = undefined
      const message = type === 'tool/result' ? data.message : data
      const call = calls.get(data.subCallId ?? message.toolCallId ?? message.source?.callId)
      const title = message.isError || data.error ? '工具调用失败' : '工具结果'
      const label = call?.name ? ' · ' + call.name : ''
      let text = hidden
      if (message.isError || data.error) text = failureText(data.error)
      else if (call?.name && !privateTool(call.name)) {
        text = message.content?.filter(block => block.type === 'text').map(block => toolText(block.text)).join('\n') || ''
      }
      const row = add('result', title + label + elapsed(call?.time, time), text)
      if (call) {
        call.result = row
        if (call.row.pair) row.pair = call.row.pair
      }
    } else if (type === 'llm/retry') {
      // llm/retry-started 是同一次重试的启动通知。assistant/attempt 仅含未提交的原始模型流。
      const count = Number.isSafeInteger(data.retry) ? ' ' + data.retry : ''
      const max = Number.isSafeInteger(data.maxRetries) ? '/' + data.maxRetries : ''
      add('retry', '模型请求重试' + count + max, failureText(data.failure))
    } else if (type === 'todo/write') {
      add('event', '更新待办', data.todos.map(todo => (progress.get(todo.status) || '待处理') + ' · ' + cleanText(todo.content)).join('\n'))
    } else if (type === 'approval/asked') {
      add('event', '请求审批', safeName(data.toolName))
    } else if (type === 'approval/decided') {
      add('event', '审批结果', progress.get(data.outcome) || '已处理')
    } else if (type === 'job/registered' || type === 'job/settled') {
      // label 和 detail 可能直接取自终端命令，不纳入外发副本。
      const state = type === 'job/registered' ? '已启动' : progress.get(data.status) || '已结束'
      add('event', '后台任务' + state + elapsed(data.startedAt, data.finishedAt), safeName(data.kind))
    } else if (type === 'tool-workflow/agent-start' || type === 'tool-workflow/agent-end') {
      add('event', '子任务' + (type.endsWith('start') ? '已启动' : progress.get(data.outcome) || '已结束'))
    } else if (type === 'tool-workflow/run-start' || type === 'tool-workflow/run-end') {
      add('event', '工作流' + (type.endsWith('start') ? '已启动' : progress.get(data.stopReason) || '已结束'))
    } else if (type === 'turn/end') {
      const reason = data.reason?.kind
      if (answer && (!reason || reason === 'completed')) {
        answer.kind = 'answer'
        answer.title = '回答'
      }
      if (reason === 'error') add('error', '本轮运行失败' + elapsed(turnStart, time), failureText(data.reason.error))
      else add('finish', (outcomes.get(reason) || '本轮结束') + elapsed(turnStart, time))
      answer = undefined
    }
  }
  return rows
}
