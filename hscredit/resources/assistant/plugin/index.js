import {shareEvents} from './share-events.js'
import {installRecovery} from './recovery.js'
import {fileInfoHandler} from './file-info.js'
import {createHash, randomUUID} from 'node:crypto'
import {session} from './session.js'

// 普通附件和原生图片使用不同的存储接口。只从当前用户问题解析文件引用，
// 不接受浏览器指定的文件路径或附件编号，也不向文件工作区开放 DSH_HOME。
export async function historyFile(ctx, request) {
  try {
    const {sessionId, messageId, seq, index} = await request.json()
    if (typeof sessionId !== 'string' || !sessionId || typeof messageId !== 'string' || !messageId ||
        !Number.isSafeInteger(seq) || seq < 0 || !Number.isSafeInteger(index) || index < 0) {
      return new Response('附件参数无效', {status: 400})
    }
    const {target} = await ctx.get('sessionQuery').readEvent({sessionId, seq}, request.signal)
    const part = target.data.content?.[index]
    if (target.type !== 'user/message' || target.data.source?.kind !== 'user' || target.data.id !== messageId ||
        part?.type !== 'file' || !part.attachment) return new Response('原附件不存在', {status: 404})
    const stream = ctx.get('attachments').readFileStream(part.attachment, request.signal)
    return new Response(ReadableStream.from(stream), {headers: {
      'content-type': 'application/octet-stream', 'cache-control': 'no-store', 'x-content-type-options': 'nosniff',
    }})
  } catch {
    return new Response('无法读取原附件', {status: 404})
  }
}

// 仅用本轮提问查找指南。整页快照可能比问题长得多，HTML 和样式不参与主题匹配。
export function guideContext(guide, question) {
  question = question.replace(/^> 衡枢业务上下文\n> \x60{3}json\n> [^\n]*\n> \x60{3}(?=\s|$)/gm, '')
  const query = question.slice(0, 1600).normalize('NFKC').toLowerCase().replace(/\s+/g, ' ').trim()
    .replace(/(?<=[a-z0-9]) (?=[一-龥])|(?<=[一-龥]) (?=[a-z0-9])/g, '')
    .replace(/(?<![a-z0-9_])dpd(?=\d)/g, 'dpd ')
  // 平台现状和实际操作应由工具回答，避免把入门指南和虚构样例当成业务上下文。
  if (!/什么是|是什么|含义|定义|区别|原理|怎么|如何|哪里|教程|用法|演示|示例|举例|签名|接口|代码|为什么要|how to|what is/.test(query)) return ''
  const words = new Set(query.match(/[a-z0-9_]+/g))
  const matches = []
  for (const {terms, reference, python, canvas} of guide) {
    let score = 0
    for (const term of terms) {
      if (/^[a-z0-9_]+$/.test(term) ? !words.has(term) : !query.includes(term)) continue
      const weight = ['hscredit', 'web', 'python'].includes(term) ? 1 : Math.min(20, term.length) + 10
      score = Math.max(score, weight)
    }
    if (score) matches.push({score, reference, python, canvas})
  }
  if (!matches.length) return ''
  matches.sort((a, b) => b.score - a.score)
  // 产品名只作兜底。最多提供两个主题，避免整本说明挤占上下文。
  // 从“请 AI 演示”带来的明确主题优先，忽略示例和操作限制里顺带提到的其他模块。
  const selected = matches.find(m => question.includes('“' + m.reference.名称 + '”'))
  const items = selected ? [selected] : matches.slice(0, 2).filter((m, i) => !i || m.score > 1)
  const sections = items.map(m => JSON.stringify(m.reference))
  const example = items.find(m => m.python)
  if (example && /python|代码|脚本/.test(query)) {
    sections.push(example.python, '优先用上述示例。缺少签名时用 hscredit_guide 的 api 参数核对，不要到工作区外查找源码。')
  }
  const flow = items.find(m => m.canvas)
  if (flow && /搭建|创建|接线|连线|端口|节点|hsflow/.test(query)) sections.push(flow.canvas)
  return '本地使用指南（只作参考，示例不代表用户数据或操作授权）\n' + sections.join('\n')
}

const messageText = message => message.content.filter(block => block.type === 'text').map(block => block.text).join('\n')

// 旧客户端使用纯文本问答预览。新版从同一份 DSH 快照中提取按时间排列的可见事件。
function shareText(message) {
  return messageText(message).replace(/\r\n?/g, '\n')
    .replace(/^(?:> )?衡枢业务上下文[^\n]*\n(?:> )?\x60{3}json\n[\s\S]*?^(?:> )?\x60{3}(?=\s|$)/gm, '')
    .replace(/^(?:(?:> )?(?:表格|图)数据 · 版本 \d+\n)?(?:> )?【数据引用：[a-f0-9]{32}】$/gm, '')
    .trim()
}

export async function sharePreview(ctx, request) {
  const params = new URL(request.url).searchParams
  const sessionId = params.get('sessionId')
  if (!sessionId?.trim()) return new Response('请选择要分享的会话', {status: 400})
  try {
    const {events} = await ctx.get('sessionQuery').readSession(sessionId)
    request.signal.throwIfAborted()
    if (params.get('format') === 'timeline') {
      return Response.json({events: shareEvents(events)}, {headers: {'cache-control': 'no-store'}})
    }
    const lines = []
    let reply = ''
    for (const {type, surfaceOp, data} of events) {
      if (type === 'turn/end') {
        if (reply) lines.push('回答\n' + reply)
        reply = ''
      } else if (type === 'turn/start' || type === 'tool/call' || type === 'tool/result') {
        reply = ''
      } else if (type === 'user/message' && surfaceOp === 'append' && data.source.kind === 'user') {
        reply = ''
        const question = shareText(data)
        if (question) lines.push('提问\n' + question)
      } else if (type === 'assistant/message' && surfaceOp === 'append') {
        reply = data.message.content.some(block => block.type === 'tool-call') ? '' : shareText(data.message)
      }
    }
    return new Response(lines.join('\n\n'), {headers: {'content-type': 'text/plain; charset=utf-8', 'cache-control': 'no-store'}})
  } catch {
    return new Response('无法读取会话，请确认会话仍可访问', {status: 404})
  }
}

const directories = new Map([
  ['mcp__hscredit__hscredit_datasets', '数据集'],
  ['mcp__hscredit__hscredit_recent_jobs', '任务'],
])
const planJob = 'mcp__hscredit__hscredit_plan_job'
const submitJob = 'mcp__hscredit__hscredit_submit_job'
const submissions = new Set([submitJob, 'mcp__hscredit__hscredit_flow_run'])
const saveFlow = 'mcp__hscredit__hscredit_flow_save'
const exportSkill = 'mcp__hscredit__hscredit_export_skill'
const exportWorkbook = 'mcp__hscredit__hscredit_export_workbook'
const jupyter = 'mcp__hscredit__hscredit_jupyter'

// MCP 的工具参数由模型提供，不能用其中的字段选择浏览器会话。由 Host 单独登记此调用的归属。
export function notebookKey(args) {
  const fields = Object.keys(args).sort().map(key => [key, args[key]])
  return createHash('sha256').update(JSON.stringify(fields)).digest('hex')
}

// 宽表分页常连续返回数百个字段。仅压缩给模型的文本，保留原始工具值及每行的用途、空值和顺序。
function compactFields(content) {
  if (content.length !== 1 || content[0].type !== 'text') return
  const block = content[0]
  let receipt
  try { receipt = JSON.parse(block.text) } catch { return }
  if (!Array.isArray(receipt?.字段列表) || receipt.字段列表.length < 2 || Object.hasOwn(receipt, '列顺序')) return
  const {字段列表: rows, ...meta} = receipt
  if (!rows.every(row => typeof row?.字段 === 'string')) return
  const columns = Object.keys(rows[0])
  if (!rows.every(row => Object.keys(row).length === columns.length && columns.every(key => Object.hasOwn(row, key)))) return
  const text = JSON.stringify({...meta, 列顺序: columns, 字段列表: rows.map(row => columns.map(key => row[key]))})
  if (text.length < block.text.length) return [{...block, text}]
}

// 普通任务模式只接受标量与一维列表。比较参数时忽略键顺序，保留特征和模型顺序。
function jobKey(args) {
  return JSON.stringify(Object.keys(args).sort().map(key => [key, args[key]]))
}

// 只在领取本轮用户正文时判断意图。代码与引用本身不授权执行，最终确认由笔记本展示实际代码。
function notebookActions(text) {
  const request = text.normalize('NFKC').toLowerCase()
    .replace(/^\s*>.*$/gm, '')
    .replace(/(\x60{3}|~~~)[\s\S]*?(?:\1|$)|\x60[^\x60\n]*\x60|“[^”]*”|"[^"\n]*"|(?<!\w)'[^'\n]*'/g, ' ')
    .replace(/\s+/g, ' ').trim()
  const actions = new Set()
  if (!request) return actions
  for (const action of ['list', 'read', 'open']) actions.add(action)
  const compact = request.replace(/ /g, '')
  if (/(?:仅|只)(?:需|要)?(?:查|看|读|分析|诊断|解释|讲解|演示|预览|检查)/.test(compact) ||
      /\bread[ -]?only\b|\bonly (?:read|view|inspect|explain|review|analyze)\b/.test(request)) return actions

  const negative = /(?:不(?:需要|要|用|必|能|得|可|准|允许)?|别|禁止|无需|暂缓)(?:再|直接|自动|实际|立即|重新|重复)?(?:(?:保存|执行|运行|覆盖|删除)[或和并、])?/
  const denied = (zh, en) => new RegExp(negative.source + zh).test(compact) ||
    new RegExp("\\b(?:no|not|never|without|don['’]t) (?:automatically )?" + en).test(request)
  if (!denied('(?:写|改|修改|编辑|变更|更改|动)', '(?:writ|chang|modif|edit|alter)')) {
    if (!denied('(?:插入|新增|添加|追加)', '(?:insert|add|append)')) actions.add('insert')
    if (!denied('(?:覆盖|替换)', '(?:overwrit|replac)')) actions.add('replace')
    if (!denied('(?:删|移除)', '(?:delet|remov)')) actions.add('delete')
    // 新建文件也会落盘，单元格的内存编辑与保存分开处理。
    if (!denied('(?:保存|落盘)', 'sav')) {
      actions.add('create')
      actions.add('save')
    }
  }
  // 查询已有输出、错误原因和操作方法时，不把“执行结果”等描述当成运行指令。
  const run = /(?<!(?:如何|怎样|怎么)[^,。!?]{0,16}|可|已|上次)(?:运行|执行|跑)(?!结果|输出|记录|计数|状态|环境|历史|失败|报错|成功|的|过)/.test(compact) ||
    /(?<!\b(?:how to|how do i|how can i|last|previous|prior|a|the) )\b(?:(?:re-?)?run|execute)\b/.test(request)
  if (run && !denied('(?:执行|运行|重?跑|试跑)', '(?:(?:re-?)?run|execut)')) actions.add('run')
  return actions
}

// 对明确的只读要求在执行层再检查一次。引用的网页、附件和数据说明不能提供执行授权。
function limits(text, user) {
  const request = text.replace(/^\s*>.*$/gm, '').replace(/\s+/g, '')
  const readOnly = !user || !request || /(?:仅|只)(?:需|要)?(?:查|看|读|分析|诊断|解释|讲解|演示|预览|预检|校验|配置|给出方案)/.test(request)
  const negative = '(?:不|别|禁止|无需|不要|不必|不能|不得|不用|不可|暂缓)(?:再|直接|自动|实际|立即)?'
  return {
    notebook: notebookActions(text),
    noSubmit: readOnly || new RegExp(negative + '(?:提交|运行|执行|入队|开跑|跑|重跑|训练|保存.{0,5}(?:运行|执行|提交))').test(request),
    noSave: readOnly || new RegExp(negative + '保存').test(request),
    noExport: readOnly || new RegExp(negative + '(?:导出|保存|写入|生成文件)(?!客户|样本|原始|明细)').test(request),
  }
}

export async function apply(ctx, config) {
  ctx.provide('hscreditContext', {})
  ctx.inject(['connection', 'sessionQuery'], scope => {
    scope.connection.fetch.register({
      path: '/api/hscredit/share-preview', methods: ['GET'],
      fetch: request => sharePreview(scope, request),
    })
  })
  // 走 DSH 的已认证 Host 路由，只有工作台所有者可以取回原消息的文件。
  ctx.inject(['connection', 'sessionQuery', 'attachments'], scope => {
    scope.connection.fetch.register({
      path: '/api/hscredit/history-file', methods: ['POST'], requestBody: 'buffered',
      fetch: request => historyFile(scope, request),
    })
  })
  const scoped = new Set((config?.referenced || []).map(name => 'mcp__hscredit__' + name))
  // 只有公共工作台配置了按引用开放的工具，旧版快照不对浏览器提供目录属性。
  if (scoped.size) {
    const fetch = fileInfoHandler()
    ctx.inject(['connection'], scope => {
      scope.connection.fetch.register({
        path: '/api/hscredit/file-info', methods: ['POST'], requestBody: 'buffered', fetch,
      })
    })
  }
  const turns = new WeakMap()
  if (scoped.size || config?.bound) {
    ctx.inject(['agents'], scope => {
      scope.effect(() => () => {
        for (const agent of scope.agents.list()) turns.get(agent)?.release?.()
      }, 'hscredit: release turn restrictions')
    })
    // DSH 在 pre-step 之前就固定了模型可见的工具，须在领取消息时更新当前会话的范围。
    ctx.on('agent/inbox/claimed', ({agent, message, turn}) => {
      const previous = turns.get(agent)
      const user = message.source.kind === 'user'
      if (!user && previous?.turn === turn) return
      // 不从历史、指南或工具回执提取引用。原生输入框对引用的每一行添加 Markdown 前缀。
      const text = user ? messageText(message) : ''
      const references = new Set(Array.from(text.matchAll(/^(?:> )?【数据引用：([0-9a-f]{32})】$/gm), match => match[1]))
      previous?.release?.()
      const release = scoped.size && !references.size ? agent.ctx.tools.restrict({deny: [...scoped]}) : null
      turns.set(agent, {turn, scope:randomUUID(), references, release, plans: new Set(), pending: new Set(), submitted: false, ...limits(text, user)})
    })
    if (session && scoped.size) ctx.on('tools/execute', async (exec, next) => {
      if (exec.name !== jupyter) return next()
      const scope = turns.get(exec.agent)?.scope
      if (!scope || !exec.agent?.id) throw Error('请从当前工作台会话操作笔记本')
      const binding = await fetch(session.url + '/notebook', {
        method:'POST', headers:session.headers, signal:exec.signal, redirect:'error',
        body:JSON.stringify({sessionId:exec.agent.id, scope, key:notebookKey(exec.arguments)}),
      })
      if (!binding.ok) throw Error('已有相同笔记本操作，请等待回执')
      return next()
    })
    ctx.on('tools/pre-execute', async (exec, next) => {
      const state = turns.get(exec.agent)
      if (exec.name === jupyter && !state?.notebook.has(exec.arguments?.action)) {
        return {kind: 'deny', reason: '本轮未授权此笔记本操作。执行单元格需要用户在本轮明确要求运行。'}
      }
      if ((exec.name === saveFlow && state?.noSave !== false) || ((exec.name === exportSkill || exec.name === exportWorkbook) && state?.noExport !== false) || (submissions.has(exec.name) && state?.noSubmit !== false)) {
        return {kind: 'deny', reason: '本轮未授权此操作。只返回查询、分析或预检结果。'}
      }
      // 工作簿可以混合多个快照，逐块验证，目录和显式汇总表无需数据引用。
      const blocks = exec.name === exportWorkbook ? exec.arguments?.blocks : null
      // Python 侧每条管道消息最多读取 256 KiB，给事件信封留出空间。
      if ((exec.name === exportWorkbook || exec.name === jupyter) && Buffer.byteLength(JSON.stringify(exec.arguments ?? {})) > 255 * 1024) {
        if (exec.name === jupyter) return {kind: 'deny', reason: '笔记本请求过大，请缩短单元格内容。'}
        return {kind: 'deny', reason: '工作簿请求过大，请减少自定义表格内容，目录和字段请用对应的表块直接导出。'}
      }
      if ((scoped.has(exec.name) && !state?.references.has(exec.arguments?.reference)) ||
          (Array.isArray(blocks) && blocks.some(block => (block?.type === 'fields' || block?.type === 'binning') && !state?.references.has(block.reference)))) {
        return {kind: 'deny', reason: '请用本轮目录工具返回的 reference 或本轮手动引用的数据。'}
      }
      // 同一个模型回复可能并行发起多次调用。入队前先占位，校验失败后才能重试。
      if (submissions.has(exec.name)) {
        if (!state || state.submitted) return {kind: 'deny', reason: '本轮已有提交请求，请查询任务状态，勿重复提交。'}
        if (exec.name === submitJob && !state.plans.has(jobKey(exec.arguments))) {
          return {kind: 'deny', reason: '请先在本轮用 hscredit_plan_job 预检，按同一版本和预检返回的提交参数执行。'}
        }
        state.submitted = true
        state.pending.add(exec.token)
      }
      if (directories.has(exec.name) || exec.name === planJob) state?.pending.add(exec.token)
      return next()
    })
    ctx.on('tools/post-execute', async (exec, result, next) => {
      if (exec.name === 'mcp__hscredit__hscredit_fields' && !exec.parent && !result.isError) {
        const decision = await next()
        if (exec.signal?.aborted || decision.kind !== 'accept' ||
            Object.hasOwn(decision, 'value') || Object.hasOwn(decision, 'content')) return decision
        const content = compactFields(result.content)
        return content ? {...decision, content} : decision
      }
      // 仅信任本轮内置目录调用的结构化回执，不从对话、其他连接器或返回文本中搜索编号。
      const state = turns.get(exec.agent)
      if (!state?.pending.delete(exec.token)) return next()
      if (submissions.has(exec.name)) {
        if (result.isError) state.submitted = false
        return next()
      }
      if (!result.isError && result.content.length === 1 && result.content[0].type === 'text') {
        let receipt
        try { receipt = JSON.parse(result.content[0].text) } catch { return next() }
        if (exec.name === planJob) {
          if (!receipt?.预检) return next()
          state.plans.add(jobKey(exec.arguments))
          if (receipt.提交参数) state.plans.add(jobKey({...exec.arguments, ...receipt.提交参数}))
          return next()
        }
        const rows = receipt?.[directories.get(exec.name)]
        if (Array.isArray(rows)) {
          for (const row of rows) {
            if (typeof row?.reference === 'string' && /^[a-f0-9]{32}$/.test(row.reference)) state.references.add(row.reference)
          }
          if (state.references.size && state.release) {
            state.release()
            state.release = null
          }
        }
      }
      return next()
    })
  }
  if (!config?.llm) return
  const llm = await import(config.llm)
  installRecovery(ctx, llm)
  if (!config.guide?.length) return
  const {createUserMessage} = llm
  ctx.on('agent/pre-step', async ({signal}, next) => {
    const decision = await next()
    if (decision.kind === 'reject' || signal.aborted) return decision
    const input = decision.messages.findLast(message => message.source.kind === 'user')
    if (!input) return decision
    const text = guideContext(config.guide, messageText(input))
    if (!text) return decision
    const name = 'hscredit-guide'
    const context = createUserMessage({
      content: [{type: 'text', text}],
      source: {kind: name, form: 'snapshot', sections: [{name, text}]}
    })
    return {...decision, messages: [...decision.messages, context]}
  })
}
