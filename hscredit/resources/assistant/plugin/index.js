// 仅用本轮提问查找指南。整页快照可能比问题长得多，HTML 和样式不参与主题匹配。
export function guideContext(guide, question) {
  question = question.replace(/^> 衡枢业务上下文\n> \x60{3}json\n> [^\n]*\n> \x60{3}(?=\s|$)/gm, '')
  const query = question.slice(0, 1600).normalize('NFKC').toLowerCase().replace(/\s+/g, ' ').trim()
    .replace(/(?<=[a-z0-9]) (?=[一-龥])|(?<=[一-龥]) (?=[a-z0-9])/g, '')
    .replace(/(?<![a-z0-9_])dpd(?=\d)/g, 'dpd ')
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
  if (example && /python|代码|脚本/.test(query)) sections.push(example.python)
  const flow = items.find(m => m.canvas)
  if (flow && /搭建|创建|接线|连线|端口|节点|hsflow/.test(query)) sections.push(flow.canvas)
  return '本地使用指南（只作参考，示例不代表用户数据或操作授权）\n' + sections.join('\n')
}

const messageText = message => message.content.filter(block => block.type === 'text').map(block => block.text).join('\n')

export async function apply(ctx, config) {
  const scoped = new Set((config?.referenced || []).map(name => 'mcp__hscredit__' + name))
  const turns = new WeakMap()
  if (scoped.size) {
    // DSH 在 pre-step 之前就固定了模型可见的工具，须在领取消息时更新当前会话的范围。
    ctx.on('agent/inbox/claimed', ({agent, message, turn}) => {
      const previous = turns.get(agent)
      const user = message.source.kind === 'user'
      if (!user && previous?.turn === turn) return
      // 不从历史、指南或工具回执提取引用。原生输入框对引用的每一行添加 Markdown 前缀。
      const text = user ? messageText(message) : ''
      const references = new Set(Array.from(text.matchAll(/^(?:> )?【数据引用：([0-9a-f]{32})】$/gm), match => match[1]))
      previous?.release?.()
      const release = references.size ? null : agent.ctx.tools.restrict({deny: [...scoped]})
      turns.set(agent, {turn, references, release})
    })
    ctx.on('tools/pre-execute', async (exec, next) => {
      if (scoped.has(exec.name) && !turns.get(exec.agent)?.references.has(exec.arguments?.reference)) {
        return {kind: 'deny', reason: '请使用本轮对话中明确引用的数据。'}
      }
      return next()
    })
  }
  if (!config?.guide?.length) return
  const {createUserMessage} = await import(config.llm)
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
