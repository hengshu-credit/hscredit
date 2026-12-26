// 原生会话与备用对话共用。只在本机匹配本轮文字，既不扫描页面也不访问数据快照。
export function guideContext(guide, question) {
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

export async function apply(ctx, config) {
  if (!config?.guide?.length) return
  const {createUserMessage} = await import(config.llm)
  ctx.on('agent/pre-step', async ({signal}, next) => {
    const decision = await next()
    if (decision.kind === 'reject' || signal.aborted) return decision
    const input = decision.messages.findLast(message => message.source.kind === 'user')
    if (!input) return decision
    const question = input.content.filter(block => block.type === 'text').map(block => block.text).join('\n')
    const text = guideContext(config.guide, question)
    if (!text) return decision
    const name = 'hscredit-guide'
    const context = createUserMessage({
      content: [{type: 'text', text}],
      source: {kind: name, form: 'snapshot', sections: [{name, text}]}
    })
    return {...decision, messages: [...decision.messages, context]}
  })
}
