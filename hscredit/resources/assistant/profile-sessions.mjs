// 会话在 DSH 热更新时默认保留原预设的旧实现。只在相关预设发生更替时衔接空闲会话，
// 保留已有对话和草稿，运行中的回合在结束后再处理。
export const inject = ['agents', 'agentPresets', 'settings', 'loader']

export function apply(ctx, {presets}) {
  const optional = new Set(presets)
  const registry = ctx.agentPresets
  const waiting = new WeakSet()
  const choices = new WeakMap()
  let active, previousDefault
  async function refresh(agent) {
    const id = registry.composedPreset(agent.ctx)
    if (agent.session.header.origin === 'subagent' || (id !== 'standard' && !optional.has(id))) return
    if (agent.status !== 'idle') {
      waiting.add(agent)
      return
    }
    waiting.delete(agent)
    const boundary = ctx.agents.turnBoundaryOf(agent.session)
    if (boundary.openTurnStartSeq !== null) return
    // 已经开始的专用会话保留其历史模式，重新启用后可继续使用。
    if (id === 'standard') {
      if (active && !boundary.lastTurn && choices.has(agent)) await registry.select(agent, choices.get(agent))
      else await registry.recompose(agent.ctx, id)
      choices.delete(agent)
    } else if (!active && !boundary.lastTurn) {
      choices.set(agent, id)
      await registry.select(agent, 'standard')
    }
  }
  async function syncDefault() {
    // 停用的专用模式不能再作为新会话的默认值，保留用户后续作出的原生选择。
    const ns = 'agent-preset-registry'
    const settings = ctx.settings.describe().find(row => row.ns === ns)
    if (!settings) return
    const choice = settings.value.selectedDefault
    if (!active && optional.has(choice)) {
      previousDefault = choice
      await ctx.settings.update(ns, {selectedDefault: 'standard'}, settings.revision)
    } else if (active && previousDefault) {
      if (choice === 'standard') await ctx.settings.update(ns, {selectedDefault: previousDefault}, settings.revision)
      previousDefault = undefined
    }
  }
  // 同一次开关会产生多条插件通知。串行处理，避免上一次的设置写入覆盖下一次。
  let pending = ctx.loader.await()
  function sync() {
    pending = pending.then(async () => {
      const installed = (await registry.list()).some(row => optional.has(row.id))
      if (installed === active) return
      active = installed
      await Promise.all([syncDefault(), ...ctx.agents.list().map(refresh)])
    }).catch(error => ctx.logger.warn('无法同步会话模式：%s', error.message))
  }
  sync()
  ctx.on('plugin-manager/changed', sync)
  ctx.on('agent/status', ({agent, status}) => {
    if (status === 'idle' && waiting.has(agent)) return refresh(agent)
  })
}
