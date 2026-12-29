// 常驻在工作台进程，衡枢插件关闭后仍可打开旧会话。
export const inject = ['agents', 'agentPresets', 'settings', 'loader']

const retired = new Set(['hs-explain', 'hs-web', 'hs-python', 'hs-analysis', 'hs-flow', 'dsh-standard'])
const native = new Set(['standard', 'chat', 'ptc', 'minimal', 'cordis'])

export async function apply(ctx, config) {
  // DSH 通过同一投影视图恢复冷会话和显示模式标签。只转换读出的旧编号，
  // 不改原始事件、选择记录或投影缓存，也不把旧编号注册成可选预设。
  const {agentPresetProjectionDefinition: {wire}} = await import(config.registry)
  ctx.effect(() => {
    const original = wire.view
    const view = state => {
      const id = original(state)
      return retired.has(id) ? 'standard' : id
    }
    wire.view = view
    return () => { if (wire.view === view) wire.view = original }
  }, 'hscredit: legacy preset view')

  const registry = ctx.agentPresets
  const waiting = new WeakSet()
  let active
  async function refresh(agent) {
    const id = registry.composedPreset(agent.ctx)
    if (agent.session.header.origin === 'subagent' || !native.has(id)) return
    if (agent.status !== 'idle' || ctx.agents.turnBoundaryOf(agent.session).openTurnStartSeq !== null) {
      waiting.add(agent)
      return
    }
    waiting.delete(agent)
    // 沿用原生模式，重新绑定当前插件版本，不向会话追加选择事件。
    await registry.recompose(agent.ctx, id)
  }
  async function syncDefault() {
    const ns = 'agent-preset-registry'
    const settings = ctx.settings.describe().find(row => row.ns === ns)
    if (retired.has(settings?.value.selectedDefault)) {
      await ctx.settings.update(ns, {selectedDefault: 'standard'}, settings.revision)
    }
  }
  // 同一次开关会产生多条插件通知。串行处理，避免上一次的设置写入覆盖下一次。
  let pending = ctx.loader.await()
  function sync() {
    pending = pending.then(async () => {
      const installed = !!ctx.get('hscreditContext')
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
