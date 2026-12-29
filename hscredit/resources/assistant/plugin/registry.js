// 仅公共工作台的综合模式使用此 Cordis 注册器。DSH 内置 allow 是静态精确名单，
// 新增或停用连接器时必须同时更新模型发现和执行范围，且不能顺带开放终端等工具。
export const inject = ['tools']
export async function apply(ctx, {allow, registry}) {
  const {NativeToolRegistry} = await import(registry)
  const root = new NativeToolRegistry()
  const builtin = new Set(allow)
  function connectedServers() {
    return (ctx.get('mcpManager')?.list() || [])
      .filter(server => server.configured && server.status.state === 'connected')
      .map(server => 'mcp__' + server.name + '__')
  }
  function allowed(name, servers) {
    if (builtin.has(name)) return true
    if (!name.startsWith('mcp__') || name.startsWith('mcp__hscredit__')) return false
    return (servers || connectedServers()).some(prefix => name.startsWith(prefix))
  }
  ctx.tools.setRoot({
    register: root.register.bind(root),
    include: root.include.bind(root),
    get: (name, scope) => allowed(name) ? root.get(name, scope) : undefined,
    getAll(scope) {
      const servers = connectedServers()
      return root.getAll(scope).filter(tool => allowed(tool.name, servers))
    },
  })
}
