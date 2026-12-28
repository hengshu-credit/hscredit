import {createRequire} from 'node:module'
import {session} from './session.js'

const z = createRequire(process.argv[1])('@deepseek-ai/schemastery')
export const inject = ['mcpManager']
export const Config = z.object({enabled: z.boolean().default(true).volatile()})

// 连接器只注册已有 MCP 入口；工具名单和当轮数据引用校验仍由原生预设和上下文插件执行。
export function apply(ctx, {enabled}) {
  if (!session) return
  let unregister
  function sync() {
    if (enabled.get() === Boolean(unregister)) return
    if (enabled.get()) unregister = ctx.mcpManager.register('hscredit', session)
    else {
      unregister()
      unregister = undefined
    }
  }
  ctx.effect(() => () => unregister?.(), 'hscredit: release MCP connector')
  ctx.on('loader/volatile-update', sync)
  sync()
}
