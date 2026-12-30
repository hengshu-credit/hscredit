// 由 Web 部署直接挂载。即使停用上下文插件，审批完成后仍要检查实际执行的工具。
import {lstatSync, realpathSync} from 'node:fs'
import {isAbsolute} from 'node:path'
import {resolveWorkspacePath} from './workspace-path.mjs'

export const inject = ['tools', 'workingDirectory']

// bash/pwsh 和 grep/glob 由工作区专用实现接管。动态脚本、宿主检查、插件管理、
// 远程主机和原始 PTY 不开放给模型。这里不会向任何预设添加原来没有的工具。
const allowed = new Set([
  'read', 'read_image', 'write', 'edit', 'apply_patch', 'str_replace_editor', 'present', 'grep', 'glob',
  'bash', 'pwsh', 'skill', 'web_search', 'web_fetch', 'ask_user_question', 'todo_write',
  'get_goal', 'create_goal', 'update_goal', 'schedule_create', 'schedule_edit', 'schedule_list', 'schedule_view',
  'job_list', 'job_output', 'job_kill', 'list_subagent_models', 'subagent', 'subagent_fork',
  'list_agents', 'send_message', 'wait_agent', 'interrupt_agent',
])
const shellEntries = new Set(['bash-sandbox', 'pwsh-sandbox', 'hscredit-shell', 'hscredit-pwsh'])
const mcpEntries = new Set(['@deepseek-ai/dsh-mcp-manager/server', '@deepseek-ai/dsh-mcp-client'])
const denied = '此操作超出助手工作区的允许范围。'
const stdioDenied = '工作区不允许通过 stdio 启动本机程序，请使用 HTTP 连接器。'

export function workspaceDirectory(root, path, cwd = root) {
  const target = resolveWorkspacePath(root, path, cwd)
  if (!lstatSync(target, {throwIfNoEntry: false})?.isDirectory()) throw Error(denied)
  return target
}

export function savedDirectory(root, path) {
  try {
    if (typeof path === 'string' && isAbsolute(path)) return workspaceDirectory(root, path)
  } catch { /* 已删除、越界或变成链接的历史目录不再作为会话根。 */ }
  return root
}

export function apply(ctx) {
  const root = realpathSync.native(process.cwd())
  // DSH 0.3.0-rc.3 的 MCP 管理器按实例保存已就绪的注册表。不能仅凭 mcp__ 前缀放行。
  // 在异步审批阶段取得句柄，再在同步 guard 里核对定义身份，重连后旧定义立即失效。
  const connections = new WeakMap()
  ctx.on('tools/pre-execute', async (exec, next) => {
    if (exec.name.startsWith('mcp__')) {
      const records = ctx.get('mcpManager')?.instances
      for (const [server, record] of records ?? []) {
        if (record.retired || record.entrySnapshot?.transport !== 'streamable-http' ||
            !exec.name.startsWith('mcp__' + server + '__')) continue
        const cell = await record.instance?.ready
        if (cell?.registers(exec.definition)) {
          connections.set(exec.token, {cell, record})
          break
        }
      }
    }
    return next()
  })
  ctx.tools.guard(exec => {
    if (exec.host || exec.parent?.host || exec.definition?.host === 'explicit') return denied
    if (exec.name.startsWith('mcp__')) {
      const connection = connections.get(exec.token)
      if (!connection || connection.record.retired || connection.cell.current().state !== 'connected' ||
          !connection.cell.registers(exec.definition)) return denied
      return
    }
    if (!allowed.has(exec.name)) return denied
    if (exec.name === 'bash' || exec.name === 'pwsh') {
      try {
        const cwd = exec.agent ? ctx.workingDirectory.get(exec.agent.session) : root
        workspaceDirectory(root, exec.arguments?.workdir ?? '.', cwd)
      } catch { return denied }
    }
  })
  // 原生配置仍负责超时与输出上限。工作区另外限制本机进程和默认目录。
  ctx.on('internal/config', (fiber, next) => {
    const config = next()
    const entry = fiber.entry?.options
    if (mcpEntries.has(entry?.name) && config?.transport === 'stdio') throw Error(stdioDenied)
    if (entry?.id === 'mcp-manager' && config?.servers) {
      // 拒绝新增的本机命令。旧配置中仅隔离这些条目，保留同一份配置里的 HTTP 服务和磁盘原文。
      const servers = Object.entries(config.servers)
      const retained = servers.filter(([key, item]) => {
        if (item?.transport !== 'stdio') return true
        if (fiber.rawConfig?.servers?.[key]?.transport !== 'stdio') throw Error(stdioDenied)
        return false
      })
      if (retained.length !== servers.length) return {...config, servers: Object.fromEntries(retained)}
    }
    if (shellEntries.has(entry?.id) && config) {
      if (config.pwshPath || config.bashPath || config.shellPath) throw Error(denied)
      if (config.cwd) workspaceDirectory(root, config.cwd)
    }
    return config
  }, {global: true})
}
