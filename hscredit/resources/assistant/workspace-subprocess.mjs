// 工作台所有预设、子代理和用户 PTY 共用此执行入口，权限切换不能更换宿主程序。
import {realpathSync} from 'node:fs'
import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import {bindPtyIdentity, releaseConsoleOnExit} from './terminal.mjs'
import {consoleArgv} from './workspace-console.mjs'
import {workspaceSearch} from './workspace-search.mjs'
import {workspaceDirectory} from './workspace-guard.mjs'

const runtime = createRequire(process.argv[1])
const {default: LocalSubprocessRuntime} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-subprocess-local')))
const root = realpathSync.native(process.cwd())

export default class WorkspaceSubprocess extends LocalSubprocessRuntime {
  async resolveExecutable(command, env, signal) {
    signal?.throwIfAborted()
    if (command === 'hscredit-workspace') return command
    return super.resolveExecutable(command, env, signal)
  }

  spawn(spec) {
    const search = workspaceSearch(spec, root)
    if (search) return super.spawn(search)
    const [program, mode, command] = spec.argv
    if (program !== 'hscredit-workspace' || spec.argv.length !== 3 || typeof command !== 'string') {
      throw Error('工作台不允许启动外部程序')
    }
    const cwd = workspaceDirectory(root, spec.cwd)
    return super.spawn({...spec, cwd, argv: consoleArgv(root, cwd, mode === 'write', command), env: {HOME:root, USERPROFILE:root}})
  }

  async spawnTerminal(spec) {
    if (!spec.shellActivity || spec.argv.length !== 1 || spec.argv[0] !== 'hscredit-workspace') {
      throw Error('仅可打开平台工作区终端')
    }
    const cwd = workspaceDirectory(root, spec.cwd)
    const handle = await super.spawnTerminal({
      ...spec, cwd, argv: consoleArgv(root, cwd, true), env: {HOME:root, USERPROFILE:root},
    })
    if (process.platform === 'win32') {
      releaseConsoleOnExit(handle.terminal)
      await bindPtyIdentity(handle)
    }
    return handle
  }
}
