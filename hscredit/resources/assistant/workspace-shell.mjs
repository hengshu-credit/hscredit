// 继续使用 DSH 的命令审批、输出额度、超时与取消机制。只允许受限解释器处理输入。
import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import {workspaceDirectory} from './workspace-guard.mjs'
import {realpathSync} from 'node:fs'

const runtime = createRequire(process.argv[1])
const dialect = process.platform === 'win32' ? 'pwsh' : 'bash'
const {default: Executor} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-' + dialect + '-sandbox')))
const root = realpathSync.native(process.cwd())

export default class WorkspaceShell extends Executor {
  get program() { return {dialect, executable:'hscredit-workspace'} }

  execute(spec) {
    const workdir = workspaceDirectory(root, spec.workdir)
    const writable = ['workspace-write', 'danger-full-access'].includes(spec.sandboxPolicy?.mode)
    return this.executeArgv({...spec, workdir}, ['hscredit-workspace', writable ? 'write' : 'read', spec.command])
  }
}
