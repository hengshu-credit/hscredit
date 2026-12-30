// 沿用 DSH 沙箱执行器的会话权限、审批、超时和进程树管理，只调整受限命令的启动参数。
import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import {consoleArgv} from './pwsh-console.mjs'

const runtime = createRequire(process.argv[1])
const binding = createRequire(runtime.resolve('@deepseek-ai/dsh-sandbox-windows-acl')).resolve('koffi')
const {SandboxPwshExecutor} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-pwsh-sandbox')))
const {ENCODING_PREAMBLE} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-pwsh-local')))

export default class CreditPowerShell extends SandboxPwshExecutor {
  argv(spec) {
    const argv = super.argv(spec)
    return process.platform === 'win32' ? consoleArgv(argv, spec.sandboxPolicy?.mode, ENCODING_PREAMBLE, binding) : argv
  }
}
