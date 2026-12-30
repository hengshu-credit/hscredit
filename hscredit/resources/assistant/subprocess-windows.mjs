import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import {bindPtyIdentity, releaseConsoleOnExit, windowsShellArgv} from './terminal.mjs'

const runtime = createRequire(process.argv[1])
const {default: LocalSubprocessRuntime} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-subprocess-local')))

// 保留原生子进程的工作目录、输出流、审批与进程回收，只覆盖交互式终端的启动。
export default class WindowsSubprocess extends LocalSubprocessRuntime {
  async spawnTerminal(spec) {
    const argv = spec.shellActivity ? windowsShellArgv(spec.argv) : spec.argv
    const handle = await super.spawnTerminal({...spec, argv})
    releaseConsoleOnExit(handle.terminal)
    await bindPtyIdentity(handle)
    return handle
  }
}
