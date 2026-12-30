import {spawnSync} from 'node:child_process'
import {createRequire} from 'node:module'
import {isAbsolute} from 'node:path'
import {isatty} from 'node:tty'
import {debuglog} from 'node:util'
import {fileURLToPath} from 'node:url'

// 受限语言不允许构造 UTF8Encoding 或修改 Console 静态属性。只移除 DSH 自带的完整前缀。
export function consoleArgv(argv, mode, prefix, binding) {
  if (!['read-only', 'workspace-write'].includes(mode) || argv.at(-2) !== '-Command' ||
      !prefix || !argv.at(-1).startsWith(prefix)) return argv
  const command = '$OutputEncoding = [Console]::OutputEncoding; ' + argv.at(-1).slice(prefix.length)
  return [process.execPath, fileURLToPath(import.meta.url), binding, ...argv.slice(0, -1), command]
}

function run(binding, executable, args) {
  if (process.platform !== 'win32' || isatty(1) || !binding || !isAbsolute(binding) ||
      !executable || args.at(-2) !== '-Command') {
    console.error('仅支持助手内部的 PowerShell 命令。')
    return 1
  }
  // 在 DSH 的隐藏控制台内设置输出代码页。只加载由执行器从锁定的 ACL 运行时解析的模块。
  // 不启动额外的 chcp.com，不拼接命令，也不改变受限进程的权限。
  const trace = debuglog('hscredit-pwsh')
  trace('初始化控制台')
  try {
    const kernel = createRequire(import.meta.url)(binding).load('kernel32.dll')
    const setOutput = kernel.func('bool SetConsoleOutputCP(uint32)')
    if (!setOutput(65001)) throw Error()
  } catch {
    console.error('无法为助手 PowerShell 命令设置 UTF-8 编码。')
    return 1
  }
  trace('启动 PowerShell')
  const child = spawnSync(executable, args, {stdio: 'inherit'})
  trace('PowerShell 已退出，状态 %s', child.status)
  if (child.error) console.error('无法启动助手 PowerShell，请检查可执行文件。')
  return child.status ?? 1
}

if (import.meta.main) process.exitCode = run(process.argv[2], process.argv[3], process.argv.slice(4))
