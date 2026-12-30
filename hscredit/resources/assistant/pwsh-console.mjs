import {spawnSync} from 'node:child_process'
import {join} from 'node:path'
import {fileURLToPath} from 'node:url'

// 受限语言不允许构造 UTF8Encoding 或修改 Console 静态属性。只移除 DSH 自带的完整前缀。
export function consoleArgv(argv, mode, prefix) {
  if (!['read-only', 'workspace-write'].includes(mode) || argv.at(-2) !== '-Command' ||
      !prefix || !argv.at(-1).startsWith(prefix)) return argv
  const command = '$OutputEncoding = [Console]::OutputEncoding; ' + argv.at(-1).slice(prefix.length)
  return [process.execPath, fileURLToPath(import.meta.url), ...argv.slice(0, -1), command]
}

function run(executable, args) {
  if (process.platform !== 'win32' || process.stdout.isTTY || !process.env.SystemRoot ||
      !executable || args.at(-2) !== '-Command') {
    console.error('仅支持助手内部的 PowerShell 命令。')
    return 1
  }
  // DSH 为每条命令创建独立隐藏控制台。两个子进程都继承这一控制台和 ACL 令牌，
  // 在 PowerShell 首次读取代码页之前设置 UTF-8。受限进程不能用额外的命名管道。
  const page = spawnSync(join(process.env.SystemRoot, 'System32', 'chcp.com'), ['65001'], {stdio: 'ignore'})
  if (page.status !== 0) {
    console.error('无法为助手 PowerShell 命令设置 UTF-8 编码。')
    return 1
  }
  const child = spawnSync(executable, args, {stdio: 'inherit'})
  if (child.error) console.error('无法启动助手 PowerShell，请检查可执行文件。')
  return child.status ?? 1
}

if (import.meta.main) process.exitCode = run(process.argv[2], process.argv.slice(3))
