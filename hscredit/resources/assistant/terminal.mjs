// 在运行助手的主机上选择本地终端。只探测可执行文件，不启动候选 shell、不读取工作区配置。
import {accessSync, chmodSync, constants, lstatSync, statSync} from 'node:fs'
import {join, posix, win32} from 'node:path'
import {setTimeout as sleep} from 'node:timers/promises'

function executable(file) {
  try {
    if (!statSync(file).isFile()) return false
    accessSync(file, constants.X_OK)
    return true
  } catch { return false }
}

export function terminalConfig(platform, env, installed = executable) {
  const windows = platform === 'win32'
  const path = windows ? win32 : posix
  const paths = (env.PATH || env.Path || '').split(path.delimiter).filter(dir => path.isAbsolute(dir))
  const shells = new Map()
  function add(file) {
    if (!file || !path.isAbsolute(file)) return
    const name = path.basename(file).toLowerCase()
    if (!shells.has(name) && installed(file)) shells.set(name, file)
  }
  if (windows) {
    const root = env.SystemRoot || env.WINDIR || 'C:\\Windows'
    const system = path.join(root, 'System32')
    // System32 下的 bash.exe 是 WSL 启动器，不是 Windows 本机 shell。
    add(path.join(env.ProgramFiles || path.join(path.parse(root).root,'Program Files'), 'PowerShell', '7', 'pwsh.exe'))
    for (const dir of paths) add(path.join(dir, 'pwsh.exe'))
    add(path.join(system, 'WindowsPowerShell', 'v1.0', 'powershell.exe'))
    add(path.join(system, 'cmd.exe'))
    for (const name of ['powershell.exe', 'cmd.exe']) {
      for (const dir of paths) add(path.join(dir, name))
    }
  } else {
    const names = platform === 'darwin' ? ['zsh','bash','fish','sh'] : ['bash','zsh','fish','sh']
    if (names.includes(path.basename(env.SHELL || ''))) add(env.SHELL)
    for (const name of names) {
      for (const dir of ['/bin', ...paths, '/usr/bin']) add(path.join(dir, name))
    }
  }
  const [file, ...shellCandidates] = shells.values()
  if (!file) return undefined
  const name = path.basename(file)
  const args = !windows ? ['-i'] : name.toLowerCase() === 'cmd.exe' ? [] : ['-NoLogo']
  return {shell: {path: file, name, args}, shellCandidates}
}

export function terminalEnvironment(platform, env) {
  const result = {...env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8'}
  if (platform !== 'win32') {
    const fallback = platform === 'darwin' ? 'en_US.UTF-8' : 'C.UTF-8'
    for (const key of ['LANG','LC_CTYPE','LC_ALL']) {
      if ((key === 'LANG' || env[key]) && !/utf-?8(?:$|@)/i.test(env[key] || '')) result[key] = fallback
    }
  }
  return result
}

// npm ci --ignore-scripts 跳过了 DSH 的 ensure-spawn-helper。只修复锁定包内的普通文件。
export function prepareMacPty(root, arch) {
  for (const dir of ['build/Release', 'build/Debug', 'prebuilds/darwin-' + arch]) {
    const helper = join(root, dir, 'spawn-helper')
    const info = lstatSync(helper, {throwIfNoEntry: false})
    if (info?.isFile() && !(info.mode & 0o100)) chmodSync(helper, info.mode & 0o777 | 0o111)
  }
}

export function windowsShellArgv(argv) {
  const name = win32.basename(argv[0]).toLowerCase()
  if (name === 'cmd.exe' && argv.length === 1) return [...argv, '/d', '/k', 'chcp 65001>nul']
  if (['pwsh.exe', 'powershell.exe'].includes(name) && argv.length === 2 && argv[1] === '-NoLogo') {
    return [...argv, '-NoProfile', '-NoExit', '-Command',
      "if ($ExecutionContext.SessionState.LanguageMode -eq 'FullLanguage') { " +
      '[Console]::InputEncoding = [Console]::OutputEncoding = $OutputEncoding = [Text.UTF8Encoding]::new($false) }']
  }
  return argv
}

// 锁定的 node-pty 在 ConPTY 自然退出时不会回收读管道的 Worker。
// 等最后一个输出事件送达后再按其原生延时关闭，避免每关一个终端都留下后台线程。
export function releaseConsoleOnExit(terminal) {
  const agent = terminal?._agent
  const reader = agent?._conoutSocketWorker
  if (agent?._useConptyDll && reader?.dispose) terminal.onExit(() => reader.dispose())
}

// node-pty 在 Windows 管道就绪后才有 PID。DSH 0.3.0-rc.3 过早记录了 0，关闭时无法确认进程身份。
export async function bindPtyIdentity(handle) {
  if (handle.pid !== 0 || !handle.terminal) return
  const deadline = Date.now() + 5000
  while (handle.running && !handle.terminal.pid && Date.now() < deadline) await sleep(10)
  const pid = handle.terminal.pid
  if (!handle.running || !(pid > 0)) return
  handle.pid = pid
  // 与原生 LocalTerminalHandle 保持一致。没有启动时间时由 PTY 句柄关闭，不按裸 PID 发信号。
  try { handle.rootIdentity = handle.inspector.snapshot().tree(pid).find(row => row.pid === pid) }
  catch { handle.rootIdentity = undefined }
}
