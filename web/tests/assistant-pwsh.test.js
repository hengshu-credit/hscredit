import assert from 'node:assert/strict'
import {spawnSync} from 'node:child_process'
import {mkdirSync, mkdtempSync, rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import test from 'node:test'
import {fileURLToPath} from 'node:url'
import {consoleArgv} from '../../hscredit/resources/assistant/pwsh-console.mjs'
import {terminalEnvironment} from '../../hscredit/resources/assistant/terminal.mjs'

const prefix = '原生编码初始化; '
const flags = ['-NoLogo', '-NoProfile', '-NonInteractive', '-Command']
const script = fileURLToPath(new URL('../../hscredit/resources/assistant/pwsh-console.mjs', import.meta.url))

test('两种 Windows 沙箱只替换执行器的编码前缀，保留原程序、参数边界和命令正文', () => {
  const command = 'Write-Output "中文 & %PATH% | $变量";\n' + prefix
  const argv = Object.freeze(['C:\\Program Files\\PowerShell\\7\\pwsh.exe', ...flags, prefix + command])
  for (const mode of ['read-only', 'workspace-write']) {
    const wrapped = consoleArgv(argv, mode, prefix)
    assert.deepEqual(wrapped.slice(0, 2), [process.execPath, script])
    assert.deepEqual(wrapped.slice(2, -1), argv.slice(0, -1))
    assert.equal(wrapped.at(-1), '$OutputEncoding = [Console]::OutputEncoding; ' + command)
  }
  assert.equal(consoleArgv(argv, 'danger-full-access', prefix), argv)
  assert.equal(consoleArgv(argv, undefined, prefix), argv)
  assert.equal(consoleArgv(argv, 'read-only', '不同的前缀'), argv)
  const file = ['pwsh.exe', '-File', prefix + '文件名']
  assert.equal(consoleArgv(file, 'read-only', prefix), file)
})

test('独立 Windows 控制台保留中文标准输出、错误、参数字面值及退出码', {
  skip: process.platform !== 'win32',
}, t => {
  const home = mkdtempSync(join(tmpdir(), 'hscredit-pwsh-'))
  t.after(() => rmSync(home, {recursive:true, force:true, maxRetries:3}))
  const {SystemRoot, SystemDrive, PATHEXT} = process.env
  const system = join(SystemRoot, 'System32')
  const shell = join(system, 'WindowsPowerShell', 'v1.0')
  const exe = join(shell, 'powershell.exe')
  // 与 DSH 一样隔离用户目录。只需要系统模块，避免首次启动扫描运行器上安装的第三方模块。
  const env = terminalEnvironment('win32', {
    SystemRoot, SystemDrive, WINDIR:SystemRoot, PATHEXT, ComSpec:join(system, 'cmd.exe'),
    PATH:[system, SystemRoot, shell].join(';'), PSModulePath:join(shell, 'Modules'),
    HOME:home, USERPROFILE:home, TEMP:home, TMP:home,
    APPDATA:join(home, 'AppData', 'Roaming'), LOCALAPPDATA:join(home, 'AppData', 'Local'),
  })
  for (const dir of [env.APPDATA, env.LOCALAPPDATA]) mkdirSync(dir, {recursive:true})
  const command = 'if ([Console]::OutputEncoding.CodePage -ne 65001) {exit 18}; ' +
    'Write-Output "中文目录 & %PATH%"; Write-Error "中文错误"; exit 17'
  const [node, ...args] = consoleArgv([exe, ...flags, prefix + command], 'read-only', prefix)
  const result = spawnSync(node, args, {
    windowsHide: true, timeout: 15000, encoding: 'utf8', cwd:home, env, stdio:['ignore', 'pipe', 'pipe'],
  })
  assert.ifError(result.error)
  assert.equal(result.status, 17, result.stderr)
  assert.equal(result.stdout.trim(), '中文目录 & %PATH%')
  assert.match(result.stderr, /中文错误/)
  assert.doesNotMatch(result.stderr, /\uFFFD|CannotCreateType|PropertySetterNotSupported/)
})

test('直接启动脚本时拒绝无效参数，不在交互终端修改代码页', () => {
  const result = spawnSync(process.execPath, [script], {windowsHide: true, encoding: 'utf8', env: {}})
  assert.equal(result.status, 1)
  assert.match(result.stderr, /仅支持助手内部的 PowerShell 命令/)
})
