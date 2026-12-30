import assert from 'node:assert/strict'
import {spawnSync} from 'node:child_process'
import {mkdirSync, mkdtempSync, rmSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {createRequire} from 'node:module'
import {homedir, tmpdir} from 'node:os'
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
    const binding = join(tmpdir(), 'node_modules', 'koffi', 'index.js')
    const wrapped = consoleArgv(argv, mode, prefix, binding)
    assert.deepEqual(wrapped.slice(0, 2), [process.execPath, script])
    assert.equal(wrapped[2], binding)
    assert.deepEqual(wrapped.slice(3, -1), argv.slice(0, -1))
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
  // 与 DSH 一样隔离用户目录。
  const env = terminalEnvironment('win32', {
    SystemRoot, SystemDrive, WINDIR:SystemRoot, PATHEXT, ComSpec:join(system, 'cmd.exe'),
    PATH:[system, SystemRoot, shell].join(';'), PSModulePath:join(shell, 'Modules'),
    NODE_DEBUG:'hscredit-pwsh', HOME:home, USERPROFILE:home, TEMP:home, TMP:home,
    APPDATA:join(home, 'AppData', 'Roaming'), LOCALAPPDATA:join(home, 'AppData', 'Local'),
  })
  for (const dir of [env.APPDATA, env.LOCALAPPDATA]) mkdirSync(dir, {recursive:true})
  // Windows PowerShell 5.1 启动时会把 Program Files 下的模块目录重新加到搜索路径前面。
  // 在子进程内按绝对路径加载原生 cmdlet，避免 Write-Output 首次执行时遍历运行器上的第三方模块。
  const command = 'if ([Console]::OutputEncoding.CodePage -ne 65001) {exit 18}; ' +
    '$env:PSModulePath = "$PSHOME\\Modules"; ' +
    'Import-Module -Name "$PSHOME\\Modules\\Microsoft.PowerShell.Utility\\Microsoft.PowerShell.Utility.psd1" -ErrorAction Stop; ' +
    'Write-Output "中文目录 & %PATH%"; Write-Error "中文错误"; exit 17'
  const manifest = new URL('../../hscredit/resources/assistant/package.json', import.meta.url)
  const lock = readFileSync(new URL('./package-lock.json', manifest), 'utf8').replaceAll('\r\n','\n')
  const version = createHash('sha256').update(lock).digest('hex').slice(0,16)
  const runtime = createRequire(manifest)
  const packaged = join(homedir(),'.hscredit','harness',version)
  const acl = runtime.resolve('@deepseek-ai/dsh-sandbox-windows-acl', {paths:[fileURLToPath(new URL('.',manifest)),packaged]})
  const binding = createRequire(acl).resolve('koffi')
  const [node, ...args] = consoleArgv([exe, ...flags, prefix + command], 'read-only', prefix, binding)
  const result = spawnSync(node, args, {
    windowsHide: true, timeout: 15000, encoding: 'utf8', cwd:home, env, stdio:['ignore', 'pipe', 'pipe'],
  })
  if (result.error) console.error('控制台启动记录',result.stderr)
  assert.ifError(result.error)
  assert.equal(result.status, 17, result.stderr)
  assert.equal(result.stdout.trim(), '中文目录 & %PATH%')
  assert.match(result.stderr, /中文错误/)
  assert.match(result.stderr, /Microsoft\.PowerShell\.Commands\.WriteErrorException/)
  assert.doesNotMatch(result.stderr, /\uFFFD|CannotCreateType|PropertySetterNotSupported/)
})

test('直接启动脚本时拒绝无效参数，不在交互终端修改代码页', () => {
  const result = spawnSync(process.execPath, [script], {windowsHide: true, encoding: 'utf8', env: {}})
  assert.equal(result.status, 1)
  assert.match(result.stderr, /仅支持助手内部的 PowerShell 命令/)
})
