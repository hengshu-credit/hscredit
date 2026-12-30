import assert from 'node:assert/strict'
import {mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync} from 'node:fs'
import {createRequire} from 'node:module'
import {tmpdir} from 'node:os'
import {dirname, join} from 'node:path'
import test from 'node:test'
import {consoleArgv} from '../../hscredit/resources/assistant/workspace-console.mjs'
import {prepareMacPty, releaseConsoleOnExit, terminalConfig, terminalEnvironment, windowsShellArgv} from '../../hscredit/resources/assistant/terminal.mjs'

// 从安装了助手锁定依赖的目录运行。直接使用 DSH 的 PTY 依赖，不需要模型或平台数据。
const runtime = createRequire(join(process.cwd(), 'package.json'))
const local = createRequire(runtime.resolve('@deepseek-ai/dsh-subprocess-local'))
if (process.platform === 'darwin') prepareMacPty(dirname(local.resolve('node-pty/package.json')), process.arch)
const pty = local('node-pty')

test('本机终端在中文目录执行命令、返回 UTF-8 并正常退出', {timeout: 45000}, async t => {
  const cwd = mkdtempSync(join(tmpdir(), 'hscredit-终端 验收-'))
  t.after(() => rmSync(cwd, {recursive:true, force:true, maxRetries:3}))
  const text = '衡枢终端中文输出正常'
  writeFileSync(join(cwd, '中文文件.txt'), text + '\n')
  const env = terminalEnvironment(process.platform, {
    PATH: process.env.PATH, HOME:cwd, USERPROFILE:cwd, APPDATA:cwd, LOCALAPPDATA:cwd, LANG:'C',
    ...(process.platform === 'win32' ? {SystemRoot:process.env.SystemRoot, ComSpec:process.env.ComSpec} : {}),
  })
  const {shell} = terminalConfig(process.platform, env)
  const windows = process.platform === 'win32'
  if (windows) assert.match(shell.name, /^(pwsh|powershell|cmd)\.exe$/i)
  else assert.equal(shell.name, process.platform === 'darwin' ? 'zsh' : 'bash')
  const argv = [shell.path, ...shell.args]
  const [file,...args] = windows ? windowsShellArgv(argv) : argv
  const terminal = pty.spawn(file, args, {
    name:'xterm-256color', cwd, env, cols:130, rows:30, ...(windows ? {useConptyDll:true} : {}),
  })
  if (windows) releaseConsoleOnExit(terminal)
  let output = ''
  const command = !windows ? "cat '中文文件.txt'" : shell.name === 'cmd.exe'
    ? 'type 中文文件.txt' : "Get-Content -LiteralPath '中文文件.txt' -Encoding UTF8"
  let closing = false
  const done = new Promise((resolve, reject) => {
    terminal.onExit(({exitCode}) => resolve(exitCode))
    terminal.onData(data => {
      output += data
      if (output.includes(text) && !closing) {
        closing = true
        terminal.write('exit\r')
      }
    })
    const timer = setTimeout(() => {
      terminal.kill()
      reject(new Error('终端超时：' + output.slice(-400)))
    }, 30000)
    t.after(() => clearTimeout(timer))
  })
  terminal.write(command + '\r')
  const exitCode = await done
  assert.equal(exitCode, 0, output)
  assert.ok(output.includes(text), output)
  assert.doesNotMatch(output, /\uFFFD/)
})

test('工作台受限终端拒绝区外读取，继续执行工作区内命令并退出', {timeout: 45000}, async t => {
  const parent = realpathSync.native(mkdtempSync(join(tmpdir(), 'hscredit-console-')))
  t.after(() => rmSync(parent, {recursive:true, force:true, maxRetries:3}))
  const cwd = join(parent,'hscredit-ai-workspace')
  mkdirSync(cwd)
  writeFileSync(join(parent,'外部.txt'), '区外不可见')
  writeFileSync(join(cwd,'工作区.txt'), '中文内容可读')
  const [file,...args] = consoleArgv(cwd, cwd, true)
  const windows = process.platform === 'win32'
  const terminal = pty.spawn(file, args, {
    name:'xterm-256color', cwd, cols:130, rows:30, ...(windows ? {useConptyDll:true} : {}),
    env:terminalEnvironment(process.platform,{HOME:cwd, USERPROFILE:cwd, ...(windows ? {SystemRoot:process.env.SystemRoot} : {})}),
  })
  if (windows) releaseConsoleOnExit(terminal)
  const lines = ['pwd', 'cd ..', 'cat ../外部.txt', 'cat 工作区.txt', 'exit']
  let output = '', prompts = 0
  const exit = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      terminal.kill()
      reject(new Error('受限终端未完成读取：' + output.slice(-320)))
    }, 30000)
    terminal.onExit(({exitCode}) => { clearTimeout(timer); resolve(exitCode) })
    terminal.onData(data => {
      output += data
      if (lines.length && output.split('hscredit-ai-workspace>').length - 1 > prompts) {
        prompts++
        terminal.write(lines.shift() + '\r')
      }
    })
  })
  assert.equal(exit,0)
  assert.equal(lines.length,0)
  assert.equal(output.split('仅可访问工作区内的普通文件和目录').length-1,2)
  assert.match(output,/中文内容可读/)
  assert.doesNotMatch(output,/区外不可见|\uFFFD/)
  assert.ok(!output.includes(parent))
})
