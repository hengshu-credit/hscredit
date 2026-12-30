import assert from 'node:assert/strict'
import {mkdtempSync, rmSync, writeFileSync} from 'node:fs'
import {createRequire} from 'node:module'
import {tmpdir} from 'node:os'
import {dirname, join} from 'node:path'
import test from 'node:test'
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
