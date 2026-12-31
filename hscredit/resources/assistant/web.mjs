// 原生 Web 和 SDK 共享 MCP 连接器。公共工作台使用固定 DSH_HOME，保留旧版快照目录。
import {spawn} from 'node:child_process'
import {mkdir, writeFile} from 'node:fs/promises'
import {createRequire} from 'node:module'
import {dirname, join} from 'node:path'
import {createInterface} from 'node:readline'
import {pathToFileURL} from 'node:url'
import {enableWebExtensions} from './extensions.mjs'
import {prepareMacPty, terminalEnvironment} from './terminal.mjs'
import {installContext} from './plugin/profile.js'

export async function startWeb({input, bridge, provider, send, lines, pending, runtime, stringify}) {
  const {root, model} = input
  const home = join(root, 'home')
  const userHome = join(root, 'work')
  // 新旧工作台共享平台指定的文件根，配置、凭据和会话仍在独立目录。
  const workspace = input.workspaceDirectory
  if (!workspace) throw Error('未配置平台 AI 工作区')
  const patch = join(home, 'hscredit.patch.yml')
  await mkdir(userHome, {recursive: true})
  const extensions = await enableWebExtensions(home, runtime, input.workspace)
  const {managedSkills, configureMarket} = extensions
  const plugin = await installContext(home, input, runtime, stringify, extensions)

  // 启动层仅提供两种模式共用的本机隔离、文件边界和模型连接。
  const hide = ['workspace', 'fs-sandbox', 'directory-picker', 'working-directory',
    'subprocess', 'pwsh-sandbox', 'bash-sandbox']
  const rows = [
    // 旧版 profile 已登记随包的技能管理器，只由上下文插件挂载一次。用户自行安装的版本不受影响。
    ...(managedSkills ? [{id: 'skills-manager', disabled: true}] : []),
    // 公共工作台由平台管理进程和 MCP 会话，重启走左下角菜单。
    ...(configureMarket ? [{id: 'dsh-market', config: {allowRestart: false}}] : []),
    {insert: [
      {id: 'profile-sessions', name: new URL('./profile-sessions.mjs', import.meta.url).href,
        config: {registry: pathToFileURL(runtime.resolve('@deepseek-ai/dsh-agent-preset-registry')).href}},
      {id: 'hscredit-model-context', name: new URL('./model-context.mjs', import.meta.url).href},
    ]},
    ...[...hide, 'session-log-deepseek', 'session-title-llm', 'open-in-app', 'ui-open-in-app',
      'cua-runtime', 'ui-cua'].map(id => ({id, disabled: true})),
    {id: 'sandbox-policy', config: {mode: 'read-only', workspaceRoot: workspace}},
  ]
  rows.push(
    {id: 'workspace-files', config: {nativeOpen: false}},
    // xterm 按终端字体测量字符宽度，保持与 Jupyter 一致，不覆盖正文和代码设置。
    {id: 'ui-theme', config: {terminalFontFamily: 'Maple Mono, Consolas, Liberation Mono, AlimamaFangYuanTiVF, monospace'}},
    {id: 'terminal-controller', config: {shell: {name: '工作区终端', path: 'hscredit-workspace', args: []}, shellCandidates: []}},
    {insert: [
      {id: 'hscredit-subprocess', name: new URL('./workspace-subprocess.mjs', import.meta.url).href},
      {id: 'hscredit-shell', name: new URL('./workspace-shell.mjs', import.meta.url).href},
      {id: 'hscredit-workspace', name: new URL('./workspace.mjs', import.meta.url).href},
      {id: 'hscredit-fs', name: new URL('./workspace-fs.mjs', import.meta.url).href},
      {id: 'hscredit-directory', name: new URL('./workspace-directory.mjs', import.meta.url).href},
      {id: 'hscredit-directory-picker', name: new URL('./workspace-picker.mjs', import.meta.url).href},
      {id: 'hscredit-workspace-guard', name: new URL('./workspace-guard.mjs', import.meta.url).href},
    ]},
  )
  if (process.platform === 'darwin') {
    const subprocess = createRequire(runtime.resolve('@deepseek-ai/dsh-subprocess-local'))
    prepareMacPty(dirname(subprocess.resolve('node-pty/package.json')), process.arch)
  }
  if (process.env.HSCREDIT_AI_API_KEY) rows.push(
    {id: 'llm-pi-ai', config: provider},
    {id: 'agent-default-model', config: {provider: 'hscredit', model}}
  )
  await writeFile(patch, stringify(rows), {mode: 0o600})
  const cli = join(dirname(runtime.resolve('@deepseek-ai/dsh/package.json')), 'lib/bin.js')
  const env = {...terminalEnvironment(process.platform, process.env), DSH_HOME: home, HOME: userHome, USERPROFILE: userHome, DSH_PERMISSION_MODE: 'read-only'}
  if (process.platform === 'win32') {
    // 缺少 APPDATA 时 PSReadLine 会把命令历史写在工作区，文件浏览器和模型都可能读到。
    env.APPDATA = join(userHome, 'AppData', 'Roaming')
    env.LOCALAPPDATA = join(userHome, 'AppData', 'Local')
    await Promise.all([env.APPDATA, env.LOCALAPPDATA].map(dir => mkdir(dir, {recursive: true})))
  }
  // 外部策略优先于工作台策略时，也不要后台请求赞助名单。
  if (input.workspace) env.DSH_MARKET_SPONSORS = '0'
  // 临时凭据仅通过本进程的预载模块传入，不写入可查看的插件配置。
  const {transport, url, headers, toolCallTimeoutMs, startupTimeoutMs, reconnect} = bridge.config
  env.HSCREDIT_MCP_SESSION = JSON.stringify({transport, url, headers, toolCallTimeoutMs, startupTimeoutMs, reconnect})
  const preload = ['--import', new URL('./workspace-mcp.mjs', import.meta.url).href, '--import', pathToFileURL(join(plugin, 'session.js')).href]
  const child = spawn(process.execPath, [...preload, cli, '--profile', 'web', '--patch', patch, '--no-open', '--host', '127.0.0.1', '--port', '0'], {
    cwd: workspace, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    env
  })
  for (const output of [child.stdout, child.stderr]) {
    createInterface({input: output}).on('line', line => {
      const match = line.match(/\bdsh web:\s+(http:\/\/127\.0\.0\.1:\d+\/\S*)/)
      if (match) send({type: 'ready', url: match[1]})
    })
  }
  const exited = new Promise((resolve, reject) => {
    child.once('error', reject)
    child.once('exit', resolve)
  })
  async function receive() {
    for await (const line of lines) {
      const message = JSON.parse(line)
      pending.get(message.id)?.(message)
      pending.delete(message.id)
    }
  }
  try {
    await Promise.race([exited, receive()])
  } finally {
    child.kill()
    await exited
  }
}
