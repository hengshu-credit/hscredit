// 原生 Web 和 SDK 共享 MCP 连接器。公共工作台使用固定 DSH_HOME，保留旧版快照目录。
import {spawn} from 'node:child_process'
import {cp, mkdir, readFile, writeFile} from 'node:fs/promises'
import {dirname, join} from 'node:path'
import {createInterface} from 'node:readline'
import {pathToFileURL} from 'node:url'
import {enableWebExtensions} from './extensions.mjs'

// 仅公共工作台的综合模式使用此 Cordis 注册器。DSH 内置 allow 是静态精确名单，
// 新增或停用连接器时必须同时更新模型发现和执行范围，且不能顺带开放终端等工具。
export const inject = ['tools']
export async function apply(ctx, {allow, registry}) {
  const {NativeToolRegistry} = await import(registry)
  const root = new NativeToolRegistry()
  const builtin = new Set(allow)
  function connectedServers() {
    return (ctx.get('mcpManager')?.list() || [])
      .filter(server => server.configured && server.status.state === 'connected')
      .map(server => 'mcp__' + server.name + '__')
  }
  function allowed(name, servers) {
    if (builtin.has(name)) return true
    if (!name.startsWith('mcp__') || name.startsWith('mcp__hscredit__')) return false
    return (servers || connectedServers()).some(prefix => name.startsWith(prefix))
  }
  ctx.tools.setRoot({
    register: root.register.bind(root),
    include: root.include.bind(root),
    get: (name, scope) => allowed(name) ? root.get(name, scope) : undefined,
    getAll(scope) {
      const servers = connectedServers()
      return root.getAll(scope).filter(tool => allowed(tool.name, servers))
    },
  })
}

// 综合助手沿用历史会话的 standard 标识。显式发布中文名称，PTC 和极简模式
// 在未打开“显示代码工作视图”时也可选。实际插件树和条件表达式取自锁定版本。
const nativeModes = [
  ['standard', '标准模式', '使用 DSH 原生工具处理代码、文件和资料。'],
  ['chat', '聊天模式', '对话、检索网页和阅读链接，不读写文件或运行命令。'],
  ['ptc', 'PTC 模式', '编排多次工具调用，筛选、整理和汇总结果。'],
  ['minimal', '极简模式', '使用终端、图片读取与上下文压缩。'],
  ['cordis', '创造模式', '定制 DSH 插件、界面和工作模式。'],
]

async function nativePresets(runtime, offset) {
  const {parseDocument} = await import(pathToFileURL(runtime.resolve('yaml')))
  const modes = await Promise.all(nativeModes.map(async ([key, name, description], i) => {
    const source = runtime.resolve('@deepseek-ai/dsh-web-app/presets/' + key + '.patch.yml')
    const doc = parseDocument(await readFile(source, 'utf8'))
    const row = doc.getIn([0, 'insert', 0])
    if (doc.errors.length || row?.getIn(['config', 'id']) !== key) throw Error('无法读取 DSH 预设：' + key)
    row.set('id', 'preset-dsh-' + key)
    if (key === 'standard') row.setIn(['config', 'id'], 'dsh-standard')
    row.setIn(['config', 'order'], offset + i + 1)
    row.setIn(['config', 'name'], name)
    row.setIn(['config', 'description'], description)
    return doc.toString()
  }))
  return modes.join('\n')
}

export async function startWeb({input, bridge, provider, send, lines, pending, runtime, stringify}) {
  const {root, model, tools, presets, skills} = input
  const home = join(root, 'home')
  const userHome = join(root, 'work')
  const workspace = input.workspace ? input.workspaceDirectory : userHome
  const patch = join(home, 'hscredit.patch.yml')
  await mkdir(userHome, {recursive: true})
  const plugin = join(home, 'node_modules/dsh-hscredit-context')
  await cp(new URL('./plugin/', import.meta.url), plugin, {recursive: true})
  if (input.workspace) await enableWebExtensions(home, runtime)
  // 升级前未绑定数据的通用会话中也写入过 hsflow。改用独立目录，不扫描旧的执行指引。
  const bound = tools.some(tool => tool.name === 'hscredit_flow_run')
  const skillRoot = join(home, bound ? 'hscredit-skills' : 'hscredit-guide-skills')
  await mkdir(skillRoot, {recursive: true})
  for (const {name, description, operation, guide: workflow} of skills) {
    const folder = join(skillRoot, name)
    await mkdir(folder, {recursive: true})
    const body = workflow || ('调用 mcp__hscredit__hscredit_run_skill。参数 skill 为 ' + name + '，operation 为 ' + operation +
      '，同时传入特征数组 features 和目标列 target。先查询 mcp__hscredit__hscredit_skills 核对参数。只操作当前表格版本。')
    const guide = '---\n' + stringify({name, description}) + '---\n' + description + '\n' + body + '\n'
    await writeFile(join(folder, 'SKILL.md'), guide)
  }
  // 每个原生模式独立挂载指引和工具白名单。综合模式保留全部内嵌技能与旧会话。
  const [standard, ...specialists] = presets.map(({id, name, description, instruction, tools: allowed}, index) => {
    const allow = allowed.map(tool => 'mcp__hscredit__' + tool)
    const native = '@deepseek-ai/dsh-tool-registry-native'
    const managed = id === 'standard' && input.workspace
    const plugins = [
      {id: 'persona', name: '@deepseek-ai/dsh-persona', config: {prefix: instruction, complete: true, includeRuntimeContext: false}},
      {id: 'tool-registry-native', name: managed ? import.meta.url : native,
        config: managed ? {allow, registry: pathToFileURL(runtime.resolve(native)).href} : {allow}}
    ]
    if (id === 'standard') {
      allow.unshift('skill')
      plugins.push(
        // 管理插件通过 customSkillDirs 展示只读来源。文件沙箱只能读取工作区，
        // 由 DSH 自身的 bundledSkillDir 加载工作区外的技能，不开放配置目录。
        {id: 'skill-filesystem', name: '@deepseek-ai/dsh-skill-filesystem',
          config: {customSkillDirs: [skillRoot], ...(managed ? {bundledSkillDir: skillRoot} : {})}},
        {id: 'tool-skill', name: '@deepseek-ai/dsh-tool-skill'}
      )
    }
    const config = {id, name, description, order: index + 1, plugins}
    return {id: 'preset-' + id, name: '@deepseek-ai/dsh-agent-preset', config}
  })
  const hide = input.workspace ? ['workspace', 'fs-sandbox', 'directory-picker'] : []
  const rows = [
    ...[...hide, 'preset-chat', 'preset-ptc', 'preset-minimal', 'preset-cordis', 'session-log-deepseek',
      'session-title-llm', 'open-in-app', 'ui-open-in-app', 'cua-runtime', 'ui-cua'].map(id => ({id, disabled: true})),
    {id: standard.id, config: standard.config},
    {id: 'sandbox-policy', config: {mode: 'read-only', workspaceRoot: workspace}},
    {insert: [...(input.workspace ? [] : [bridge]), ...specialists, {
      id: 'dsh-hscredit-context', name: 'dsh-hscredit-context',
      config: {guide: input.guide, referenced: input.referenced, bound, llm: pathToFileURL(runtime.resolve('@deepseek-ai/dsh-llm')).href}
    }]}
  ]
  if (input.workspace) rows.push(
    {insert: [
      {id: 'hscredit-workspace', name: new URL('./workspace.mjs', import.meta.url).href},
      {id: 'hscredit-user-skills', name: '@deepseek-ai/dsh-skill-filesystem',
        config: {providerName: 'hscredit-user', includeDefaultRoots: false, bundledSkillDir: join(home, 'skills')}},
      {id: 'hscredit-fs', name: new URL('./workspace-fs.mjs', import.meta.url).href},
      {id: 'hscredit-directory-picker', name: '@deepseek-ai/dsh-host-directory-picker-native'},
    ]},
    {id: 'working-directory', config: {defaultDirectory: workspace}},
  )
  if (process.env.HSCREDIT_AI_API_KEY) rows.push(
    {id: 'llm-pi-ai', config: provider},
    {id: 'agent-default-model', config: {provider: 'hscredit', model}}
  )
  const original = input.workspace ? await nativePresets(runtime, presets.length) : ''
  await writeFile(patch, stringify(rows) + original, {mode: 0o600})
  const cli = join(dirname(runtime.resolve('@deepseek-ai/dsh/package.json')), 'lib/bin.js')
  const env = {...process.env, DSH_HOME: home, HOME: userHome, USERPROFILE: userHome, DSH_PERMISSION_MODE: 'read-only'}
  const preload = []
  if (input.workspace) {
    // 在 Harness 读取启动环境前取走临时地址和凭据。原生设置仅持久化连接器开关。
    const {transport, url, headers, toolCallTimeoutMs, startupTimeoutMs, reconnect} = bridge.config
    env.HSCREDIT_MCP_SESSION = JSON.stringify({transport, url, headers, toolCallTimeoutMs, startupTimeoutMs, reconnect})
    preload.push('--import', pathToFileURL(join(plugin, 'session.js')).href)
  }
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
