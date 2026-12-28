// 原生 Web 和 SDK 共享 MCP 连接器。公共工作台使用固定 DSH_HOME，保留旧版快照目录。
import {spawn} from 'node:child_process'
import {cp, mkdir, writeFile} from 'node:fs/promises'
import {dirname, join} from 'node:path'
import {createInterface} from 'node:readline'
import {pathToFileURL} from 'node:url'

export async function startWeb({input, bridge, provider, send, lines, pending, runtime, stringify}) {
  const {root, model, tools, presets, skills} = input
  const home = join(root, 'home')
  const workspace = join(root, 'work')
  const patch = join(home, 'hscredit.patch.yml')
  await mkdir(workspace, {recursive: true})
  await cp(new URL('./plugin/', import.meta.url), join(home, 'node_modules/dsh-hscredit-context'), {recursive: true})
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
    const plugins = [
      {id: 'persona', name: '@deepseek-ai/dsh-persona', config: {prefix: instruction, complete: true, includeRuntimeContext: false}},
      {id: 'tool-registry-native', name: '@deepseek-ai/dsh-tool-registry-native', config: {allow}}
    ]
    if (id === 'standard') {
      allow.unshift('skill')
      plugins.push(
        {id: 'skill-filesystem', name: '@deepseek-ai/dsh-skill-filesystem', config: {customSkillDirs: [skillRoot]}},
        {id: 'tool-skill', name: '@deepseek-ai/dsh-tool-skill'}
      )
    }
    const config = {id, name, description, order: index + 1, plugins}
    return {id: 'preset-' + id, name: '@deepseek-ai/dsh-agent-preset', config}
  })
  const rows = [
    ...['preset-chat', 'preset-ptc', 'preset-minimal', 'preset-cordis', 'session-log-deepseek',
      'session-title-llm', 'open-in-app', 'ui-open-in-app', 'cua-runtime', 'ui-cua'].map(id => ({id, disabled: true})),
    {id: standard.id, config: standard.config},
    {id: 'sandbox-policy', config: {mode: 'read-only', workspaceRoot: workspace}},
    {insert: [bridge, ...specialists, {
      id: 'dsh-hscredit-context', name: 'dsh-hscredit-context',
      config: {guide: input.guide, referenced: input.referenced, llm: pathToFileURL(runtime.resolve('@deepseek-ai/dsh-llm')).href}
    }]}
  ]
  if (process.env.HSCREDIT_AI_API_KEY) rows.push(
    {id: 'llm-pi-ai', config: provider},
    {id: 'agent-default-model', config: {provider: 'hscredit', model}}
  )
  await writeFile(patch, stringify(rows), {mode: 0o600})
  const cli = join(dirname(runtime.resolve('@deepseek-ai/dsh/package.json')), 'lib/bin.js')
  const child = spawn(process.execPath, [cli, '--profile', 'web', '--patch', patch, '--no-open', '--host', '127.0.0.1', '--port', '0'], {
    cwd: workspace, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    env: {...process.env, DSH_HOME: home, HOME: workspace, USERPROFILE: workspace, DSH_PERMISSION_MODE: 'read-only'}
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
