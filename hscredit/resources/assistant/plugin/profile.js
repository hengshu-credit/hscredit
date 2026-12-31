// 将平台技能和上下文配置编入当前用户的插件包，交给 DSH 随整包启停。
import {cp, mkdir, readFile, writeFile} from 'node:fs/promises'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'

// 直接扩展已登记的 DSH Web 预设。保留原生标识、排序、名称、工具和平台条件，
// 不重复注册原生模式，也不覆盖聊天模式的工具白名单。
async function skillPatch(runtime, id, input) {
  const {parseDocument} = await import(pathToFileURL(runtime.resolve('yaml')))
  const path = runtime.resolve('@deepseek-ai/dsh-web-app/presets/' + id + '.patch.yml')
  const doc = parseDocument(await readFile(path, 'utf8'))
  const row = doc.getIn([0, 'insert', 0])
  if (doc.errors.length || row?.getIn(['config', 'id']) !== id) throw Error('无法读取 DSH 预设：' + id)
  const plugins = row.getIn(['config', 'plugins'])
  const plugin = key => plugins.items.find(item => item.get('id') === key)
  // 启动时不扫描父目录的指令文件，不向模型提供宿主脚本或插件管理入口。
  const blocked = new Set(['agent-instructions', 'tool-cordis', 'tool-document', 'tool-plugin-manager', 'tool-plugin-market'])
  plugins.items = plugins.items.filter(item => !blocked.has(item.get('id')))
  const delegation = plugin('delegation')?.get('config')
  if (delegation) delegation.items = delegation.items.filter(item => !['workflow-ptc', 'tool-workflow'].includes(item.get('id')))
  if (id === 'ptc') {
    // 仅保留逐项受权的直接工具调用，不向工作台提供任意 Node 脚本。
    const registry = plugin('tool-registry-ptc')
    registry.set('name', '@deepseek-ai/dsh-tool-registry-native')
  }
  if (id === 'standard') {
    const persona = plugin('persona').get('config')
    persona.set('prefix', persona.get('prefix') + '\n' + input.instruction)
  }
  if (id === 'minimal') {
    // 原生持久命令依赖宿主 Shell 的启动脚本。精简模式也改用工作区命令执行器。
    const dialect = process.platform === 'win32' ? 'pwsh' : 'bash'
    plugins.items = plugins.items.filter(item => item.get('id') !== 'persistent-shell')
    plugins.add(doc.createNode({id: 'tool-' + dialect, name: '@deepseek-ai/dsh-tool-' + dialect}))
  }
  // 显式选择 /技能 后，原生 tool-skill 会把技能正文传给本轮模型。
  if (!plugin('tool-skill')) plugins.add({id: 'tool-skill', name: '@deepseek-ai/dsh-tool-skill'})
  row.delete('name')
  doc.contents.items[0] = row
  return doc.toString()
}

export async function installContext(home, input, runtime, stringify, {managedSkills, globalSkillRoot}) {
  const {tools, skills} = input
  const plugin = join(home, 'node_modules/dsh-hscredit-context')
  await cp(new URL('./', import.meta.url), plugin, {recursive: true})
  // DSH 按普通脚本加载插件，安装时把共用样式写入模板，避免依赖额外的跨域请求。
  const client = join(plugin, 'client.js')
  const theme = await readFile(join(plugin, 'theme.css'), 'utf8')
  // 文件视图是独立的无依赖 ES 模块，内联到插件作用域后仍由 DSH 管理启停。
  const views = await readFile(join(plugin, 'file-views.js'), 'utf8')
  await writeFile(client, (await readFile(client, 'utf8'))
    .replace('/* hscredit:notebook */ false', String(tools.some(tool => tool.name === 'hscredit_jupyter')))
    .replace('/* hscredit:theme.css */', () => theme)
    .replace('/* hscredit:file-views.js */', () => views.replace(/^export /gm, '')))
  await cp(new URL('../../platform/assets/hscredit-logo.svg', import.meta.url), join(plugin, 'lib/assets/hscredit-logo.svg'))
  // 终端与 Jupyter 共用同一份等宽字库，助手独立启动时也可从自身端口加载。
  const terminalAssets = new URL('../../jupyter/labextensions/hscredit-theme/static/', import.meta.url)
  for (const file of ['MapleMono-VF.woff2', 'MapleMono-OFL.txt']) {
    await cp(new URL(file, terminalAssets), join(plugin, 'lib/assets', file))
  }
  // 升级前未绑定数据的通用会话中也写入过 hsflow。改用独立目录，不扫描旧的执行指引。
  const bound = tools.some(tool => tool.name === 'hscredit_flow_run')
  const skillRoot = globalSkillRoot ?? join(home, bound ? 'hscredit-skills' : 'hscredit-guide-skills')
  await mkdir(skillRoot, {recursive: true})
  for (const {name, description, operation, guide: workflow} of skills) {
    const folder = join(skillRoot, name)
    await mkdir(folder, {recursive: true})
    const body = workflow || ('调用 mcp__hscredit__hscredit_run_skill。参数 skill 为 ' + name + '，operation 为 ' + operation +
      '，同时传入特征数组 features 和目标列 target。先查询 mcp__hscredit__hscredit_skills 核对参数。只操作当前表格版本。')
    const guide = '---\n' + stringify({name, description}) + '---\n' + description + '\n' + body + '\n'
    await writeFile(join(folder, 'SKILL.md'), guide)
  }
  // 管理器按全局来源的启停策略提供技能。仅在没有全局来源时使用独立加载器，
  // 避免第二份注册绕过用户在技能页设置的禁用状态。
  const providers = []
  if (!globalSkillRoot) providers.push({
    id: 'hscredit-builtin-skills', name: '@deepseek-ai/dsh-skill-filesystem',
    config: {providerName: 'hscredit-builtins', includeDefaultRoots: false, bundledSkillDir: skillRoot},
  })
  if (managedSkills) providers.push({id: 'hscredit-skills-manager', name: managedSkills})
  if (input.workspace) providers.push({
    id: 'hscredit-user-skills', name: '@deepseek-ai/dsh-skill-filesystem',
    config: {providerName: 'hscredit-user', includeDefaultRoots: false, bundledSkillDir: join(home, 'skills')},
  })
  const rows = [
    {id: 'dsh-hscredit-context',
      config: {guide: input.guide, referenced: input.referenced, bound, llm: pathToFileURL(runtime.resolve('@deepseek-ai/dsh-llm')).href}},
    {insert: providers},
  ]
  const patches = await Promise.all(['standard', 'chat', 'minimal', 'ptc', 'cordis'].map(id => skillPatch(runtime, id, input)))
  const template = await readFile(new URL('./cordis.patch.yml', import.meta.url), 'utf8')
  await writeFile(join(plugin, 'cordis.patch.yml'), template + stringify(rows) + patches.join('\n'), {mode: 0o600})
  return plugin
}
