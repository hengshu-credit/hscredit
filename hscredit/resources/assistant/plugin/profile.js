// 将平台技能和上下文配置编入当前用户的插件包，交给 DSH 随整包启停。
import {cp, mkdir, readFile, writeFile} from 'node:fs/promises'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'

// 直接扩展已登记的 DSH Web 预设。保留原生标识、排序、名称、工具和平台条件，
// 不重复注册原生模式，也不覆盖聊天模式的工具白名单。
async function skillPatch(runtime, id, skillRoot, input) {
  const {parseDocument} = await import(pathToFileURL(runtime.resolve('yaml')))
  const path = runtime.resolve('@deepseek-ai/dsh-web-app/presets/' + id + '.patch.yml')
  const doc = parseDocument(await readFile(path, 'utf8'))
  const row = doc.getIn([0, 'insert', 0])
  if (doc.errors.length || row?.getIn(['config', 'id']) !== id) throw Error('无法读取 DSH 预设：' + id)
  const plugins = row.getIn(['config', 'plugins'])
  const plugin = key => plugins.items.find(item => item.get('id') === key)
  if (id === 'standard') {
    // customSkillDirs 让技能管理页同时发现原生技能和平台技能。实际读取使用下方的受信任目录。
    plugin('skill-filesystem').getIn(['config', 'customSkillDirs']).add(skillRoot)
    const persona = plugin('persona').get('config')
    persona.set('prefix', persona.get('prefix') + '\n' + input.instruction)
  }
  // 显式选择 /技能 后，原生 tool-skill 会把技能正文传给本轮模型。
  if (!plugin('tool-skill')) plugins.add({id: 'tool-skill', name: '@deepseek-ai/dsh-tool-skill'})
  row.delete('name')
  doc.contents.items[0] = row
  return doc.toString()
}

export async function installContext(home, input, runtime, stringify, managedSkills) {
  const {tools, skills} = input
  const plugin = join(home, 'node_modules/dsh-hscredit-context')
  await cp(new URL('./', import.meta.url), plugin, {recursive: true})
  await cp(new URL('../../platform/assets/hscredit-logo.svg', import.meta.url), join(plugin, 'lib/assets/hscredit-logo.svg'))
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
  // 所有会话共用同一个技能来源，输入单个 / 即可看到候选，无需先切换模式。
  const rows = [
    {insert: [{id: 'hscredit-builtin-skills', name: '@deepseek-ai/dsh-skill-filesystem',
      config: {providerName: 'hscredit-builtins', includeDefaultRoots: false, bundledSkillDir: skillRoot}}]},
    {id: 'dsh-hscredit-context',
      config: {guide: input.guide, referenced: input.referenced, bound, llm: pathToFileURL(runtime.resolve('@deepseek-ai/dsh-llm')).href}},
  ]
  if (input.workspace) rows.push({insert: [
    ...(managedSkills ? [{id: 'hscredit-skills-manager', name: managedSkills}] : []),
    {id: 'hscredit-user-skills', name: '@deepseek-ai/dsh-skill-filesystem',
      config: {providerName: 'hscredit-user', includeDefaultRoots: false, bundledSkillDir: join(home, 'skills')}},
  ]})
  const patches = await Promise.all(['standard', 'chat', 'minimal'].map(id => skillPatch(runtime, id, skillRoot, input)))
  const template = await readFile(new URL('./cordis.patch.yml', import.meta.url), 'utf8')
  await writeFile(join(plugin, 'cordis.patch.yml'), template + stringify(rows) + patches.join('\n'), {mode: 0o600})
  return plugin
}
