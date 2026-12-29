// 将平台提供的模式、技能和上下文配置编入当前用户的插件包，交给 DSH 随整包启停。
import {cp, mkdir, readFile, writeFile} from 'node:fs/promises'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'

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

export async function installContext(home, input, runtime, stringify, managedSkills) {
  const {tools, presets, skills} = input
  const plugin = join(home, 'node_modules/dsh-hscredit-context')
  await cp(new URL('./', import.meta.url), plugin, {recursive: true})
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
      {id: 'tool-registry-native', name: managed ? 'dsh-hscredit-context/registry' : native,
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
  const rows = [
    ...['preset-chat', 'preset-ptc', 'preset-minimal', 'preset-cordis'].map(id => ({id, disabled: true})),
    {id: standard.id, config: standard.config},
    {insert: specialists},
    {id: 'dsh-hscredit-context',
      config: {guide: input.guide, referenced: input.referenced, bound, llm: pathToFileURL(runtime.resolve('@deepseek-ai/dsh-llm')).href}},
  ]
  if (input.workspace) rows.push({insert: [
    ...(managedSkills ? [{id: 'hscredit-skills-manager', name: managedSkills}] : []),
    {id: 'hscredit-user-skills', name: '@deepseek-ai/dsh-skill-filesystem',
      config: {providerName: 'hscredit-user', includeDefaultRoots: false, bundledSkillDir: join(home, 'skills')}},
  ]})
  const original = input.workspace ? await nativePresets(runtime, presets.length) : ''
  const template = await readFile(new URL('./cordis.patch.yml', import.meta.url), 'utf8')
  await writeFile(join(plugin, 'cordis.patch.yml'), template + stringify(rows) + original, {mode: 0o600})
  return plugin
}
