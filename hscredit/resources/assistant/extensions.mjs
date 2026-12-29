import {access, cp, mkdir, readFile} from 'node:fs/promises'
import {dirname, join, relative} from 'node:path'
import {pathToFileURL} from 'node:url'

// 使用 DSH 随包提供的扩展，保留插件管理页的启停、索引源和连接器配置。
const defaults = [
  '@deepseek-ai/dsh-experimental-plugin-market-bundle',
  '@deepseek-ai/dsh-client-ui-connectors',
]
const skillManager = '@michengai/dsh-skills-manager'
const context = 'dsh-hscredit-context'
// 社区公开目录。仅由 DSH 的发现页读取，安装插件仍需用户在原生界面确认。
const catalog = 'https://cdn.jsdelivr.net/npm/dsh-plugin-catalog/index.json'

// 插件默认仅在设置页显示。首次启用时由插件生成完整配置，不覆盖用户已有的入口、分组和来源策略。
async function initializeSkillManager(home, runtime) {
  try {
    await access(join(home, 'skills-manager', 'state.json'))
    return
  } catch (error) {
    if (error.code !== 'ENOENT') throw error
  }
  const previous = process.env.DSH_HOME
  try {
    process.env.DSH_HOME = home
    const {setEntryLocation} = await import(new URL('./core.js', pathToFileURL(runtime.resolve(skillManager))))
    await setEntryLocation('both')
  } finally {
    if (previous === undefined) delete process.env.DSH_HOME
    else process.env.DSH_HOME = previous
  }
}

export async function enableWebExtensions(home, runtime, workspace) {
  const load = name => import(pathToFileURL(runtime.resolve('@deepseek-ai/' + name)))
  const {initProfile, resolveProfileDir, readProfileManifest, PROFILE_PATCH_FILENAME} = await load('dsh-app-boot')
  const {PROFILE_TEMPLATES} = await load('dsh-official-bundles')
  const {withFileLock, writeFileAtomic} = await load('dsh-atomic-write')
  const {saveManifest} = await load('dsh-plugin-manager/operations')
  const dir = resolveProfileDir('web', home)
  await mkdir(dir, {recursive: true})
  let managedSkills
  await withFileLock(join(dir, 'package.json'), async () => {
    initProfile(dir, PROFILE_TEMPLATES.web.bundles)
    const manifest = readProfileManifest('dsh', dir)
    const profile = manifest.dsh.profile
    const previous = manifest.hscreditWebDefaults ?? 0
    if (workspace && !manifest.dependencies?.[skillManager] && (previous < 2 || profile.bundles.includes(skillManager))) {
      const source = dirname(runtime.resolve(skillManager + '/package.json'))
      await cp(source, join(home, 'node_modules', skillManager), {recursive: true})
      managedSkills = skillManager
    }
    // 新建和升级只初始化一次，之后尊重用户在原生插件页主动关闭的项目。
    if (manifest.hscreditWebDefaults >= 3) return
    if (workspace && !previous && !profile.bundles.includes(defaults[0])) {
      const {parseDocument, isSeq} = await import(pathToFileURL(runtime.resolve('yaml')))
      const path = join(dir, PROFILE_PATCH_FILENAME)
      await withFileLock(path, async () => {
        const patch = parseDocument(await readFile(path, 'utf8'))
        // 已有市场配置（包括手动清空的索引）或自定义 YAML 标签时，原样保留。
        if (patch.errors.length || patch.warnings.length || !isSeq(patch.contents) ||
            patch.contents.items.some(row => row?.get?.('id') === 'plugin-market')) return
        patch.add({id: 'plugin-market', config: {indexes: [catalog]}})
        await writeFileAtomic(path, patch.toString(), {mode: 0o600})
      })
    }
    if (previous < 2) {
      const additions = workspace ? [...(previous ? [] : defaults), skillManager, context] : [context]
      profile.bundles.push(...additions.filter(name => !profile.bundles.includes(name) && !manifest.dependencies?.[name]))
      if (workspace && profile.bundles.includes(skillManager)) await initializeSkillManager(home, runtime)
    }
    // DSH 用 dependencies 记录已安装的包，bundles 只记录启用状态。旧版已停用的插件不能重新打开。
    manifest.dependencies ??= {}
    manifest.dependencies[context] ??= 'link:' + relative(dir, join(home, 'node_modules', context)).replaceAll('\\', '/')
    await saveManifest(dir, {...manifest, hscreditWebDefaults: 3})
  })
  return managedSkills
}
