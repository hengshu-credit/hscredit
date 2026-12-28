import {access, cp, mkdir, readFile} from 'node:fs/promises'
import {dirname, join} from 'node:path'
import {pathToFileURL} from 'node:url'

// 使用 DSH 随包提供的扩展，保留插件管理页的启停、索引源和连接器配置。
const defaults = [
  '@deepseek-ai/dsh-experimental-plugin-market-bundle',
  '@deepseek-ai/dsh-client-ui-connectors',
]
const skillManager = '@michengai/dsh-skills-manager'
const workspaceBundles = [skillManager, 'dsh-hscredit-context']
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

export async function enableWebExtensions(home, runtime) {
  const load = name => import(pathToFileURL(runtime.resolve('@deepseek-ai/' + name)))
  const {initProfile, resolveProfileDir, readProfileManifest, PROFILE_PATCH_FILENAME} = await load('dsh-app-boot')
  const {PROFILE_TEMPLATES} = await load('dsh-official-bundles')
  const {withFileLock, writeFileAtomic} = await load('dsh-atomic-write')
  const {saveManifest} = await load('dsh-plugin-manager/operations')
  const dir = resolveProfileDir('web', home)
  await mkdir(dir, {recursive: true})
  await withFileLock(join(dir, 'package.json'), async () => {
    initProfile(dir, PROFILE_TEMPLATES.web.bundles)
    const manifest = readProfileManifest('dsh', dir)
    // Cordis 在配置目录加载外部插件。与平台上下文插件一样，复用锁文件安装的代码，
    // 不向用户的 profile 添加 pnpm 依赖，也不覆盖用户在其中单独安装的插件。
    if (!manifest.dependencies?.[skillManager]) {
      const source = dirname(runtime.resolve(skillManager + '/package.json'))
      await cp(source, join(home, 'node_modules', skillManager), {recursive: true})
    }
    // 新建和升级只初始化一次，之后尊重用户在原生插件页主动关闭的项目。
    if (manifest.hscreditWebDefaults >= 2) return
    const profile = manifest.dsh.profile
    const upgrade = manifest.hscreditWebDefaults === 1
    if (!upgrade && !profile.bundles.includes(defaults[0])) {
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
    const additions = upgrade ? workspaceBundles : [...defaults, ...workspaceBundles]
    profile.bundles.push(...additions.filter(name => !profile.bundles.includes(name) && !manifest.dependencies?.[name]))
    if (profile.bundles.includes(skillManager)) await initializeSkillManager(home, runtime)
    await saveManifest(dir, {...manifest, hscreditWebDefaults: 2})
  })
}
