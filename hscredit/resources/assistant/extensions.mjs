import {mkdir, readFile} from 'node:fs/promises'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'

// 使用 DSH 随包提供的扩展，保留插件管理页的启停、索引源和连接器配置。
const defaults = [
  '@deepseek-ai/dsh-experimental-plugin-market-bundle',
  '@deepseek-ai/dsh-client-ui-connectors',
]
// 社区公开目录。仅由 DSH 的发现页读取，安装插件仍需用户在原生界面确认。
const catalog = 'https://cdn.jsdelivr.net/npm/dsh-plugin-catalog/index.json'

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
    // 新建和升级只初始化一次，之后尊重用户在原生插件页主动关闭的项目。
    if (manifest.hscreditWebDefaults === 1) return
    const profile = manifest.dsh.profile
    if (!profile.bundles.includes(defaults[0])) {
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
    profile.bundles.push(...defaults.filter(name => !profile.bundles.includes(name)))
    await saveManifest(dir, {...manifest, hscreditWebDefaults: 1})
  })
}
