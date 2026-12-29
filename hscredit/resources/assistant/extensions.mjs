import {access, cp, mkdir, readFile, readlink, symlink, unlink} from 'node:fs/promises'
import {dirname, join, relative, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'

// 使用 DSH 随包提供的扩展，保留插件管理页的启停、索引源和连接器配置。
const defaults = [
  '@deepseek-ai/dsh-experimental-plugin-market-bundle',
  '@deepseek-ai/dsh-client-ui-connectors',
]
const skillManager = '@michengai/dsh-skills-manager'
const context = 'dsh-hscredit-context'
const market = 'dshmarket'
const liveShare = '@deepseek-ai/dsh-experimental-liveshare'
// 社区公开目录。仅由 DSH 的发现页读取，安装插件仍需用户在原生界面确认。
const catalog = 'https://cdn.jsdelivr.net/npm/dsh-plugin-catalog/index.json'

// 市场直接从 profile/node_modules 读取已安装版本。把本地依赖链接到与 DSH 一致的目录。
async function linkPackage(dir, name, source, previous) {
  const target = join(dir, 'node_modules', name)
  const spec = 'link:' + relative(dir, source).replaceAll('\\', '/')
  if (previous && previous !== spec && !(name === market && previous.startsWith('link:') &&
      previous.endsWith('/hscredit-dshmarket'))) return previous
  await mkdir(dirname(target), {recursive: true})
  try {
    const existing = resolve(dirname(target), await readlink(target))
    if (existing === source) return spec
    // 仅迁移上次锁文件对应的链接，不覆盖用户自行安装的目录或其他链接。
    if (!previous || existing !== resolve(dir, previous.slice(5))) return previous
    await unlink(target)
  } catch (error) {
    if (error.code === 'EINVAL') return previous
    if (error.code !== 'ENOENT') throw error
  }
  await symlink(source, target, process.platform === 'win32' ? 'junction' : 'dir')
  return spec
}

async function syncMarketSettings(path, defaults, required, writeFileAtomic) {
  let current = {}
  try {
    current = JSON.parse(await readFile(path, 'utf8'))
    if (!current || typeof current !== 'object' || Array.isArray(current)) return
  } catch (error) {
    // 损坏的策略必须交给市场按原有规则处理，不能用空策略覆盖访问限制。
    if (error instanceof SyntaxError) return
    if (error.code !== 'ENOENT') throw error
  }
  const next = {...defaults, ...current, ...required}
  if (Object.keys(next).every(key => current[key] === next[key])) return
  await writeFileAtomic(path, JSON.stringify(next, null, 2) + '\n', {mode: 0o600})
}

// 新装和旧工作台共用管理器的全局只读来源。使用管理器的目录校验和原子写入，
// 不把内置文件混进可编辑的个人技能目录，也不覆盖已有的来源开关和分组。
async function initializeSkillManager(home, runtime, skillRoot, first) {
  const previous = process.env.DSH_HOME
  try {
    process.env.DSH_HOME = home
    const {setEntryLocation, reloadRootPathOverrides, addCustomSources} = await import(new URL('./core.js', pathToFileURL(runtime.resolve(skillManager))))
    const config = reloadRootPathOverrides()
    if (first) {
      try {
        await access(join(home, 'skills-manager', 'state.json'))
      } catch (error) {
        if (error.code !== 'ENOENT') throw error
        await setEntryLocation('both')
      }
    }
    const existing = config.customSources.find(source => resolve(source.path) === resolve(skillRoot))
    if (existing) return existing.id
    // 存在无效条目时不能把部分解析的配置写回。保留原配置，待修复后重试。
    if (config.warnings.length) return
    await mkdir(skillRoot, {recursive: true})
    const result = await addCustomSources({label: 'HSCredit', path: skillRoot})
    if (result.ok) return result.added[0]?.id
  } finally {
    if (previous === undefined) delete process.env.DSH_HOME
    else process.env.DSH_HOME = previous
  }
}

export async function enableWebExtensions(home, runtime, workspace) {
  const load = name => import(pathToFileURL(runtime.resolve('@deepseek-ai/' + name)))
  const {initProfile, resolveProfileDir, readProfileManifest, loadOptionalPatches, PROFILE_PATCH_FILENAME} = await load('dsh-app-boot')
  const {PROFILE_TEMPLATES} = await load('dsh-official-bundles')
  const {withFileLock, writeFileAtomic} = await load('dsh-atomic-write')
  const {saveManifest} = await load('dsh-plugin-manager/operations')
  const dir = resolveProfileDir('web', home)
  await mkdir(dir, {recursive: true})
  let managedSkills, globalSkillRoot, configureMarket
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
    manifest.dependencies ??= {}
    const oldMarket = manifest.dependencies['dsh-market'] || profile.bundles.includes('dsh-market')
    const originalMarket = manifest.dependencies[market]
    const contextDir = join(home, 'node_modules', context)
    if (workspace && (previous < 3 || manifest.dependencies[context])) {
      await mkdir(contextDir, {recursive: true})
      await linkPackage(dir, context, contextDir, manifest.dependencies[context])
    }
    if (workspace && !oldMarket && (originalMarket || (previous < 4 && !profile.bundles.includes(market)))) {
      // DSH 优先解析运行时同名包。使用 npm 别名，避免覆盖用户自行安装的市场版本。
      const source = dirname(runtime.resolve('hscredit-dshmarket/package.json'))
      const spec = await linkPackage(dir, market, source, originalMarket)
      if (spec) manifest.dependencies[market] = spec
      if (!originalMarket && spec) profile.bundles.push(market)
    }
    // DSH 的 config 会整段替换。用户为市场指定了策略文件等配置时，保留完整配置。
    configureMarket = workspace && (manifest.dependencies[market] || profile.bundles.includes(market)) &&
      ![dir, home].some(root => loadOptionalPatches('dsh', join(root, PROFILE_PATCH_FILENAME))
        ?.some(row => row.id === 'dsh-market' && row.config))
    // 市场配置独立于安装版本。先修正旧工作台和手装版本的入口及推广，再判断是否需要升级。
    if (workspace && profile.bundles.some(name => name === market || name === 'dsh-market')) {
      await syncMarketSettings(join(dir, '.dsh-market/state.json'),
        {settingsSection: false}, {pluginsTab: true, sidebarEntry: false}, writeFileAtomic)
    }
    if (workspace && (manifest.dependencies[market] || oldMarket || profile.bundles.includes(market))) {
      await syncMarketSettings(join(home, 'dsh-market/policy.json'),
        {telemetry: false}, {sponsors: false, submitUrl: false}, writeFileAtomic)
    }
    // 与市场版本独立升级。成功登记后不因重启而重新添加用户移除的来源。
    const previousSource = manifest.hscreditGlobalSkillSource
    if (workspace && (managedSkills || profile.bundles.includes(skillManager))) {
      const skillRoot = join(home, 'hscredit-skills')
      const source = previousSource || await initializeSkillManager(home, runtime, skillRoot, previous < 2)
      if (source) {
        manifest.hscreditGlobalSkillSource = source
        globalSkillRoot = skillRoot
      }
    }
    // 新建和升级只初始化一次，之后尊重用户在原生插件页主动关闭或卸载的项目。
    const version = workspace ? 5 : 3
    if (workspace && previous < 5 && !profile.bundles.includes(liveShare) && !manifest.dependencies[liveShare]) {
      // DSH 也允许在用户补丁中手动挂载 LiveShare，避免重复注册同一个 Host。
      const configured = [dir, home].some(root => loadOptionalPatches('dsh', join(root, PROFILE_PATCH_FILENAME))
        ?.some(row => row.id === 'liveshare-share-host' || row.insert?.some(entry => entry.name === liveShare)))
      if (!configured) profile.bundles.push(liveShare)
    }
    if (previous >= version && originalMarket === manifest.dependencies[market] && previousSource === manifest.hscreditGlobalSkillSource) return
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
    }
    // DSH 用 dependencies 记录已安装的包，bundles 只记录启用状态。旧版已停用的插件不能重新打开。
    if (previous < 3) manifest.dependencies[context] ??= 'link:' + relative(dir, contextDir).replaceAll('\\', '/')
    await saveManifest(dir, {...manifest, hscreditWebDefaults: Math.max(version, previous)})
  })
  return {managedSkills, globalSkillRoot, configureMarket}
}
