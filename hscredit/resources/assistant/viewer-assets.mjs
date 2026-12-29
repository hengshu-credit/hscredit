// 仅扫描锁定版本的官方客户端包，不加载发布者的 Harness 配置、插件或会话。
import {readdirSync} from 'node:fs'
import {createRequire} from 'node:module'
import {dirname, join} from 'node:path'
import {pathToFileURL} from 'node:url'

const runtime = createRequire(join(process.cwd(), 'package.json'))
const load = id => import(pathToFileURL(runtime.resolve(id)))
const name = key => '@deepseek-ai/dsh-' + key
const {bootInjections, orderByModuleGraph} = await load(name('client-modules'))
const rev = runtime(name('web-frontend') + '/package.json').version
const rows = new Map(), scripts = new Map(), chunks = {}
const settings = new Set([
  'client-ui-context-menu', 'client-ui-theme', 'client-locale', 'client-shortcuts', 'client-ui-settings',
  'client-ui-settings-general', 'client-ui-conversation', 'client-ui-chat', 'client-ui-workspace', 'client-connection',
].map(name))

async function add(id) {
  if (rows.has(id)) return
  const pkg = runtime(id + '/package.json')
  const {platform, inject, immediately, external} = pkg.dsh.client
  const target = pkg.exports['./client']
  const entry = target.browser ?? target.default ?? target
  if (platform !== 'web' || pkg.version !== rev || !/^\.\/lib\/client(?:\.browser)?\.js$/.test(entry)) {
    throw Error('分享视图依赖与 DSH Web 不匹配')
  }
  const folder = dirname(runtime.resolve(id + '/package.json'))
  scripts.set(id, join(folder, entry))
  // DSH 的异步 chunk 解析使用官方单包 URL 格式。语法高亮等大文件按需加载。
  const url = 'modules/??' + id + '/client.js&rev=' + rev
  for (const file of readdirSync(dirname(scripts.get(id)))) {
    if (/^client\.[\w.-]+\.js$/.test(file) && !/^client\.(?:node|browser)\.js$/.test(file)) {
      chunks['modules/' + id + '/' + file] = join(folder, 'lib', file)
    }
  }
  const row = {id, url, rev, inject, immediately, external}
  if (settings.has(id)) {
    // 只投影官方默认的动态 UI 配置，和宿主的模块配置发布逻辑一致。
    const {Config} = await load(id)
    row.config = Object.fromEntries(Object.entries(Config({})).map(([key, value]) => [key, value?.get?.()]))
  }
  rows.set(id, row)
  for (const dep of inject ?? []) await add(dep)
}

for (const key of [
  'client-modules', 'client-ui-dockkit', 'client-ui-trajectory', 'client-ui-chat', 'client-ui-tool',
  'client-ui-primitives', 'api-remotes', 'client-ui-theme', 'client-ui-react', 'client-ui-slots',
  'typert-registry', 'client-ui-settings-general', 'client-ui-brand-official',
]) await add(name(key))

const entries = orderByModuleGraph([...rows.values()])
const bootstrap = name('client-modules')
const application = entries.map(row => row.id).filter(id => id !== bootstrap)
const reader = {id: 'hscredit-reader', rev, url: 'reader.js', inject: [name('client-ui-workspace'), name('client-ui-conversation')]}
const graph = {
  rev, entries: [...entries, reader],
  batches: [
    {phase: 'bootstrap', url: 'client-modules.js', rev, entries: [bootstrap]},
    {phase: 'application', url: 'modules.js', rev, entries: application},
    {phase: 'application', url: reader.url, rev, entries: [reader.id]},
  ],
}
const queue = bootInjections(graph)[0].text
process.stdout.write(JSON.stringify({
  boot: queue + ';globalThis.__DSH_BOOT__=' + JSON.stringify(graph) + ';globalThis.__DSH_BOOT_READY__=Promise.withResolvers();',
  bootstrap: scripts.get(bootstrap),
  modules: application.map(id => scripts.get(id)),
  chunks,
}))
