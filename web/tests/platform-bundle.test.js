import assert from 'node:assert/strict'
import {readFileSync, readdirSync} from 'node:fs'
import {test} from 'node:test'

test('JupyterLab 启动画面随平台分发 HSCredit 品牌动画和减少动态效果的静态图',()=>{
  const assets=new URL('../../hscredit/resources/platform/assets/',import.meta.url)
  const files=readdirSync(assets).filter(name=>/^hscredit-loading-.*\.svg$/.test(name))
  assert.equal(files.length,1)
  const svg=readFileSync(new URL(files[0],assets),'utf8')
  const original=readFileSync(new URL('../../docs/assets/brand/hscredit-loading.svg',import.meta.url),'utf8')
  assert.equal(svg.replaceAll('\r\n','\n'),original.replaceAll('\r\n','\n'))
  assert.match(svg,/prefers-reduced-motion:\s*reduce/)
})

test('AI 助手随安装包分发衡枢官方标识，插件与平台使用同一份 SVG',()=>{
  const logo=readFileSync(new URL('../../docs/_static/hengshucredit_logo.svg',import.meta.url),'utf8')
  const asset=readFileSync(new URL('../../hscredit/resources/platform/assets/hscredit-logo.svg',import.meta.url),'utf8')
  assert.equal(asset.replaceAll('\r\n','\n'),logo.replaceAll('\r\n','\n'))
})

test('安装包仅携带当前入口及其递归引用的前端资源', () => {
  const platform = new URL('../../hscredit/resources/platform/', import.meta.url)
  const assets = new URL('assets/', platform)
  const files = readdirSync(assets, {withFileTypes: true}).filter(entry => entry.isFile()).map(entry => entry.name)
  const html = readFileSync(new URL('index.html', platform), 'utf8')
  const pending = Array.from(html.matchAll(/(?:src|href)="\/assets\/([^"]+)"/g), match => match[1])
  assert.ok(pending.some(name => name.endsWith('.js')), '入口应加载平台脚本')
  const reachable = new Set()
  while (pending.length) {
    const name = pending.pop()
    if (reachable.has(name)) continue
    reachable.add(name)
    assert.ok(files.includes(name), '入口引用的资源不存在：' + name)
    if (/\.(js|css)$/.test(name)) {
      const source = readFileSync(new URL(name, assets), 'utf8')
      pending.push(...files.filter(asset => !reachable.has(asset) && source.includes(asset)))
    }
  }
  assert.deepEqual(files.filter(name => !reachable.has(name)), [], '存在旧构建资源，请从 web 目录重新构建')
})

test('工作台和侧栏仅使用 Harness 对话，发布包不再包含本地工具或备用会话入口', () => {
  const assets = new URL('../../hscredit/resources/platform/assets/', import.meta.url)
  const scripts = readdirSync(assets).filter(name => name.endsWith('.js'))
    .map(name => readFileSync(new URL(name, assets), 'utf8')).join('\n')
  for (const entry of ['Harness Web', '使用指南', '/assistant/web', '/assistant/reference']) {
    assert.ok(scripts.includes(entry), '缺少助手功能：' + entry)
  }
  for (const entry of ['本地工具', '本地快捷工具', 'local-assistant', '/assistant/chat', 'host-actions']) {
    assert.ok(!scripts.includes(entry), '仍在加载旧助手功能：' + entry)
  }
})
