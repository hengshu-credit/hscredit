import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {registerThemes} from '../../hscredit/resources/jupyter/labextensions/hscredit-theme/static/standalone.js'

const extensions = new URL('../../hscredit/resources/jupyter/labextensions/', import.meta.url)
const source = new URL('../../docs/_static/hengshucredit_logo.svg', import.meta.url)
const logo = url => readFileSync(url, 'utf8').replaceAll('\r\n','\n')

test('Lab 3 和 4 的弹窗与通知按钮使用平台尺寸及主题，危险、禁用和键盘焦点均可区分',()=>{
  const file=name=>readFileSync(new URL('hscredit-theme/static/'+name,extensions),'utf8')
  const css=file('theme.css')
  const web=readFileSync(new URL('../src/theme.css',import.meta.url),'utf8')
  const height=web.split('--control-height:')[1].split(';')[0]
  assert.ok(file('standalone.css').includes('--hs-control-height:'+height+';'))
  assert.ok(file('remoteEntry.js').includes("'control-height'"))
  assert.match(css,/\.jp-Dialog-footer:has\(> \.jp-Dialog-button\),\.jp-Dialog-footerButtons,\.jp-toast-buttonBar\)[^{]*\{[^}]*flex-wrap:wrap/)
  const rules=css.slice(css.indexOf(':is(.jp-Dialog-button,.jp-toast-button)'))
  assert.match(rules,/min-height:var\(--hs-control-height\);[^}]*overflow-wrap:anywhere/)
  assert.match(rules,/\.jp-mod-accept\s*\{[^}]*var\(--hs-brand\)[^}]*var\(--hs-on-brand\)/)
  assert.match(rules,/\.jp-mod-warn\s*\{[^}]*var\(--hs-danger-bg\)[^}]*var\(--hs-danger\)/)
  assert.match(rules,/:hover[^{]*\{[^}]*var\(--hs-accent-soft\)/)
  assert.match(rules,/:focus-visible\s*\{[^}]*outline:2px solid var\(--hs-accent-text\)/)
  assert.match(rules,/:disabled,\[aria-disabled=true\][^{]*\{[^}]*var\(--hs-soft\)[^}]*var\(--hs-muted\)[^}]*cursor:not-allowed/)
})

test('独立主题与 Web 使用相同的表格尺寸、分隔线及配色，宽表按单行内容布局',()=>{
  const web=readFileSync(new URL('../src/theme.css',import.meta.url),'utf8')
  const standalone=readFileSync(new URL('hscredit-theme/static/standalone.css',extensions),'utf8')
  const css=readFileSync(new URL('hscredit-theme/static/theme.css',extensions),'utf8')
  for(const token of ['header-height','row-height','tint','rule','head','row','stripe','hover']){
    const property='--table-'+token
    const definition=web.split(property+':')[1].split(';')[0]
    assert.ok(standalone.includes((property+':'+definition+';').replaceAll('--','--hs-')),property)
  }
  assert.match(css,/\.jp-RenderedHTMLCommon table\s*\{[^}]*width:\s*max-content;[^}]*table-layout:\s*auto;/)
  assert.match(css,/table thead :is\(th,td\)\s*\{[^}]*white-space:\s*nowrap/)
  assert.match(css,/\.jp-RenderedHTMLCommon:has\(table\)\s*\{[^}]*overflow-x:\s*auto/)
  assert.match(css,/\.hs-table-scroll\s*\{[^}]*max-height:\s*var\(--hs-height,[^}]*overflow:\s*auto/)
  assert.match(css,/table thead\s*\{[^}]*position:\s*sticky;[^}]*top:\s*0;/)
  assert.match(css,/table\.hs-fixed-columns\s*\{[^}]*table-layout:\s*fixed;[^}]*width:\s*var\(--hs-width\)/)
  assert.match(css,/#jp-top-panel, #jp-menu-panel, \.jp-SideBar\)\s*\{[^}]*--jp-border-color0:[^}]*var\(--hs-accent-text\)[^}]*var\(--hs-border\)/)
})

test('Lab 菜单栏使用平台标志，工作台导航和标题共用继承前景色的 Jupyter 图标',()=>{
  const css=readFileSync(new URL('hscredit-theme/static/theme.css',extensions),'utf8')
  assert.match(css,/:root\[data-hscredit\] #jp-MainLogo\s*\{[^}]*hscredit-logo\.svg[^}]*var\(--jp-ui-font-size1\)/)
  assert.match(css,/#jp-MainLogo > svg\s*\{visibility:hidden/)
  const app=readFileSync(new URL('../src/App.vue',import.meta.url),'utf8')
  assert.match(app,/id:'jupyter',name:'JupyterLab',icon:JupyterLogo/)
  const icon=readFileSync(new URL('../src/components/JupyterLogo.vue',import.meta.url),'utf8')
  assert.match(icon,/fill="currentColor"/)
  assert.doesNotMatch(icon,/(?:fill|stroke)="#/)
})

test('主题和片段两个预构建扩展均使用平台官方 SVG，独立主题自带字库', () => {
  for (const name of ['hscredit-theme', 'hscredit-snippets']) {
    const base = new URL(name+'/', extensions)
    const meta = JSON.parse(readFileSync(new URL('package.json', base), 'utf8'))
    assert.equal(meta.name, name)
    assert.equal(logo(new URL(meta.icon, base)), logo(source))
  }
  assert.deepEqual(readFileSync(new URL('hscredit-theme/static/HSCredit-FangYuan.woff2',extensions)),
    readFileSync(new URL('../public/fonts/font.woff2',import.meta.url)))
})

test('独立安装在原生主题菜单注册明暗两项，资源使用当前服务器前缀，切回原主题解除绑定', async () => {
  const themes=[], links=[], signals=[]
  const manager={register:t=>themes.push(t), loadCSS:url=>links.push(url)}
  const root={dataset:{}}
  const base=new URL('https://example.org/team/lab/extensions/hscredit-theme/static/')
  registerThemes(manager,root,base,signal=>signals.push(signal))
  assert.deepEqual(themes.map(t=>[t.name,t.isLight]),[['HSCredit Light',true],['HSCredit Dark',false]])
  assert.deepEqual(root.dataset,{})
  for (const theme of themes) {
    await theme.load()
    const mode=theme.isLight?'light':'dark'
    assert.equal(root.dataset.hscredit,mode)
    assert.deepEqual(links.splice(0),['@jupyterlab/theme-'+mode+'-extension/index.css',new URL('standalone.css',base).href])
    assert.equal(signals.at(-1).aborted,false)
    await theme.unload()
    assert.equal(signals.at(-1).aborted,true)
    assert.deepEqual(root.dataset,{})
  }
})
