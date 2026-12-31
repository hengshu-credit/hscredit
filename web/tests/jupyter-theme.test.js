import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {registerThemes} from '../../hscredit/resources/jupyter/labextensions/hscredit-theme/static/standalone.js'

const extensions = new URL('../../hscredit/resources/jupyter/labextensions/', import.meta.url)
const source = new URL('../../docs/_static/hengshucredit_logo.svg', import.meta.url)
const logo = url => readFileSync(url, 'utf8').replaceAll('\r\n','\n')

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
