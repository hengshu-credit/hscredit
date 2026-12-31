import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {test} from 'node:test'
import {runInNewContext} from 'node:vm'
import {assistantTheme} from '../src/assistant-theme.js'
import {presets,resolveTheme} from '../src/theme.js'

test('工作台仅同步平台主题变量，明暗模式与色卡预设均可原样传递',t=>{
  const previous=globalThis.getComputedStyle
  t.after(()=>{if(previous)globalThis.getComputedStyle=previous;else delete globalThis.getComputedStyle})
  for(const scheme of ['light','dark'])for(let preset=0;preset<presets.length;preset++){
    const state=resolveTheme({scheme,preset})
    const vars={'--accent-text':state.accentText,'--brand':state.background,'--app-font':'AlimamaFangYuanTiVF','--private':'业务数据'}
    globalThis.getComputedStyle=()=>({getPropertyValue:key=>vars[key]||'',fontVariationSettings:'"wght" 600'})
    const snapshot=assistantTheme({dataset:{theme:scheme}})
    assert.equal(snapshot.dark,state.dark)
    assert.equal(snapshot.vars.brand,state.background)
    assert.equal(snapshot.vars['accent-text'],state.accentText)
    assert.equal(snapshot.vars['app-font'],vars['--app-font'])
    assert.equal(snapshot.variation,'"wght" 600')
    assert.ok(!JSON.stringify(snapshot).includes('业务数据'))
  }
})

test('助手的 xterm 与 Jupyter 共用终端字库、回退顺序与授权文件，代码和正文保持独立',()=>{
  const resources=new URL('../../hscredit/resources/',import.meta.url)
  const read=name=>readFileSync(new URL(name,resources),'utf8')
  const lab=read('jupyter/labextensions/hscredit-theme/static/remoteEntry.js')
  const family=lab.match(/const family = '([^']+)'/)[1].replaceAll('"','')
  assert.ok(family.startsWith('Maple Mono, ')&&family.includes('AlimamaFangYuanTiVF'))
  assert.ok(read('assistant/web.mjs').includes("terminalFontFamily: '"+family+"'"))
  const install=read('assistant/plugin/profile.js')
  for(const file of ['MapleMono-VF.woff2','MapleMono-OFL.txt'])assert.ok(install.includes(file))
  const theme=read('assistant/plugin/theme.css')
  assert.ok(theme.includes('plugins/dsh-hscredit-context/assets/MapleMono-VF.woff2'))
  assert.match(theme,/\.xterm \*\s*\{\s*font-family:var\(--dsh-font-family-terminal,monospace\)/)
  assert.doesNotMatch(theme,/:is\(pre,code,[^)]*\.xterm/)
})

test('主题通道核对父窗口和端口，切换主题只更新样式，不提前确认输入框握手',()=>{
  const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')
  const parent={postMessage:()=>assert.fail('不能在编辑器初始化前发送 ready')}
  const properties=new Map(),styles=[],fonts=[]
  const root={dataset:{},style:{setProperty:(key,value)=>properties.set(key,value)}}
  let receive,dispose,dark
  const document={
    fonts:{load(name){fonts.push(name);return Promise.resolve()}},
    referrer:'',documentElement:root,createElement:()=>({remove(){styles.pop()}}),
    head:{append:style=>styles.push(style)},body:{toggleAttribute:(_,value)=>{dark=value}},
  }
  const ctx={slots:{inject(){}},inject(){},on:()=>()=>{},effect(callback,name){
    if(name==='hscredit: platform theme')dispose=callback()
  }}
  const host={parent,addEventListener:(_,handler)=>{receive=handler},removeEventListener:()=>{receive=null},
    __ModuleLoader__:{load:plugin=>plugin.factory(()=>({})).apply(ctx)}}
  runInNewContext(source,{window:host,document,URL,location:new URL('http://127.0.0.1:9123'),CSS:{supports:()=>true}})
  function send(type,value,overrides={}){
    receive({source:parent,origin:'http://127.0.0.1:8765',...overrides,data:{channel:'hscredit-context',type,
      theme:{dark:value,vars:{page:value?'#0b1020':'#f3f4f6',brand:'linear-gradient(135deg,#2639e9,#536dfe)',text:'url(https://example.org)'}}}})
  }
  send('init',true,{source:{}})
  send('init',true,{origin:'https://example.org'})
  assert.equal(styles.length,0)
  assert.equal(fonts.length,0)
  send('init',false)
  assert.equal(dark,false)
  send('theme',true,{origin:'http://127.0.0.1:8766'})
  assert.equal(dark,false)
  send('theme',true)
  assert.equal(dark,true)
  assert.equal(properties.get('--hs-page'),'#0b1020')
  assert.equal(properties.get('--hs-brand'),'linear-gradient(135deg,#2639e9,#536dfe)')
  assert.ok(!properties.has('--hs-text'))
  assert.equal(styles.length,1)
  assert.deepEqual(fonts,['400 13px "Maple Mono"'])
  dispose()
  assert.equal(styles.length,0)
  assert.equal(receive,null)
})
