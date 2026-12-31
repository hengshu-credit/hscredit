import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {test} from 'node:test'
import {runInNewContext} from 'node:vm'
import {useJupyterSession} from '../src/jupyter.js'
import {datasetCode,snippetCode} from '../../hscredit/resources/jupyter/labextensions/hscredit-snippets/static/code.js'
import {createSidebar} from '../../hscredit/resources/jupyter/labextensions/hscredit-snippets/static/panel.js'
import vite from '../vite.config.js'

test('仅在平台嵌入时同步宿主字体和主题',async()=>{
  const base=new URL('../../hscredit/resources/jupyter/labextensions/hscredit-theme/',import.meta.url)
  const {name,jupyterlab:{_build}}=JSON.parse(readFileSync(new URL('package.json',base),'utf8'))
  const src=new URL(_build.load,base)
  const values=new Map(),events=new Map(),source={dataset:{theme:'light'}}
  const document={documentElement:{dataset:{},style:{setProperty:(k,v)=>values.set(k,v)}},body:{dataset:{jpThemeName:'JupyterLab Light'}},
    currentScript:{src:src.href},getElementById:()=>null,createElement:()=>({}),head:{appendChild:node=>assert.equal(node.href,new URL('static/theme.css',base).href)}}
  const window={innerWidth:850,addEventListener:(k,v)=>events.set(k,v)}
  const parent={document:{documentElement:source},addEventListener:window.addEventListener,removeEventListener:k=>events.delete(k),
    getComputedStyle:()=>({getPropertyValue:k=>({
      '--app-font':'界面字体','--code-font':'代码字体','--surface':source.dataset.theme==='dark'?'#151d31':'#ffffff',
      '--scrollbar-track':source.dataset.theme==='dark'?'#182238':'#f8fafc',
      '--scrollbar-thumb':source.dataset.theme==='dark'?'#a26af5':'#2639e9',
      '--table-header-height':'34px','--table-row-height':'36px',
      '--table-row':source.dataset.theme==='dark'?'#182238':'#fafbff',
      '--table-rule':source.dataset.theme==='dark'?'#6552a3':'#6572ec',
    })[k]||''})}
  class MutationObserver{constructor(cb){this.cb=cb}observe(){events.set('panel',this.cb)}disconnect(){events.delete('panel')}}
  runInNewContext(readFileSync(src,'utf8'),{URL,window,document,MutationObserver,AbortController})
  const plugin=(await window._JUPYTERLAB[name].get(_build.extension))()
  const commands=[]
  const app={restored:Promise.resolve(),commands:{hasCommand:()=>true,execute:(id,{theme})=>{commands.push([id,theme]);document.body.dataset.jpThemeName=theme}}}
  window.parent=window
  plugin.activate(app)
  assert.equal(events.size,0)
  window.parent=parent
  window.frameElement={hscredit:{}}
  plugin.activate(app)
  assert.equal(values.get('--hs-app-font'),'界面字体')
  assert.equal(values.get('--hs-code-font'),'代码字体')
  assert.equal(values.get('--hs-scrollbar-track'),'#f8fafc')
  assert.equal(values.get('--hs-scrollbar-thumb'),'#2639e9')
  assert.equal(values.get('--hs-table-header-height'),'34px')
  assert.equal(values.get('--hs-table-row-height'),'36px')
  assert.equal(values.get('--hs-table-row'),'#fafbff')
  assert.equal(values.get('--hs-table-rule'),'#6572ec')
  source.dataset.theme='dark'
  events.get('hscredit-theme-change')()
  await new Promise(resolve=>setImmediate(resolve))
  assert.equal(values.get('--hs-surface'),'#151d31')
  assert.equal(values.get('--hs-scrollbar-track'),'#182238')
  assert.equal(values.get('--hs-scrollbar-thumb'),'#a26af5')
  assert.equal(values.get('--hs-table-row'),'#182238')
  assert.equal(values.get('--hs-table-rule'),'#6552a3')
  assert.deepEqual(commands,[['apputils:change-theme','JupyterLab Dark']])
  events.get('pagehide')()
  assert.ok(!events.has('hscredit-theme-change')&&!events.has('panel'))
})

test('原生右栏展开时刷新目录，仅在窄窗口临时收起文件栏并在关闭时恢复',()=>{
  class Widget {onAfterShow(){} onAfterHide(){}}
  const shell={leftCollapsed:false,collapseLeft(){this.leftCollapsed=true},expandLeft(){this.leftCollapsed=false}}
  let refreshed=0
  for(const innerWidth of [850,1500]){
    const panel=createSidebar(Widget,shell,{innerWidth})
    panel.controls={refresh(){refreshed++}}
    for(const initial of [false,true]){
      shell.leftCollapsed=initial
      panel.onAfterShow()
      assert.equal(shell.leftCollapsed,innerWidth===850||initial)
      panel.onAfterHide()
      assert.equal(shell.leftCollapsed,initial)
    }
  }
  assert.equal(refreshed,4)
})

test('终端单独加载 Maple Mono 等宽字体，保留命令和纯文本表格原文',async()=>{
  const src=new URL('../../hscredit/resources/jupyter/labextensions/hscredit-theme/static/remoteEntry.js',import.meta.url)
  const host=new EventTarget(),window=new EventTarget()
  const family='"Maple Mono", Consolas, "Liberation Mono", AlimamaFangYuanTiVF, monospace'
  const fonts=[]
  host.document={documentElement:{dataset:{theme:'light'}}}
  host.getComputedStyle=()=>({getPropertyValue:k=>k==='--app-font'?'AlimamaFangYuanTiVF, sans-serif':'',fontVariationSettings:'"wght" 600'})
  Object.assign(window,{parent:host,frameElement:{hscredit:{}}})
  let link,fontLoaded,observer
  const font=new Promise(resolve=>{fontLoaded=resolve})
  const document={
    documentElement:{dataset:{},style:{setProperty(){}}},
    body:{dataset:{jpThemeName:'JupyterLab Light'}},currentScript:{src:src.href},
    head:{appendChild(el){link=el}},getElementById:()=>null,querySelectorAll:()=>[],
    createElement:()=>({style:{}}),fonts:{load(name){fonts.push(name);return name.includes('Maple Mono')?font:Promise.resolve()}}
  }
  class MutationObserver{
    constructor(cb){observer=cb}
    observe(){}
    disconnect(){observer=null}
  }
  const signal=()=>({connect(cb){this.fn=cb},disconnect(cb){assert.equal(this.fn,cb);this.fn=null}})
  const terminal=()=>({content:{
    fontFamily:'monospace',getOption(key){return this[key]},
    setOption(key,value){assert.equal(key,'fontFamily');this[key]=value}
  }})
  const first=terminal(),second=terminal()
  const tracker={widgetAdded:signal(),forEach:fn=>[first,second].forEach(fn)}
  const settings={changed:signal()}
  const services={ITerminalTracker:tracker,ISettingRegistry:{load:async()=>settings}}
  const shared=key=>({current:{loaded:true,get:async()=>()=>({[key]:key})}})
  const app={restored:Promise.resolve(),resolveOptionalService:async token=>services[token]}
  runInNewContext(readFileSync(src,'utf8'),{URL,window,document,MutationObserver,AbortController})
  const container=window._JUPYTERLAB['hscredit-theme']
  container.init({'@jupyterlab/terminal':shared('ITerminalTracker'),'@jupyterlab/settingregistry':shared('ISettingRegistry')})
  const plugin=(await container.get('./extension'))()
  let finish
  second.content.ready=new Promise(resolve=>{finish=resolve})
  plugin.activate(app)
  const loading=link.onload()
  await new Promise(resolve=>setImmediate(resolve))
  assert.deepEqual(fonts,['600 13px AlimamaFangYuanTiVF','400 13px "Maple Mono"'])
  assert.equal(first.content.fontFamily,'monospace')
  fontLoaded()
  await loading
  assert.equal(first.content.fontFamily,family)
  assert.equal(second.content.fontFamily,'monospace')
  finish()
  const third=terminal()
  tracker.widgetAdded.fn(tracker,third)
  first.content.fontFamily='monospace'
  settings.changed.fn()
  await new Promise(resolve=>setImmediate(resolve))
  for(const widget of [first,second,third])assert.equal(widget.content.fontFamily,family)
  const text='Package  Version\n-------- -------\nii       1.0\nWW       2.3\n\n说明\n'
  const pre={tagName:'PRE',textContent:text,matches:()=>true,replaceChildren(...nodes){this.nodes=nodes}}
  observer([{target:pre}])
  assert.equal(pre.nodes.map(n=>n.textContent??n).join(''),text)
  assert.deepEqual(pre.nodes.filter(n=>n.style).map(n=>n.style.minWidth),Array(4).fill('9ch'))
  for(const prefix of ['','\n']){
    const split={...pre,nodes:null,textContent:prefix+text.slice(text.indexOf('\n')+1)}
    observer([{target:split}])
    assert.equal(split.nodes.map(n=>n.textContent??n).join(''),split.textContent)
    assert.deepEqual(split.nodes.filter(n=>n.style).map(n=>n.style.minWidth),Array(3).fill('9ch'))
  }
  for(const other of [{...pre,nodes:null,childElementCount:1},{...pre,nodes:null,textContent:'普通输出\n第二行'}]){
    observer([{target:other}])
    assert.equal(other.nodes,null)
  }
  window.dispatchEvent(new Event('pagehide'))
  assert.equal(tracker.widgetAdded.fn,null)
  assert.equal(settings.changed.fn,null)
  assert.equal(observer,null)
})

test('取数代码固定资产标识和版本，不拼入同名数据集名称，图与表分别预览',()=>{
  const id='1234567890abcdef'.repeat(2)
  const row={id,name:'重复名称"\nprint(1)',revision:3,parent_id:'parent'}
  const imports='from hscredit.web import read_dataset\n\n'
  assert.equal(datasetCode(row),imports+'df = read_dataset(\n    "'+id+'",\n    revision=3,\n)\ndf.head()')
  assert.equal(datasetCode({id,kind:'graph'}),imports+'graph = read_dataset(\n    "'+id+'",\n    revision=1,\n)\ngraph.summary()')
  assert.equal(datasetCode(null),'from hscredit.web import list_datasets\n\nlist_datasets()')
  assert.throws(()=>datasetCode({...row,revision:'1)'}),/版本无效/)
})

const table={id:'abcd'.repeat(8),revision:7,columns:[
  {name:'区域',kind:'category'},{name:'金额',kind:'numeric'},{name:'次数',kind:'numeric'},
]}
test('代码片段可切换目录、指定行数和字段、取消版本固定、查看表格与图概况',()=>{
  assert.equal(snippetCode(null,{kind:'list'}),datasetCode(null))
  assert.equal(snippetCode(table),datasetCode(table))
  for(const rows of [1,100]){
    const code=snippetCode(table,{rows,columns:['次数','区域'],pin:false})
    assert.ok(code.endsWith('df = read_dataset(\n    "'+table.id+'",\n    columns=["次数", "区域"],\n)\ndf.head('+rows+')'))
  }
  assert.ok(snippetCode(table,{kind:'summary',columns:['金额']}).endsWith(
    'revision=7,\n    columns=["金额"],\n)\ndf.describe(include="all").T'))
  assert.ok(snippetCode({...table,kind:'graph'},{kind:'graph',pin:false,columns:['区域']}).endsWith(
    'graph = read_dataset(\n    "'+table.id+'",\n)\ngraph.summary()'))
})

test('分组汇总仅读取两个所需字段，固定缺失分组口径并保留六种聚合方式',()=>{
  for(const agg of ['sum','mean','count','nunique','min','max']){
    const code=snippetCode(table,{kind:'group',group:'区域',value:'金额',columns:['次数'],agg})
    assert.ok(code.endsWith('revision=7,\n    columns=["区域", "金额"],\n)\n'+
      '(\n    df.groupby("区域", dropna=False)\n    ["金额"].agg("'+agg+'")\n    .reset_index()\n)'))
  }
  assert.ok(snippetCode(table,{kind:'group',group:'次数',value:'区域',agg:'nunique'}).includes('.agg("nunique")'))
})

test('代码中的字段和标识安全转义，拒绝无效版本、行数、字段、聚合方法和不匹配的类型',()=>{
  const field='地区"])\nprint("意外")\\'
  const code=snippetCode({id:field},{kind:'group',group:field,value:'金额'})
  assert.equal(code.split('\n').length,12)
  assert.equal(code.split(JSON.stringify(field)).length,4)
  assert.throws(()=>snippetCode(null),/数据集/)
  for(const rows of [0,101,1.5,NaN,'5)\nprint(1)'])assert.throws(()=>snippetCode(table,{rows}),/行数/)
  for(const columns of [['丢失'],['次数','次数'],[{}],'区域'])assert.throws(()=>snippetCode(table,{columns}),/字段/)
  for(const params of [
    {kind:'graph'},{kind:'other'},{pin:'false'},{kind:'group',value:'金额'},
    {kind:'group',group:'金额',value:'金额'},{kind:'group',group:'次数',value:'区域',agg:'mean'},
    {kind:'group',group:'区域',value:'金额',agg:'sum()'},
  ])assert.throws(()=>snippetCode(table,params))
  assert.throws(()=>snippetCode({...table,kind:'graph'},{kind:'summary'}),/类型/)
})

test('开发代理转发 JupyterLab HTTP 和内核 WebSocket 请求，保留平台 Host',()=>{
  const proxy=vite.server.proxy
  assert.equal(proxy['/jupyter/'].target,proxy['/api'].target)
  assert.equal(proxy['/jupyter/'].changeOrigin,false)
  assert.equal(proxy['/jupyter/'].ws,true)
})

function labDocument(){
  const nodes=new Map([['jupyter-config-data',{}]])
  const doc={
    body:{dataset:{}},nodes,dialog:null,
    getElementById:id=>nodes.get(id),
    querySelector:selector=>selector.includes('.jp-Dialog')?doc.dialog:null,
    defaultView:{MutationObserver:class{
      constructor(callback){doc.sync=callback}
      observe(target,options){
        assert.equal(target,doc.body)
        assert.equal(options.childList,true)
        assert.ok(!options.subtree)
      }
      disconnect(){doc.sync=null}
    }},
  }
  return doc
}

test('使用平台会话打开同源 JupyterLab，拒绝重定向或令牌链接，允许手动重试',async t=>{
  const responses=['https://example.org/', '//example.org/', '/jupyter/lab?token=secret', '/jupyter/lab']
  const session=useJupyterSession(async (path,{method})=>{
    assert.equal(path,'/jupyter/session')
    assert.equal(method,'POST')
    return {url:responses.shift()}
  })
  t.after(session.reset)
  for(let i=0;i<3;i++){
    await session.connect()
    assert.equal(session.url.value,'')
    assert.match(session.error.value,/地址无效/)
  }
  await session.connect()
  assert.equal(session.url.value,'/jupyter/lab')
  assert.equal(session.error.value,'')
  assert.equal(session.loaded.value,false)
  const doc=labDocument()
  doc.body.dataset.jpThemeName='JupyterLab Dark'
  doc.nodes.set('jp-main-dock-panel',{})
  session.frameLoaded({target:{contentDocument:doc}})
  assert.equal(session.loaded.value,true)
  assert.equal(session.loading.value,false)
})

test('Lab 3 和 4 的启动顺序均连续显示品牌动画，恢复对话框可操作，重载和退出时释放监听',async t=>{
  t.mock.timers.enable({apis:['setTimeout']})
  const session=useJupyterSession(async()=>({url:'/jupyter/lab'}))
  t.after(session.reset)
  await session.connect()
  let previous
  for(const shellFirst of [true,false]){
    const doc=labDocument()
    const galaxy={style:{}}
    const splash={querySelector:selector=>selector==='#galaxy'?galaxy:null}
    session.frameLoaded({target:{contentDocument:doc}})
    if(previous)assert.equal(previous.sync,null)
    previous=doc
    assert.equal(session.loading.value,true)
    if(shellFirst)doc.nodes.set('jp-main-dock-panel',{})
    else doc.nodes.set('jupyterlab-splash',splash)
    doc.sync()
    assert.equal(session.loading.value,true)
    doc.nodes.set('jp-main-dock-panel',{})
    doc.nodes.set('jupyterlab-splash',splash)
    doc.body.dataset.jpThemeName='JupyterLab Light'
    doc.sync()
    assert.equal(session.loading.value,true)
    assert.equal(galaxy.style.display,'none')
    doc.dialog={}
    doc.sync()
    assert.equal(session.loading.value,false)
    doc.dialog=null
    doc.sync()
    assert.equal(session.loading.value,true)
    doc.nodes.delete('jupyterlab-splash')
    doc.sync()
    assert.equal(session.loading.value,false)
    t.mock.timers.tick(60000)
    assert.equal(session.error.value,'')
    doc.nodes.set('jupyterlab-splash',splash)
    doc.sync()
    assert.equal(session.loading.value,true)
  }
  session.reset()
  assert.equal(previous.sync,null)
})

test('仅收到文档而工作区未能启动时结束等待并允许重试',async t=>{
  t.mock.timers.enable({apis:['setTimeout']})
  const session=useJupyterSession(async()=>({url:'/jupyter/lab'}))
  t.after(session.reset)
  await session.connect()
  const doc=labDocument()
  session.frameLoaded({target:{contentDocument:doc}})
  t.mock.timers.tick(60000)
  assert.match(session.error.value,/超时/)
  assert.equal(doc.sync,null)
  await session.connect()
  assert.equal(session.loading.value,true)
  assert.equal(session.error.value,'')
})

test('后端错误和 iframe 错误页均可恢复，迟到的会话响应不会覆盖新状态',async t=>{
  let finish
  const responses=[new Promise(resolve=>{finish=resolve}),Error('仅限本机访问'),{url:'/jupyter/lab'}]
  const session=useJupyterSession(async ()=>{
    const response=responses.shift()
    if(response instanceof Error)throw response
    return response
  })
  t.after(session.reset)
  const stale=session.connect()
  await session.connect()
  finish({url:'/jupyter/lab'})
  await stale
  assert.equal(session.url.value,'')
  assert.equal(session.error.value,'仅限本机访问')
  await session.connect()
  session.frameLoaded({target:{contentDocument:{getElementById:()=>null}}})
  assert.equal(session.loaded.value,false)
  assert.equal(session.url.value,'')
  assert.match(session.error.value,/未能载入/)
})

test('等待 iframe 超时后显示重试提示',async t=>{
  t.mock.timers.enable({apis:['setTimeout']})
  const session=useJupyterSession(async ()=>({url:'/jupyter/lab'}))
  await session.connect()
  t.mock.timers.tick(60000)
  assert.equal(session.url.value,'')
  assert.match(session.error.value,/超时/)
})
