import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {test} from 'node:test'
import {runInNewContext} from 'node:vm'

const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')
const channel='hscredit-context',origin='http://127.0.0.1:8765'

function harness(referrer=''){
  const sent=[],listeners=new Map(),styles=new Set(),observers=new Set(),slots=new Map(),effects=[]
  const parent={postMessage:(data,target)=>sent.push([{...data},target])}
  let composer=null
  const react={
    useEffect:callback=>effects.push(callback),useState:value=>[value,()=>{}],useRef:()=>({current:{closest:()=>composer}}),
    createElement:(tag,props,...children)=>({tag,props,children}),
  }
  let plugin,theme,mentions,connection='connected'
  const subscriptions=new Set(),attachments=new Map()
  const input={
    draftSnapshot:{text:''},attachmentIds:[],phase:'plain',
    state:{getSnapshot:()=>input},
    setDraft(draft){this.draftSnapshot=draft},
    addAttachments(ids){this.attachmentIds=ids;return true},
  }
  const window={
    parent,__ModuleLoader__:{load:entry=>{plugin=entry.factory(()=>react)}},
    addEventListener(name,fn){if(!listeners.has(name))listeners.set(name,new Set());listeners.get(name).add(fn)},
    removeEventListener(name,fn){listeners.get(name)?.delete(fn)},
  }
  const vars=new Map([['--hs-page','white']]),style={
    colorScheme:'light',getPropertyValue:key=>vars.get(key),getPropertyPriority:()=>'',removeProperty:key=>vars.delete(key),
    setProperty:(key,value)=>vars.set(key,value),
  }
  const body={dark:false,hasAttribute(){return this.dark},toggleAttribute(_,value){this.dark=value}}
  const root={dataset:{},style}
  const document={
    referrer,documentElement:root,body,head:{append:node=>styles.add(node)},
    createElement:()=>({remove(){styles.delete(this)}}),querySelector:()=>null,querySelectorAll:()=>[],
  }
  class MutationObserver {
    observe(){observers.add(this)}
    disconnect(){observers.delete(this)}
  }
  runInNewContext(source,{window,document,URL,location:new URL('http://127.0.0.1:9100'),MutationObserver,
    CSS:{supports:()=>true},queueMicrotask,crypto,setTimeout,clearTimeout})
  function enable(){
    const cleanup=[]
    const ctx={
      effect(callback){cleanup.push(callback())},
      on(name,callback){assert.equal(name,'theme/change');theme=callback;return ()=>{theme=null}},
      inject(keys,callback){if(keys.includes('inputTriggers'))callback(ctx)},
      inputTriggers:{registerSource(source){mentions=source;return ()=>{mentions=null}}},
      slots:{
        inject(name,callback){cleanup.push(callback())},
        register({name},component){assert.ok(!slots.has(name),name);slots.set(name,component);return ()=>slots.delete(name)},
      },
      connection:{state:{getSnapshot:()=>connection,subscribe(fn){subscriptions.add(fn);return ()=>subscriptions.delete(fn)}}},
      sessions:{binding:()=>({ctx})},conversation:{
        input:{for:()=>input},
        resolveDraftAttachments:ids=>ids.map(id=>attachments.get(id)),
        createDrafts(id,files){
          assert.equal(id,'当前')
          return files.map((file,i)=>({id:'新'+i,file}))
        },
      },
    }
    plugin.apply(ctx)
    return ()=>cleanup.reverse().forEach(dispose=>dispose())
  }
  function dispatch(name,data){for(const callback of [...listeners.get(name)||[]])callback(data)}
  function init(from=origin,source=parent){
    dispatch('message',{source,origin:from,data:{channel,type:'init',hasFiles:true,hasMentions:true,hasPages:true,
      theme:{dark:true,vars:{page:'black',text:'white'}}}})
  }
  function mount(){
    for(const name of ['sidebar.brand.mark','sidebar.brand.name','conversation.hero.brand.mark']){
      assert.equal(slots.has(name),false,'保留 DeepSeek Harness 原生标识：'+name)
    }
    const view=slots.get('conversation.input.left')({sessionId:'当前',inputActions:{persistDraft(){}}})
    assert.deepEqual(view.children.filter(node=>node.tag==='button').map(node=>node.props['aria-label']),
      ['点选内容','点选内容页面列表','引用页面'])
    assert.ok(slots.has('conversation.hero.options'))
    const cleanup=effects.splice(0).map(effect=>effect())
    return ()=>cleanup.forEach(dispose=>dispose?.())
  }
  function idle(){
    for(const group of [styles,observers,slots,subscriptions,...listeners.values()])assert.equal(group.size,0)
    assert.equal(mentions,null)
    assert.equal(theme,null)
    assert.equal(root.dataset.hsTheme,undefined)
    assert.deepEqual([...vars],[['--hs-page','white']])
  }
  return {sent,vars,style,body,enable,init,mount,dispatch,idle,styles,observers,input,attachments,
    setComposer(node){composer=node},
    connect(value){connection=value;for(const fn of subscriptions)fn()},
    deliver(data){dispatch('message',{source:parent,origin,data:{channel,sessionId:'当前',...data}})},
    change:colorScheme=>theme({active:{colorScheme}}),
    query:()=>mentions.candidates({sessionId:'当前'},{query:'订单',signal:new AbortController().signal})}
}

test('原生连接中断时通知平台，跨端口只交还原会话草稿和待发附件，不自动提交',()=>{
  const h=harness(),disable=h.enable()
  h.init()
  const unmount=h.mount()
  h.sent.length=0
  h.connect('connecting')
  h.connect('disconnected')
  assert.deepEqual(h.sent.splice(0).map(([m])=>m.type),['connection-lost'])
  const draft={text:'保留 /hsexcel',references:[],quotes:[]}
  h.input.draftSnapshot=draft
  h.input.attachmentIds=['甲','乙']
  for(const id of h.input.attachmentIds)h.attachments.set(id,{file:new File([id],'同名.txt')})
  const capture={type:'capture-draft',requestId:'接力'}
  h.deliver({...capture,sessionId:'其他'})
  h.input.phase='sending'
  h.deliver(capture)
  assert.equal(h.sent.length,0)
  h.input.phase='plain'
  h.deliver(capture)
  const [reply,target]=h.sent.pop()
  assert.equal(target,origin)
  assert.equal(reply.type,'draft-captured')
  assert.equal(reply.requestId,'接力')
  assert.equal(reply.draft,draft)
  assert.deepEqual(reply.files.map(file=>file.name),['同名.txt','同名.txt'])
  h.connect('connected')
  assert.equal(h.sent.pop()[0].type,'connection-restored')
  h.input.draftSnapshot={text:''}
  h.input.attachmentIds=[]
  h.deliver({...reply,type:'resume',previous:'当前'})
  assert.equal(h.input.draftSnapshot,draft)
  assert.equal(h.input.attachmentIds.join(','),'新0,新1')
  h.input.draftSnapshot={text:'新输入'}
  h.deliver({...reply,type:'resume',previous:'当前'})
  assert.equal(h.input.draftSnapshot.text,'新输入')
  unmount()
  disable()
  h.idle()
})

test('原生插件页反复启停时先保存宿主能力，等待输入区握手，释放旧会话与监听并还原原生主题',async()=>{
  const h=harness()
  for(const scheme of ['dark','light']){
    const disable=h.enable()
    assert.deepEqual(h.sent.splice(0),[[{channel,type:'available'},'*']])
    h.init('https://example.com')
    h.init(origin,{})
    assert.equal(h.styles.size,0)
    h.init()
    h.init('http://127.0.0.1:8766')
    assert.equal(h.sent.length,0)
    assert.equal(h.observers.size,1)
    assert.equal(h.styles.size,1)
    assert.equal(h.vars.get('--hs-page'),'black')
    assert.equal(h.style.colorScheme,'dark')
    const unmount=h.mount()
    h.dispatch('keydown',{ctrlKey:true,key:'j',preventDefault(){},stopPropagation(){}})
    assert.deepEqual(h.sent.splice(0).map(([m])=>m.type),['ready','toggle'])
    const pending=h.query()
    h.change(scheme)
    disable()
    assert.equal((await pending).length,0)
    assert.equal(h.sent.shift()[0].type,'mention-query')
    assert.deepEqual(h.sent.splice(0),[[{channel,type:'disconnected'},origin]])
    unmount()
    h.init()
    h.idle()
    assert.equal(h.style.colorScheme,scheme)
    assert.equal(h.body.dark,scheme==='dark')
  }
})

test('插件仅可向未知父窗口声明可用性，不向未握手的来源发送断开消息',()=>{
  const h=harness()
  h.enable()()
  assert.deepEqual(h.sent,[[{channel,type:'available'},'*']])
  const foreign=harness('https://example.com')
  foreign.enable()()
  assert.deepEqual(foreign.sent,[])
  const known=harness(origin+'/')
  known.enable()()
  assert.deepEqual(known.sent,[[{channel,type:'available'},origin],[{channel,type:'disconnected'},origin]])
})

test('已知离线时只拦截当前输入卡片的发送，恢复或卸载即解除',()=>{
  const h=harness(),disable=h.enable()
  h.init()
  const unmount=h.mount()
  const handlers=new Map()
  h.setComposer({
    addEventListener(type,fn){handlers.set(type,fn)},
    removeEventListener(type,fn){if(handlers.get(type)===fn)handlers.delete(type)},
    toggleAttribute(){},
  })
  function blocked(type,selector,extra={}){
    let prevented=false
    handlers.get(type)?.({type,key:'Enter',target:{closest:query=>query===selector},
      preventDefault(){prevented=true},stopPropagation(){},...extra})
    return prevented
  }
  h.connect('connecting')
  assert.ok(blocked('click','button[aria-busy]'))
  assert.ok(blocked('keydown','[data-composer-input]'))
  assert.ok(!blocked('click','button'))
  assert.ok(!blocked('keydown','[data-composer-input]',{isComposing:true}))
  assert.ok(!blocked('keydown','[data-composer-input]',{shiftKey:true}))
  h.connect('connected')
  assert.equal(handlers.size,0)
  h.connect('connecting')
  unmount()
  assert.equal(handlers.size,0)
  disable()
  h.idle()
})
