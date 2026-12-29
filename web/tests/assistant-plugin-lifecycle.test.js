import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {test} from 'node:test'
import {runInNewContext} from 'node:vm'

const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')
const channel='hscredit-context',origin='http://127.0.0.1:8765'

function harness(referrer=''){
  const sent=[],listeners=new Map(),styles=new Set(),observers=new Set(),slots=new Map(),effects=[]
  const parent={postMessage:(data,target)=>sent.push([{...data},target])}
  const react={
    useEffect:callback=>effects.push(callback),useState:value=>[value,()=>{}],useRef:()=>({current:{closest:()=>null}}),
    createElement:(tag,props,...children)=>({tag,props,children}),
  }
  let plugin,theme,mentions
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
      sessions:{binding:()=>({ctx})},conversation:{input:{for:()=>({state:{getSnapshot:()=>({phase:'plain'})}})}},
    }
    plugin.apply(ctx)
    return ()=>cleanup.reverse().forEach(dispose=>dispose())
  }
  function dispatch(name,data){for(const callback of [...listeners.get(name)||[]])callback(data)}
  function init(from=origin,source=parent){
    dispatch('message',{source,origin:from,data:{channel,type:'init',hasFiles:true,hasMentions:true,hasTools:true,
      theme:{dark:true,vars:{page:'black',text:'white'}}}})
  }
  function mount(){
    for(const name of ['sidebar.brand.mark','sidebar.brand.name','conversation.hero.brand.mark']){
      assert.equal(slots.has(name),false,'保留 DeepSeek Harness 原生标识：'+name)
    }
    const view=slots.get('conversation.input.left')({sessionId:'当前',inputActions:{}})
    assert.ok(view.children.some(node=>node.props?.['aria-label']==='衡枢工具'))
    const cleanup=effects.splice(0).map(effect=>effect())
    return ()=>cleanup.forEach(dispose=>dispose?.())
  }
  function idle(){
    for(const group of [styles,observers,slots,...listeners.values()])assert.equal(group.size,0)
    assert.equal(mentions,null)
    assert.equal(theme,null)
    assert.equal(root.dataset.hsTheme,undefined)
    assert.deepEqual([...vars],[['--hs-page','white']])
  }
  return {sent,vars,style,body,enable,init,mount,dispatch,idle,styles,observers,
    change:colorScheme=>theme({active:{colorScheme}}),
    query:()=>mentions.candidates({sessionId:'当前'},{query:'订单',signal:new AbortController().signal})}
}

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
