import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {test} from 'node:test'
import {runInNewContext} from 'node:vm'

test('原生账号菜单保留登录项，帮助和重启只通知已握手的宿主与当前会话',()=>{
  const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')
  const origin='http://127.0.0.1:8765',channel='hscredit-context',sent=[]
  let effect,component,listener,dispose,refresh
  const parent={postMessage:(data,target)=>sent.push([data.type,data.sessionId,target])}
  const react={
    createElement:()=>null,useEffect:callback=>{effect=callback},useRef:()=>({current:{}}),useState:value=>[value,()=>{}],
  }
  const ctx={
    effect(callback,name){if(name==='hscredit: header controls')dispose=callback()},
    inject(){},
    slots:{
      inject(name,callback){if(name==='conversation.input.left')callback()},
      register(_,render){component=render},
    },
  }
  const host={parent,__ModuleLoader__:{load:plugin=>plugin.factory(()=>react).apply(ctx)},
    addEventListener(name,callback){if(name==='message')listener=callback},removeEventListener(){},
  }
  class MutationObserver {
    constructor(callback){refresh=callback}
    observe(){}
    disconnect(){refresh=null}
  }
  const help=[],rows=[],feedback={dataset:{},parentElement:{}}
  const make=()=>({dataset:{},children:[],append(...children){this.children.push(...children)},
    setAttribute(key,value){this[key]=value},remove(){this.removed=true}})
  const trigger={open:true,getAttribute(){return String(this.open)},click(){this.open=false},focus(){this.focused=true}}
  const menu={querySelector:selector=>selector.includes('paper-plane')?{closest:()=>feedback}:rows[0]}
  const settings={closest:()=>menu,querySelector:()=>null,parentElement:{cloneNode:make,after:row=>rows.push(row)}}
  const corner={querySelector:()=>help[0],prepend:button=>help.unshift(button)}
  const document={referrer:'',createElement:make,body:{},
    querySelector(selector){
      if(selector.includes('header-corner'))return corner
      if(selector.includes('data-signed-out'))return trigger.open?trigger:null
      if(selector.includes('settings-outline'))return {closest:()=>settings}
    },
    querySelectorAll:selector=>selector.includes('hs-feedback')?[feedback]:[...help,...rows],
  }
  runInNewContext(source,{window:host,document,URL,MutationObserver,location:new URL('http://127.0.0.1:9100')})
  refresh()
  assert.equal(help.length,1)
  assert.equal(rows.length,1)
  assert.ok(feedback.disabled&&feedback.parentElement.hidden)
  assert.equal(help[0]['aria-label'],'使用指南与示例')
  const restart=rows[0].children[0]
  assert.equal(restart.role,'menuitem')
  assert.equal(restart.children[1].textContent,'重启')
  help[0].onclick()
  assert.deepEqual(sent,[])
  function mount(sessionId){
    component({sessionId,inputActions:{}})
    return effect()
  }
  const first=mount('原会话')
  listener({source:parent,origin,data:{channel,type:'init'}})
  help[0].onclick()
  first()
  const next=mount('新会话')
  restart.onclick({stopPropagation(){}})
  assert.ok(!trigger.open&&trigger.focused)
  assert.deepEqual(sent,[['ready','原会话',origin],['help','原会话',origin],['ready','新会话',origin],['restart','新会话',origin]])
  next()
  dispose()
  assert.equal(refresh,null)
  assert.ok(help[0].removed&&rows[0].removed)
  assert.ok(!feedback.disabled&&!feedback.parentElement.hidden)
})
