import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {once} from 'node:events'
import test from 'node:test'
import {runInNewContext} from 'node:vm'
import {lifetimes,liveHistory,shareUrl} from '../src/assistant-shares.js'

const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')

function harness(){
  let provider,listener,current='当前',enabled=true,receive,render
  const clicked=[],notices=[],updates=[],stops=[],sent=[],effects=[]
  const origin='http://localhost:5173'
  const shares={
    items:[{sessionId:'当前',shareId:'不变'},{sessionId:'目标',shareId:'目标链接'}],
    list:async()=>({ok:true,value:{shares:shares.items}}),
    async updatePermissions(input){updates.push({...input});return {ok:true,value:{expiresAt:'2030-02-02T00:00:00Z'}}},
    async stop(input){stops.push({...input});return {ok:true,value:{ok:true}}},
  }
  const ctx={
    get:name=>name==='remote.liveshareShares'&&enabled?shares:undefined,
    inject(keys,fn){if(keys.includes('contextMenus'))fn(ctx)},
    effect(fn,name){if(name==='hscredit: session actions'||name==='hscredit: host lifecycle')fn()},
    slots:{inject(name,fn){if(name==='conversation.input.left')fn()},register(spec,fn){render=fn}},
    contextMenus:{
      register(definition){provider=definition},
      resolve:()=>({source:{getSnapshot:()=>[]},dispose(){}}),
      notify:(message,success)=>notices.push({message,success}),
    },
    uiWorkspace:{openSession(id){current=id}},
    sessions:{binding:()=>null},
  }
  const document={
    referrer:'',body:{},baseURI:'http://localhost:9100/',
    querySelector(selector){
      if(selector!=='[data-hs-share-session="'+current+'"]')return null
      return {closest:()=>({querySelector:name=>{
        assert.match(name,/dsh-experimental-liveshare/)
        return {click:()=>clicked.push(current)}
      }})}
    },
  }
  class MutationObserver{
    constructor(fn){listener=fn}
    observe(){}
    disconnect(){listener=null}
  }
  const parent={postMessage:(message,target)=>{
    if(message.type==='share-preview'){assert.equal(target,origin);sent.push(message)}
  }}
  const react={createElement:()=>null,useEffect:fn=>effects.push(fn),useState:value=>[value,()=>{}],useRef:()=>({current:{closest:()=>null}})}
  const window={parent,__ModuleLoader__:{load:entry=>entry.factory(()=>react).apply(ctx)},
    addEventListener(name,fn){if(name==='message')receive=fn},removeEventListener(){}}
  const fetch=async url=>{
    assert.equal(url.origin+url.pathname,'http://localhost:9100/api/hscredit/share-preview')
    assert.equal(url.searchParams.get('format'),'timeline')
    return Response.json({events:[{kind:'question',title:'提问',text:url.searchParams.get('sessionId')}]})
  }
  runInNewContext(source,{window,document,URL,location:new URL(document.baseURI),CSS:{escape:v=>v},
    fetch,MessageChannel,AbortController,MutationObserver,setTimeout,clearTimeout})
  receive({source:parent,origin,data:{channel:'hscredit-context',type:'init'}})
  render({sessionId:'当前',inputActions:{}})
  effects.forEach(fn=>fn())
  const item=(id,sessionId='目标')=>provider.resolve({sessionId}).find(row=>row.id===id)
  return {item,clicked,notices,updates,shares,stops,sent,disable:()=>{enabled=false},render:()=>listener?.()}
}

test('菜单只传递选中会话的预览，不直接发布。选择原生协作时才切换并打开原生窗口',async()=>{
  const h=harness()
  assert.equal(h.item('expiry'),undefined)
  await h.item('share','当前').run()
  assert.deepEqual(h.clicked,[])
  const native=liveHistory(h.sent[0].livePort)
  const opened=once(h.sent[0].livePort,'close')
  native.open()
  await opened
  native.close()
  await Promise.all([h.item('share','放弃').run(),h.item('share').run()])
  assert.equal(h.sent.length,2)
  assert.equal(h.sent[1].sessionId,'当前')
  assert.equal(h.sent[1].targetSessionId,'目标')
  assert.equal(h.sent[1].events[0].text,'目标')
  const target=liveHistory(h.sent[1].livePort)
  const switched=once(h.sent[1].livePort,'close')
  target.open()
  await switched
  target.close()
  h.render()
  h.render()
  assert.deepEqual(h.clicked,['当前','目标'])
  h.disable()
  await h.item('share').run()
  assert.equal(h.sent.at(-1).livePort,undefined)
  assert.equal(h.sent.at(-1).events[0].text,'目标')
  assert.equal(h.item('expiry'),undefined)
})

test('通过原生 LiveShare 更新有效期，仅发送目标链接编号和分钟数，不改变权限',async()=>{
  const h=harness()
  await h.item('share').run()
  const native=liveHistory(h.sent[0].livePort)
  try{
    assert.equal(h.item('expiry'),undefined)
    await assert.rejects(native.call('expiry','目标链接',60),/刷新/)
    assert.equal((await native.call('list')).length,2)
    for(const {minutes} of lifetimes.filter(option=>option.minutes!==undefined))await native.call('expiry','目标链接',minutes)
    assert.deepEqual(h.updates,[60,1440,10080,null].map(ttlMinutes=>({shareId:'目标链接',ttlMinutes})))
    await assert.rejects(native.call('expiry','目标链接',-1),/无效/)
    h.shares.items=[]
    assert.deepEqual(await native.call('list'),[])
    await assert.rejects(native.call('expiry','目标链接',60),/刷新/)
    h.shares.items=[{sessionId:'目标',shareId:'甲'},{sessionIds:['目标'],shareId:'乙'}]
    const links=await native.call('list')
    assert.deepEqual(links.map(item=>item.id),['甲','乙'])
    assert.equal(h.updates.length,4)
    await native.call('expiry','乙',60)
    assert.deepEqual(h.updates.at(-1),{shareId:'乙',ttlMinutes:60})
    await native.call('stop','甲')
    assert.deepEqual(h.stops,[{shareId:'甲'}])
    await assert.rejects(native.call('stop','甲'),/刷新/)
  }finally{native.close()}
})

test('新链接使用宿主浏览器地址，历史 LiveShare 保留 Relay 原地址，拒绝跨站覆盖和脚本',()=>{
  const url='/share/'+'a'.repeat(43)
  assert.equal(shareUrl({url},'http://localhost:5173/#ai'),'http://localhost:5173/#share/'+url.slice(7))
  assert.equal(shareUrl({url},'https://share.example:8443/work/?x=y#token=secret'),'https://share.example:8443/#share/'+url.slice(7))
  assert.throws(()=>shareUrl({url:'//another.example'+url},'https://share.example'))
  assert.throws(()=>shareUrl({url:'javascript:alert(1)',live:true}))
  assert.equal(shareUrl({url:'https://relay.example/link',live:true},'https://share.example'),'https://relay.example/link')
})
