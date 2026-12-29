import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import test from 'node:test'
import {runInNewContext} from 'node:vm'

const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')

function harness(){
  let provider,listener,current='当前',enabled=true
  const clicked=[],notices=[],updates=[]
  const shares={
    items:[{sessionId:'当前',shareId:'不变'},{sessionId:'目标',shareId:'目标链接'}],
    list:async()=>({ok:true,value:{shares:shares.items}}),
    async updatePermissions(input){updates.push({...input});return {ok:true}},
  }
  const ctx={
    get:name=>name==='remote.liveshareShares'&&enabled?shares:undefined,
    inject(keys,fn){if(keys.includes('contextMenus'))fn(ctx)},
    effect(fn,name){if(name==='hscredit: session actions')fn()},
    slots:{inject(){}},
    contextMenus:{
      register(definition){provider=definition},
      resolve:()=>({source:{getSnapshot:()=>[]},dispose(){}}),
      notify:(message,success)=>notices.push({message,success}),
    },
    uiWorkspace:{openSession(id){current=id}},
  }
  const document={
    referrer:'',body:{},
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
  const window={parent:{},__ModuleLoader__:{load:entry=>entry.factory(()=>({})).apply(ctx)}}
  runInNewContext(source,{window,document,URL,location:new URL('http://127.0.0.1:9100'),CSS:{escape:v=>v},
    MutationObserver,setTimeout,clearTimeout})
  const item=(id,sessionId='目标')=>provider.resolve({sessionId}).find(row=>row.id===id)
  return {item,clicked,notices,updates,shares,disable:()=>{enabled=false},render:()=>listener?.()}
}

test('分享给外部只打开选中会话的原生窗口，重复切换不会误开其它会话或直接发布',()=>{
  const h=harness()
  h.item('share','当前').run()
  h.item('share','放弃').run()
  h.item('share').run()
  h.render()
  h.render()
  assert.deepEqual(h.clicked,['当前','目标'])
  h.disable()
  h.item('share').run()
  assert.match(h.notices.at(-1).message,/LiveShare/)
  assert.equal(h.item('expiry'),undefined)
})

test('通过原生 LiveShare 更新有效期，仅发送目标链接编号和分钟数，不改变权限',async()=>{
  const h=harness()
  const actions=h.item('expiry').children
  for(const action of actions)await action.run()
  assert.deepEqual(h.updates,[60,1440,10080,null].map(ttlMinutes=>({shareId:'目标链接',ttlMinutes})))
  h.shares.items=[]
  await actions[0].run()
  assert.match(h.notices.at(-1).message,/先.*创建/)
  h.shares.items=[{sessionId:'目标'},{sessionIds:['目标']}]
  await actions[0].run()
  assert.match(h.notices.at(-1).message,/多条链接/)
  assert.equal(h.updates.length,4)
})
