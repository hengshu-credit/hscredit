import assert from 'node:assert/strict'
import test from 'node:test'
import {setImmediate as settle} from 'node:timers/promises'
import {apply} from '../../hscredit/resources/assistant/profile-sessions.mjs'

const obsolete=['hs-explain','hs-web','hs-python','hs-analysis','hs-flow','dsh-standard']
const native=['standard','chat','ptc','minimal','cordis']

async function host(t,selectedDefault){
  const source='export const agentPresetProjectionDefinition={wire:{view:state=>state}}'
  const registry='data:text/javascript,'+encodeURIComponent(source)+'#'+selectedDefault
  const {agentPresetProjectionDefinition:{wire}}=await import(registry)
  const context={enabled:false},subscriptions={},updates=[],bound=[],agents=[]
  const dispose=[]
  const settings={ns:'agent-preset-registry',value:{selectedDefault},revision:42}
  await apply({
    effect:start=>dispose.push(start()),
    loader:{await:async()=>{}},
    get:name=>name==='hscreditContext'&&context.enabled?{}:undefined,
    on:(name,handler)=>{subscriptions[name]=handler},
    logger:{warn:(_message,detail)=>assert.fail(detail)},
    agentPresets:{
      composedPreset:ctx=>ctx.id,
      recompose:async(ctx,id)=>bound.push([ctx.id,id]),
    },
    agents:{list:()=>agents,turnBoundaryOf:session=>({openTurnStartSeq:session.openTurn})},
    settings:{
      describe:()=>[settings],
      update:async(ns,patch,revision)=>{
        updates.push([ns,patch,revision])
        Object.assign(settings.value,patch)
      },
    },
  },{registry})
  t.after(()=>dispose.forEach(cleanup=>cleanup()))
  await settle()
  return {
    wire,bound,updates,agents,subscriptions,
    async toggle(enabled){
      context.enabled=enabled
      subscriptions['plugin-manager/changed']()
      await settle()
    },
  }
}

test('仅映射退役的六种会话编号，保留未选择、原生及其他插件的模式',async t=>{
  for(const id of [...obsolete,...native,'hs-personal']){
    const {wire,updates,toggle}=await host(t,id)
    for(const enabled of [false,true,false]){
      await toggle(enabled)
      for(const old of obsolete)assert.equal(wire.view(old),'standard')
      for(const value of [...native,'hs-personal',null])assert.equal(wire.view(value),value)
    }
    assert.deepEqual(updates,obsolete.includes(id)?[['agent-preset-registry',{selectedDefault:'standard'},42]]:[])
  }
})

test('插件热切换保留模式并等待运行中的会话结束，不切换子代理或外部预设',async t=>{
  const {agents,bound,toggle,subscriptions}=await host(t,'chat')
  const session=(id,status='idle',origin='user')=>({ctx:{id},status,session:{header:{origin},openTurn:null}})
  const busy=session('chat','running')
  agents.push(...native.map(id=>session(id)),busy,session('third-party'),session('standard','idle','subagent'))
  await toggle(true)
  await toggle(true)
  assert.deepEqual(bound,native.map(id=>[id,id]))
  await toggle(false)
  assert.deepEqual(bound,[...native,...native].map(id=>[id,id]))
  busy.status='idle'
  await subscriptions['agent/status']({agent:busy,status:'idle'})
  await subscriptions['agent/status']({agent:busy,status:'idle'})
  assert.deepEqual(bound,[...native,...native,'chat'].map(id=>[id,id]))
})
