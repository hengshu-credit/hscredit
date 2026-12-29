import assert from 'node:assert/strict'
import test from 'node:test'
import {useAssistantFrame} from '../src/assistant-frame.js'

function fixture(t){
  t.mock.timers.enable({apis:['setTimeout']})
  const origin='http://127.0.0.1:9010',channel='hscredit-context'
  const sent=[],events=[]
  const source={postMessage(data,target){
    assert.equal(target,origin)
    assert.equal(data.channel,channel)
    sent.push(data.type)
  }}
  const bridge=useAssistantFrame({value:{contentWindow:source}},{
    theme:()=>({dark:true}),
    ready:(id,first)=>events.push([id,first]),
    disconnect:()=>events.push('离线'),
    message:(data,reply)=>events.push([data.type,reply]),
  })
  bridge.reset(origin)
  t.after(()=>bridge.reset())
  const receive=(type,sessionId,overrides={})=>bridge.receive({source,origin,data:{channel,type,sessionId},...overrides})
  return {...bridge,receive,sent,events}
}

test('原生页面无需插件即可显示，加载后补发握手，未确认的会话不能使用宿主功能',t=>{
  const {loaded,session,onLoad,receive,sent,post,events}=fixture(t)
  assert.equal(loaded.value,false)
  onLoad()
  assert.equal(loaded.value,true)
  assert.deepEqual(sent,['init'])
  receive('tools','原生会话')
  post({type:'quote'})
  t.mock.timers.tick(500)
  assert.deepEqual(sent,['init','init'])
  receive('ready','旧版会话')
  t.mock.timers.tick(45000)
  assert.equal(session.value,'旧版会话')
  assert.deepEqual(events,[['旧版会话',true]])
  assert.equal(sent.length,2)
})

test('插件在 iframe 加载前就绪，加载事件不会清空会话或重复恢复草稿',t=>{
  const {loaded,onLoad,session,receive,sent,events}=fixture(t)
  receive('available',null,{origin:'http://127.0.0.1:9011'})
  receive('available',null,{source:{}})
  receive('available',null,{data:{channel:'其他',type:'available'}})
  receive('ready','未握手')
  assert.deepEqual(sent,[])
  assert.deepEqual(events,[])
  receive('available')
  assert.deepEqual(sent,['init'])
  receive('ready','原会话')
  onLoad()
  receive('ready','原会话')
  receive('disconnected',null,{source:{}})
  receive('disconnected',null,{origin:'http://127.0.0.1:9000'})
  assert.equal(loaded.value,true)
  assert.equal(session.value,'原会话')
  assert.deepEqual(events,[['原会话',true]])
  assert.deepEqual(sent,['init'])
})

test('热切换无需重载页面，卸载后拒收迟到的确认和业务消息，重装不能复用旧的目录回执',t=>{
  const {loaded,onLoad,session,receive,sent,events,post}=fixture(t)
  onLoad()
  receive('available')
  receive('ready','同一会话')
  receive('directory','同一会话')
  const reply=events.at(-1)[1]
  receive('disconnected')
  receive('ready','同一会话')
  receive('tools','同一会话')
  post({type:'theme'})
  t.mock.timers.tick(45000)
  assert.equal(loaded.value,true)
  assert.equal(session.value,'')
  assert.equal(events.at(-1),'离线')
  assert.deepEqual(sent,['init','init'])
  receive('available')
  receive('tools','同一会话')
  assert.equal(events.at(-1),'离线')
  receive('ready','同一会话')
  reply({type:'directory-result'})
  receive('tools','其他会话')
  assert.deepEqual(events.at(-1),['同一会话',true])
  receive('tools','同一会话')
  assert.equal(events.at(-1)[0],'tools')
  assert.deepEqual(sent,['init','init','init'])
})
