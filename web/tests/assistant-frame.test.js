import assert from 'node:assert/strict'
import test from 'node:test'
import {useAssistantFrame,useAssistantRecovery} from '../src/assistant-frame.js'

function fixture(t){
  t.mock.timers.enable({apis:['setTimeout']})
  const origin='http://127.0.0.1:9010',channel='hscredit-context'
  const sent=[],events=[]
  const source={postMessage(data,target){
    assert.equal(target,origin)
    assert.equal(data.channel,channel)
    if(data.type==='init'){
      assert.equal('hasTools' in data,false)
      assert.equal(data.hasPages&&data.hasFiles&&data.hasMentions,true)
    }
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
  receive('files','原生会话')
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
  receive('files','同一会话')
  post({type:'theme'})
  t.mock.timers.tick(45000)
  assert.equal(loaded.value,true)
  assert.equal(session.value,'')
  assert.equal(events.at(-1),'离线')
  assert.deepEqual(sent,['init','init'])
  receive('available')
  receive('files','同一会话')
  assert.equal(events.at(-1),'离线')
  receive('ready','同一会话')
  reply({type:'directory-result'})
  receive('files','其他会话')
  assert.deepEqual(events.at(-1),['同一会话',true])
  receive('files','同一会话')
  assert.equal(events.at(-1)[0],'files')
  assert.deepEqual(sent,['init','init','init'])
})

test('文件布局只接受当前工作台的合法选项，重连换端口后由平台交还偏好',t=>{
  const storage=new Map(),sent=[]
  globalThis.window={localStorage:{getItem:key=>storage.get(key),setItem:(key,value)=>storage.set(key,value)}}
  t.after(()=>{delete globalThis.window})
  const source={postMessage:data=>sent.push(data)}
  const frame=useAssistantFrame({value:{contentWindow:source}},{theme:()=>({}),ready(){},disconnect(){},message(){}})
  t.after(()=>frame.reset())
  const origin='http://127.0.0.1:9010'
  frame.reset(origin)
  frame.onLoad()
  assert.equal(sent.at(-1).fileView,'columns')
  const receive=(type,fileView,sessionId='当前')=>frame.receive({source,origin,data:{channel:'hscredit-context',type,fileView,sessionId}})
  receive('ready')
  receive('file-view','icons')
  receive('file-view','list','其它')
  receive('file-view','未知')
  frame.reset('http://127.0.0.1:9020')
  frame.onLoad()
  assert.equal(sent.at(-1).fileView,'icons')
  assert.deepEqual([...storage.values()],['icons'])
})

function recoveryFixture(t,locate){
  t.mock.timers.enable({apis:['setTimeout']})
  const posted=[],opened=[]
  const recovery=useAssistantRecovery({
    locate,post:message=>posted.push(message),replace:(target,draft)=>opened.push([target,draft]),
  })
  t.after(recovery.cancel)
  const start=()=>recovery.start('原会话','http://127.0.0.1:9010')
  return {recovery,start,posted,opened}
}

test('服务换端口后才索取最新草稿，拒绝旧回执，接力只发生一次',async t=>{
  const target=new URL('http://127.0.0.1:9020/')
  const {recovery,start,posted,opened}=recoveryFixture(t,async()=>target)
  start()
  start()
  t.mock.timers.tick(1000)
  await Promise.resolve()
  assert.equal(posted.length,1)
  const {type,sessionId,requestId}=posted[0]
  assert.equal(type,'capture-draft')
  assert.equal(sessionId,'原会话')
  assert.ok(requestId)
  const draft={text:'继续分析'},files=[new File(['abc'],'示例.txt')]
  const reply={sessionId,requestId,draft,files}
  recovery.captured({...reply,sessionId:'另一会话'})
  recovery.captured({...reply,requestId:'过期'})
  assert.deepEqual(opened,[])
  recovery.captured(reply)
  recovery.captured(reply)
  assert.deepEqual(opened,[[target,{previous:sessionId,draft,files}]])
})

test('同端口交回原生重连，切换会话或网络恢复后取消旧查询和延迟重试',async t=>{
  const pending=[]
  const {recovery,start,posted,opened}=recoveryFixture(t,signal=>new Promise(resolve=>pending.push({signal,resolve})))
  start()
  t.mock.timers.tick(1000)
  pending[0].resolve(new URL('http://127.0.0.1:9010/'))
  await Promise.resolve()
  assert.deepEqual(posted,[])
  t.mock.timers.tick(5000)
  recovery.cancel()
  assert.ok(pending[1].signal.aborted)
  pending[1].resolve(new URL('http://127.0.0.1:9020/'))
  await Promise.resolve()
  t.mock.timers.tick(60000)
  assert.deepEqual([posted,opened,pending.length],[[],[],2])
})

test('平台重启期间有限重试，保留旧页面，允许手动重新查询',async t=>{
  let attempts=0
  const {recovery,start,posted,opened}=recoveryFixture(t,async()=>{
    attempts++
    throw Error('服务未就绪')
  })
  start()
  for(let i=0;i<10;i++){
    t.mock.timers.tick(15000)
    await Promise.resolve()
  }
  assert.ok(attempts>1&&attempts<10)
  assert.equal(recovery.stalled.value,true)
  const before=attempts
  start()
  t.mock.timers.tick(1000)
  assert.equal(attempts,before+1)
  assert.deepEqual([posted,opened],[[],[]])
})
