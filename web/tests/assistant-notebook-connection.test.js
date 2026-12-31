import test from 'node:test'
import assert from 'node:assert/strict'
import {connectNotebook} from '../src/assistant-notebook.js'

function connection(t,ask,invoke){
  let wire,serial=0
  const sent=[],calls=[],prompts=[]
  const original={location:globalThis.location,WebSocket:globalThis.WebSocket}
  globalThis.location=new URL('http://127.0.0.1:8765/#ai')
  globalThis.WebSocket=class {
    static OPEN=1
    readyState=1
    constructor(url){
      assert.equal(url.href,'ws://127.0.0.1:8765/jupyter/hscredit-assistant')
      wire=this
    }
    send(message){sent.push(message)}
    close(){this.onclose()}
  }
  const close=connectNotebook('当前对话',async request=>{
    calls.push(request.action)
    if(request.action==='run'&&!await request.confirm({code:'print(42)'}))throw Error('已取消运行')
    return invoke?.(request)??{笔记本:request.path}
  },(request,signal)=>{
    prompts.push(request.action)
    return ask(request,signal)
  })
  wire.onopen()
  assert.deepEqual(sent,['当前对话'])
  t.after(()=>{
    close()
    Object.assign(globalThis,original)
  })
  const receive=message=>wire.onmessage({data:JSON.stringify(message)})
  const call=async(action,scope='第一轮',path='样本.ipynb')=>{
    const id=String(++serial)
    await receive({id,scope,arguments:{action,path}})
    return sent.length>1?JSON.parse(sent.at(-1)):null
  }
  return {call,prompts,calls,sent,receive}
}

test('按对话当轮和文件授权，执行使用实际代码且每次确认，删除也须确认',async t=>{
  const {call,prompts,calls}=connection(t,request=>{
    if(request.action==='run')assert.equal(request.code,'print(42)')
    return request.action==='create'?'turn':'once'
  })
  for(const action of ['create','replace','insert','read','run','run','delete','save'])await call(action)
  await call('read','第一轮','另一个.ipynb')
  await call('read','第二轮')
  assert.deepEqual(prompts,['create','run','run','delete','read','read'])
  assert.equal(calls.length,10)
})

test('同名新建失败不能授予覆盖权限，已有文档的读取授权不包括替换或保存',async t=>{
  const {call,prompts,calls}=connection(t,({action})=>action==='replace'?false:action==='save'?'once':'turn',({action})=>{
    if(action==='create')throw Error('文件已存在')
  })
  assert.equal((await call('create')).error,'文件已存在')
  assert.match((await call('replace')).error,/取消/)
  for(const action of ['read','read','insert','save','replace'])await call(action)
  assert.deepEqual(prompts,['create','replace','read','save','replace'])
  assert.deepEqual(calls,['create','read','read','insert','save'])
})

test('停止时关闭等待中的授权，取消的请求不再执行或回复',async t=>{
  const {call,receive,calls,sent}=connection(t,(_,signal)=>new Promise(resolve=>{
    signal.addEventListener('abort',()=>resolve(false),{once:true})
  }))
  const pending=call('insert')
  await receive({cancel:'错误编号'})
  await receive({cancel:'1'})
  await pending
  assert.deepEqual(calls,[])
  assert.deepEqual(sent,['当前对话'])
})
