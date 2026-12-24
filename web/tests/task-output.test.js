import test from 'node:test'
import assert from 'node:assert/strict'
import {appendOutput, followOutput} from '../src/task-output.js'

const tick = () => new Promise(resolve=>setImmediate(resolve))

test('按字节游标和预览版本续读，后台暂停，完成后停止请求', async t=>{
  const page = globalThis.document = new EventTarget()
  const controller = new AbortController()
  t.after(()=>{controller.abort();delete globalThis.document})
  const calls = [], states = [], errors = []
  const request = path=>new Promise((resolve,reject)=>calls.push({path,resolve,reject}))
  const refresh = ()=>page.dispatchEvent(new Event('visibilitychange'))
  let text = ''
  followOutput('one', request, controller.signal, (state, output)=>{
    text = appendOutput(text,output)
    states.push(state)
  }, error=>errors.push(error))
  assert.equal(calls[0].path, '/jobs/one/progress?offset=0&preview_version=')
  refresh()
  assert.equal(calls.length,1)
  calls[0].resolve({status:'运行中',output:{offset:6,text:'完成',preview_version:'1234567890123456789'}})
  await tick()
  page.hidden=true
  refresh()
  assert.equal(calls.length,1)
  page.hidden=false
  refresh()
  assert.equal(calls[1].path,'/jobs/one/progress?offset=6&preview_version=1234567890123456789')
  calls[1].reject(new Error('连接中断'))
  await tick()
  assert.equal(errors.at(-1),'连接中断')
  refresh()
  assert.equal(calls[2].path,calls[1].path)
  calls[2].resolve({status:'成功',output:{text:'报告'}})
  await tick()
  refresh()
  assert.equal(calls.length,3)
  assert.deepEqual(states,[{status:'运行中'},{status:'成功'}])
  assert.equal(text,'完成报告')
  assert.equal(errors.at(-1),'')
})

test('切换任务后丢弃迟到的输出，长日志只保留末段', async t=>{
  globalThis.document=new EventTarget()
  t.after(()=>{delete globalThis.document})
  const controller=new AbortController()
  const updates=[]
  followOutput('old', async()=>({status:'运行中',output:{text:'旧任务'}}), controller.signal, (...args)=>updates.push(args), error=>updates.push(error))
  controller.abort()
  await tick()
  assert.deepEqual(updates,[])
  const text=appendOutput('旧内容',{reset:true,text:'\x1b[32m最新\x1b[0m\r\n'})
  assert.ok(!text.includes('旧内容') && text.endsWith('最新\n'))
  const long=appendOutput(text,{text:'新'.repeat(100000)})
  assert.ok(long.length<33000 && long.endsWith('新'))
})
