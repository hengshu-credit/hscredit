import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import test from 'node:test'
import {runInNewContext} from 'node:vm'

const source = readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js', import.meta.url), 'utf8')
function fixture(call) {
  let dispose, reconnects = 0
  const rpc = {call}
  const ctx = {
    slots: {inject() {}}, inject() {},
    connection: {rpc, reconnect() { reconnects++ }, state: {getSnapshot: () => 'connected'}},
    effect(fn, name) { if (name === 'hscredit: terminal discovery') dispose = fn() },
  }
  const window = {parent: {}, __ModuleLoader__: {load: plugin => plugin.factory(() => ({})).apply(ctx)}}
  runInNewContext(source, {window, document: {referrer:''}, URL, setTimeout, clearTimeout})
  return {rpc, dispose: () => dispose(), reconnects: () => reconnects}
}

test('原生菜单及新标签页查询 Shell 遇到临时断线后恢复，保持请求参数并释放监听', async () => {
  const calls = []
  const original = async (...args) => {
    calls.push(args)
    if (calls.length === 1) throw new TypeError('Failed to fetch')
    return {ok:true,value:[{name:'pwsh.exe'}]}
  }
  const {rpc,dispose,reconnects} = fixture(original)
  const args = ['/api', 'terminal/shells', {args:{agentId:'当前会话'}}, new AbortController().signal]
  assert.equal((await rpc.call(...args)).value[0].name, 'pwsh.exe')
  assert.deepEqual(calls, [args,args])
  assert.equal(reconnects(),0)
  dispose()
  assert.equal(rpc.call,original)
})

test('持续断线时只重试一次并启动原生重连，关闭菜单和有副作用的操作不重试', async () => {
  const calls=[]
  const {rpc,dispose,reconnects}=fixture(async (_,endpoint) => {
    calls.push(endpoint)
    throw new TypeError('Failed to fetch')
  })
  for(const endpoint of ['session/prompt','terminal/create','terminal/close']){
    await assert.rejects(rpc.call('/api',endpoint,{}),/Failed to fetch/)
  }
  const controller = new AbortController()
  const pending = rpc.call('/api','terminal/shells',{},controller.signal)
  controller.abort()
  await assert.rejects(pending)
  assert.equal(reconnects(),0)
  const failure=await rpc.call('/api','terminal/shells',{})
  assert.equal(failure.ok,false)
  assert.equal(failure.error.code,'gateway/internal')
  assert.match(failure.error.message,/连接中断/)
  assert.equal(reconnects(),1)
  assert.deepEqual(calls,['session/prompt','terminal/create','terminal/close','terminal/shells','terminal/shells','terminal/shells'])
  dispose()
})

test('保留服务端响应的错误，不用重连掩盖配置问题', async () => {
  const failure={ok:false,error:{message:'未找到可执行文件'}}
  const {rpc,reconnects,dispose}=fixture(async () => failure)
  assert.equal(await rpc.call('/api','terminal/shells',{}),failure)
  assert.equal(reconnects(),0)
  dispose()
})
