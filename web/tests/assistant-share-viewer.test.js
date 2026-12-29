import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {test} from 'node:test'
import {runInNewContext} from 'node:vm'
import {nativeShareEvents} from '../../hscredit/resources/assistant/shared-events.mjs'

const viewer = readFileSync(new URL('../../hscredit/resources/assistant/viewer.mjs', import.meta.url), 'utf8')

function start() {
  let init, booted = 0
  const location = new URL('https://share.example.org/share/viewer/index.html')
  const parent = {postMessage(value, origin, [port]) {
    assert.equal(value, 'hscredit:share-viewer')
    assert.equal(origin, location.origin)
    init = port
  }}
  const window = {parent, __DSH_BOOT_READY__:{resolve() { booted++ }}}
  class Channel {
    port1 = {}
    port2 = {postMessage:data => this.port1.onmessage({data})}
  }
  runInNewContext(viewer, {window, location, MessageChannel:Channel})
  assert.equal(booted, 0)
  assert.equal(window.__DSH_TRANSPORT__, undefined)
  const events = nativeShareEvents([{kind:'answer', title:'回答', text:'分享的回答'}], 'shared-session')
  init.postMessage({title:'样本分析', events})
  init.postMessage({title:'另一会话', events:[{time:1234}]})
  assert.equal(booted, 1)
  return {window, rpc:window.__DSH_TRANSPORT__.rpc, events}
}

test('DSH 只收到当前会话的已发布事件，访客偏好不会写回或跨窗口继承', async () => {
  const {window, rpc, events} = start()
  assert.equal(window.__DSH_REMOTE_ACCESS__.owner, false)
  window.localStorage.setItem('draft', '草稿')
  assert.equal(start().window.localStorage.getItem('draft'), null)
  const {value:{items}} = await rpc.call([], 'session/list')
  assert.equal(items.length, 1)
  assert.equal(items[0].projections.values.title, '样本分析')
  assert.equal(items[0].running, false)
  const ctrl = new AbortController()
  const stream = rpc.open([], 'session/follow', {}, ctrl.signal)
  const {value} = await stream.next()
  assert.equal(value.type, 'snapshot')
  assert.equal(value.header.id, items[0].sessionId)
  assert.equal(value.cursor, events.length-1)
  assert.equal(value.hasMore, false)
  assert.deepEqual(Array.from(value.records, record=>record.event), events)
  ctrl.abort()
  assert.equal((await stream.next()).done, true)
})

test('读者不能通过 DSH 调用发送、取消、运行工具、修改设置、读取工作区或恢复实时订阅', async () => {
  const {rpc} = start()
  assert.equal((await rpc.call([], 'settings/describe')).value.writable, false)
  for (const name of ['session/create','session/prompt','session/cancel','session/archive','tool/call',
    'workspace/list','file/read','settings/write','__proto__','constructor']) {
    const response = await rpc.call([], name)
    assert.equal(response.ok, false)
    assert.equal(response.error.code, 'forbidden')
    await assert.rejects(rpc.open([], name, {}, new AbortController().signal).next(), /仅供查看/)
  }
})
