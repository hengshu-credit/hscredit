import test from 'node:test'
import assert from 'node:assert/strict'

test('列表未变时保留数组引用，迟到的完整列表不会覆盖新状态',async t=>{
  const pending=[]
  const original=globalThis.fetch
  globalThis.sessionStorage={getItem:()=>''}
  globalThis.location={hash:''}
  globalThis.fetch=(path,options)=>new Promise(resolve=>pending.push({path,options,resolve}))
  t.after(()=>{
    globalThis.fetch=original
    delete globalThis.sessionStorage
    delete globalThis.location
  })
  const {api}=await import('../src/api.js')
  const first=api('/jobs')
  const reply=(status,version)=>new Response(JSON.stringify([{status}]),{headers:{etag:version}})
  pending[0].resolve(reply('运行中','"v1"'))
  const rows=await first
  const second=api('/jobs')
  assert.equal(pending[1].options.headers['If-None-Match'],'"v1"')
  pending[1].resolve(new Response(null,{status:304}))
  assert.equal(await second,rows)
  const slow=api('/jobs'),latest=api('/jobs')
  pending[3].resolve(reply('成功','"v3"'))
  const current=await latest
  pending[2].resolve(reply('运行中','"v2"'))
  assert.equal(await slow,current)
  assert.equal(current[0].status,'成功')
  const create=api('/jobs',{method:'POST',body:'{}'})
  assert.equal(pending[4].options.headers['If-None-Match'],undefined)
  pending[4].resolve(reply('排队中','"v4"'))
  await create
})
