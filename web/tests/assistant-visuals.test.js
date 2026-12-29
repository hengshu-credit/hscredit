import assert from 'node:assert/strict'
import test from 'node:test'

const png='data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='
const layers={p0:png,p4:png}

function browser(t){
  const entries=new Map()
  const cache={
    async keys(){return [...entries.keys()].map(url=>({url}))},
    async delete(request){return entries.delete(request.url)},
    async put(url,response){entries.set(url,await response.text())},
    async match(url,{ignoreSearch}){
      assert.equal(ignoreSearch,true)
      const item=[...entries].find(([key])=>key.split('?')[0]===url)
      return item&&new Response(item[1])
    },
  }
  const session=new Map()
  for(const [key,value] of Object.entries({
    location:{origin:'http://127.0.0.1:5173'},
    sessionStorage:{getItem:name=>session.get(name)},
    caches:{open:async()=>cache},
  })){
    const previous=Object.getOwnPropertyDescriptor(globalThis,key)
    Object.defineProperty(globalThis,key,{configurable:true,value})
    t.after(()=>{if(previous)Object.defineProperty(globalThis,key,previous);else delete globalThis[key]})
  }
  return {entries,cache,session}
}

test('仅保存本地 PNG 图层，刷新可读取，切换平台令牌后不可读取',async t=>{
  const {entries,session}=browser(t)
  session.set('hscredit-token','平台令牌甲')
  const {saveVisuals,readVisuals}=await import('../src/assistant-visuals.js?new')
  const image={...layers}
  const key=saveVisuals(image)
  assert.match(key,/^[a-f0-9-]{36}$/)
  image.p0='修改原对象'
  assert.deepEqual(await readVisuals(key),layers)
  session.set('hscredit-token','平台令牌乙')
  assert.equal(await readVisuals(key),null)
  assert.equal(entries.size,1)
  assert.doesNotMatch(JSON.stringify([...entries]),/平台令牌甲|平台令牌乙/)
  session.set('hscredit-token','平台令牌甲')
  const next=await import('../src/assistant-visuals.js?reload')
  assert.deepEqual(await next.readVisuals(key),layers)
  entries.clear()
  assert.deepEqual(await next.readVisuals(key),layers)
})

test('新图层写入前按大小和记录数回收旧图，不读取旧图正文',async t=>{
  const {entries}=browser(t)
  for(let i=0;i<130;i++)entries.set('http://127.0.0.1:5173/'+i+'?size=100','旧图')
  const {saveVisuals,readVisuals}=await import('../src/assistant-visuals.js?limit')
  const key=saveVisuals(layers)
  await readVisuals(crypto.randomUUID())
  assert.equal(entries.size,128)
  assert.match([...entries.keys()][0],/\/3\?size=/)
  entries.set('http://127.0.0.1:5173/fat?size='+64*1024*1024,'大图')
  saveVisuals(layers)
  await readVisuals(crypto.randomUUID())
  assert.equal(entries.size,1)
  assert.deepEqual(await readVisuals(key),layers)
})

test('拒绝外部链接、非法图层、过大的快照和损坏的历史缓存',async t=>{
  const {entries}=browser(t)
  const {saveVisuals,readVisuals}=await import('../src/assistant-visuals.js?invalid')
  for(const value of [null,{},[],{x1:png},{p0:'https://example.com/plot'},{p1:'data:image/svg+xml;base64,test'},
    {p0:png+'A'.repeat(8*1024*1024)}, {p0:png,p1:png+'<script>'}]){
    assert.equal(saveVisuals(value),null)
  }
  assert.equal(await readVisuals('../其他地址'),null)
  const key=saveVisuals(layers)
  await readVisuals(crypto.randomUUID())
  const [url]=entries.keys()
  entries.set(url,'{"p1":"https://example.com"}')
  const next=await import('../src/assistant-visuals.js?invalid-reload')
  assert.equal(await next.readVisuals(key),null)
  entries.set(url,'损坏')
  assert.equal(await next.readVisuals(key),null)
})

test('本地存储不可用时仍能通过有限内存预览',async t=>{
  const {cache}=browser(t)
  cache.put=async()=>{throw Error('配额不足')}
  const {saveVisuals,readVisuals}=await import('../src/assistant-visuals.js?fallback')
  const keys=Array.from({length:25},()=>saveVisuals(layers))
  assert.equal(await readVisuals(keys[0]),null)
  assert.deepEqual(await readVisuals(keys[1]),layers)
  assert.deepEqual(await readVisuals(keys.at(-1)),layers)
})
