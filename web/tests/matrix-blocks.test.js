import assert from 'node:assert/strict'
import test from 'node:test'
import {effectScope,nextTick,shallowRef} from 'vue'
import {useMatrixBlocks} from '../src/matrix-blocks.js'

const area=count=>({blocks:Array.from({length:count},(_,c)=>({r:0,c,key:'0:'+c}))})

test('视口就绪后立即取数，更换字段时相同位置的旧响应不能进入新缓存',async t=>{
  const request=shallowRef({rows:['甲']}),visible=shallowRef(null),calls=[]
  const scope=effectScope()
  t.after(()=>scope.stop())
  const {cache,busy,error,retry}=scope.run(()=>useMatrixBlocks(request,visible,
    (spec,block,signal)=>new Promise((resolve,reject)=>calls.push({spec,block,signal,resolve,reject}))))
  assert.equal(calls.length,0)
  assert.equal(busy.value,false)
  visible.value=area(2)
  await nextTick()
  assert.equal(calls.length,2)
  calls[0].resolve('旧值')
  await nextTick()
  request.value={rows:['乙']}
  await nextTick()
  assert.equal(cache.size,0)
  assert.equal(calls[1].signal.aborted,true)
  assert.equal(calls[2].spec,request.value)
  calls[1].resolve('过期响应')
  calls[2].resolve('新值')
  calls[3].reject(new Error('加载失败'))
  await nextTick()
  assert.equal(cache.get('0:0').data,'新值')
  assert.equal(cache.has('0:1'),false)
  assert.equal(error.value,'加载失败')
  retry()
  assert.equal(calls.length,5)
  assert.equal(calls[4].block.key,'0:1')
  assert.equal(busy.value,true)
  visible.value=null
  await nextTick()
  assert.equal(calls[4].signal.aborted,true)
  assert.equal(busy.value,false)
  request.value=null
  visible.value=area(1)
  await nextTick()
  assert.equal(calls.length,5)
  assert.equal(cache.size,0)
})

test('超过缓存上限的大视口保留全部所需块，移至新区域后淘汰旧块',async t=>{
  const scope=effectScope(),visible=shallowRef(area(51))
  t.after(()=>scope.stop())
  const {cache,busy,retry}=scope.run(()=>useMatrixBlocks(shallowRef({}),visible,async(_,block)=>block.key))
  await new Promise(resolve=>setImmediate(resolve))
  assert.equal(cache.size,51)
  assert.equal(busy.value,false)
  visible.value={blocks:[{r:0,c:0,key:'0:0'},{r:1,c:0,key:'1:0'}]}
  await nextTick()
  retry()
  await nextTick()
  assert.equal(cache.size,48)
  assert.equal(cache.has('0:0'),true)
  assert.equal(cache.has('0:1'),false)
  assert.equal(cache.has('1:0'),true)
})
