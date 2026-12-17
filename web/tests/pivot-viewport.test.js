import test from 'node:test'
import assert from 'node:assert/strict'
import {effectScope,nextTick,ref} from 'vue'
import {joinPivot,pivotSpan,pivotWindow,usePivotViewport} from '../src/pivot-viewport.js'

const size={row_count:1243,column_count:618,samples:2000,total:12345}
const start={top:0,left:0,width:800,height:400,cellWidth:100,rowHeight:28}
const spec={rows:['区域','城市'],columns:['月份'],aggregation:'rows',buckets:false,group:'甲',target:'标签',population:'bad'}
function block(r,c,meta=size){
  const rows=Array.from({length:Math.min(30,meta.row_count-r)},(_,i)=>r+i)
  const cols=Array.from({length:Math.min(12,meta.column_count-c)},(_,j)=>c+j)
  return {r,c,data:{...meta,row_keys:rows.map(i=>[Math.floor(i/4),i]),column_keys:cols.map(j=>[j]),
    values:rows.map(i=>cols.map(j=>i*1000+j)),row_totals:rows.map(i=>i*11),column_totals:cols.map(j=>j*10)}}
}

test('透视窗口按两个方向预取相邻块，直接拖到远处时跳过中间区块',()=>{
  const keys=v=>pivotWindow(size,{...start,...v}).blocks.map(b=>b.key)
  assert.deepEqual(keys({}),['0:0'])
  assert.deepEqual(keys({top:28*15,left:400}),['0:0','0:12','30:0','30:12'])
  assert.deepEqual(keys({left:100*304,top:28*905,width:500}),['900:300'])
  assert.deepEqual(keys({cellWidth:60,width:2160}),['0:0','0:12','0:24','0:36'])
  const end=pivotWindow(size,{...start,left:61700,top:1242*28})
  assert.deepEqual(end.rows,{start:1230,end:1243})
  assert.deepEqual(end.cols,{start:612,end:618})
  const grid=joinPivot(end,[block(1230,612)])
  assert.deepEqual(grid.row_keys.at(-1),[310,1242])
  assert.deepEqual(grid.column_keys.at(-1),[617])
  assert.equal(grid.values.at(-1).at(-1),1242617)
  assert.equal(grid.row_totals.at(-1),1242*11)
  assert.equal(grid.column_totals.at(-1),6170)
})

test('透视数据乱序拼接保留跨块的多级表头，未加载、空值和零各自独立',()=>{
  const area=pivotWindow(size,{...start,top:28*15,left:400})
  const first=block(0,0)
  first.data.values[0][1]=null
  const grid=joinPivot(area,[block(30,12),first,block(0,12)])
  assert.equal(grid.values[0][0],0)
  assert.equal(grid.values[0][1],null)
  assert.equal(grid.values[30][11],undefined)
  assert.equal(grid.values[30][12],30012)
  assert.equal(grid.row_totals[30],330)
  assert.equal(grid.column_totals[12],120)
  assert.equal(pivotSpan(grid.row_keys,28,0),4)
  assert.equal(pivotSpan(grid.row_keys,30,0),0)
  assert.equal(pivotSpan(grid.row_keys.slice(30),0,0),2)
  assert.equal(pivotSpan([['甲',1],['乙',1]],0,1),1)
})

const flush=async()=>{await nextTick();await new Promise(resolve=>setTimeout(resolve,110))}
function setup(t){
  const request=ref({path:'/datasets/a/explore-preview',preview:{revision:2,features:['区域','城市','月份']},spec})
  const view=ref({...start}),calls=[],scope=effectScope()
  t.after(()=>scope.stop())
  const api=(path,{body,signal})=>new Promise((resolve,reject)=>{
    const payload=JSON.parse(body)
    const {page,column_page}=payload.pivot||payload
    calls.push({path,payload,signal,reject,finish:(meta=size)=>resolve(block((page-1)*30,(column_page-1)*12,meta).data)})
  })
  const state=scope.run(()=>usePivotViewport(request,view,api))
  return {request,view,calls,scope,...state}
}

test('下滑、右拉只取新块，复用相同请求和缓存，预览保留版本与标签',async t=>{
  const {calls,view,grid,busy,meta}=setup(t)
  calls[0].finish()
  await flush()
  assert.equal(calls.length,1)
  view.value.top=28*20
  await flush()
  assert.equal(calls.length,2)
  view.value.left=450
  await flush()
  assert.equal(calls.length,4)
  assert.equal(calls[1].signal.aborted,false)
  assert.deepEqual(calls[3].payload,{revision:2,features:['区域','城市','月份'],pivot:{...spec,page:2,column_page:2}})
  calls[3].finish()
  await nextTick()
  assert.equal(grid.value.values[31][15],31015)
  assert.equal(busy.value,true)
  calls[2].finish();calls[1].finish()
  await nextTick()
  assert.equal(busy.value,false)
  assert.equal(meta.value.total,12345)
  view.value={...start}
  await flush()
  view.value={...start,top:28*20,left:450}
  await flush()
  assert.equal(calls.length,4)
  assert.equal(grid.value.values[32][11],32011)
})

test('远跳取消不再可见的请求，切换任务后旧响应不覆盖新结果，卸载清理请求',async t=>{
  const {request,calls,view,grid,scope,meta}=setup(t)
  calls[0].finish()
  await flush()
  view.value.top=28*305
  await flush()
  view.value.top=28*605
  await flush()
  assert.ok(calls[1].signal.aborted)
  view.value={...start}
  request.value={path:'/jobs/b/pivot',spec:{...spec,aggregation:'mean',value:'金额'}}
  await nextTick()
  assert.ok(calls[2].signal.aborted)
  assert.equal(meta.value,null)
  assert.equal(calls[3].path,'/jobs/b/pivot')
  assert.deepEqual(calls[3].payload,{...request.value.spec,page:1,column_page:1})
  calls[3].finish({...size,total:50})
  calls[2].finish();calls[1].reject(new Error('过时请求'))
  await flush()
  assert.equal(meta.value.total,50)
  assert.equal(grid.value.values[1][1],1001)
  view.value.left=1500
  await flush()
  scope.stop()
  assert.ok(calls.at(-1).signal.aborted)
})

test('区块加载失败可以在原位置重试，空结果不继续请求',async t=>{
  const {calls,view,grid,retry,error,request,busy}=setup(t)
  calls[0].finish()
  await flush()
  view.value.left=450
  await flush()
  calls[1].reject(new Error('读取失败'))
  await nextTick()
  assert.equal(error.value,'读取失败')
  assert.equal(grid.value.values[1][1],1001)
  retry()
  assert.deepEqual(calls[2].payload,calls[1].payload)
  calls[2].finish()
  await nextTick()
  assert.equal(error.value,'')
  assert.equal(grid.value.values[1][13],1013)
  request.value={path:'/jobs/c/pivot',spec}
  await nextTick()
  calls[3].finish({samples:0,total:0,row_count:0,column_count:0})
  await flush()
  assert.equal(calls.length,4)
  assert.equal(busy.value,false)
  assert.equal(grid.value,null)
})

test('连续跨区跳转跳过中间块，大窗口限制并发并补齐剩余数据',async t=>{
  const {calls,view,grid,busy}=setup(t)
  calls[0].finish()
  await flush()
  view.value.top=28*305
  await nextTick()
  view.value={...start,top:28*605,left:100*245,width:3000,height:1100}
  await flush()
  assert.equal(calls.length,5)
  assert.ok(calls.slice(1).every(c=>c.payload.pivot.page>=21))
  for(const call of calls.slice(1))call.finish()
  await nextTick()
  assert.equal(calls.length,9)
  for(const call of calls.slice(5))call.finish()
  await nextTick()
  assert.equal(busy.value,false)
  assert.equal(grid.value.values[59][47],659287)
})
