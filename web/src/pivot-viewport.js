// 两个透视接口均按 30 行 × 12 列取数。窗口按绝对行列定位，滚动时只保留附近的单元格。
import {computed,onScopeDispose,ref,shallowReactive,shallowRef,watch} from 'vue'

const ROWS=30, COLS=12, CACHE_LIMIT=48, MAX_PENDING=4

function range(count,offset,size,step,block,buffer){
  offset=Math.max(0,offset)
  const first=Math.max(0,Math.min(count-1,Math.floor(offset/step))-buffer)
  const last=Math.min(count,Math.ceil((offset+size)/step)+buffer)
  return {
    start:Math.floor(first/block)*block,
    end:Math.min(count,Math.ceil(last/block)*block),
  }
}

export function pivotWindow(meta,view){
  const rows=range(meta.row_count,view.top,view.height,view.rowHeight,ROWS,5)
  const cols=range(meta.column_count,view.left,view.width,view.cellWidth,COLS,2)
  const blocks=[]
  for(let r=rows.start;r<rows.end;r+=ROWS){
    for(let c=cols.start;c<cols.end;c+=COLS)blocks.push({r,c,key:r+':'+c})
  }
  return {rows,cols,blocks}
}

// 共享同一行或列的块包含相同的表头和全量合计。未到达的格子用 undefined 占位，区别于空值和零。
export function joinPivot({rows,cols},blocks){
  const height=rows.end-rows.start,width=cols.end-cols.start
  const row_keys=Array(height),column_keys=Array(width),row_totals=Array(height),column_totals=Array(width)
  const values=Array.from({length:height},()=>Array(width))
  for(const {r,c,data} of blocks){
    const i=r-rows.start,j=c-cols.start
    const inRows=i>=0&&i<height, inCols=j>=0&&j<width
    if(inRows&&!row_keys[i]){
      row_keys.splice(i,data.row_keys.length,...data.row_keys)
      row_totals.splice(i,data.row_totals.length,...data.row_totals)
    }
    if(inCols&&!column_keys[j]){
      column_keys.splice(j,data.column_keys.length,...data.column_keys)
      column_totals.splice(j,data.column_totals.length,...data.column_totals)
    }
    if(inRows&&inCols)data.values.forEach((row,k)=>values[i+k].splice(j,row.length,...row))
  }
  return {row_keys,column_keys,row_totals,column_totals,values}
}

// 先拼接相邻块再合并层级。窗口从组内开始时，第一项仍显示所属的组名。
export function pivotSpan(keys,i,level){
  if(!keys[i])return 1
  const prefix=keys[i].slice(0,level+1)
  const same=j=>keys[j]&&prefix.every((v,n)=>v===keys[j][n])
  if(same(i-1))return 0
  let end=i+1
  while(same(end))end++
  return end-i
}

export function usePivotViewport(request,view,api){
  const meta=shallowRef(null),error=ref('')
  const cache=shallowReactive(new Map()),pending=new Map()
  let queue=[]
  const visible=computed(previous=>{
    if(!meta.value?.samples)return null
    const next=pivotWindow(meta.value,view.value)
    if(previous && previous.rows.start===next.rows.start && previous.rows.end===next.rows.end &&
      previous.cols.start===next.cols.start && previous.cols.end===next.cols.end)return previous
    return next
  })
  const grid=computed(()=>visible.value&&joinPivot(visible.value,cache.values()))
  const busy=computed(()=>{
    if(!request.value||error.value)return false
    if(!meta.value)return true
    return visible.value?.blocks.some(b=>!cache.has(b.key))??false
  })
  const first={r:0,c:0,key:'0:0'}

  async function load({r,c,key}){
    if(cache.has(key)||pending.has(key))return
    const {path,preview,spec}=request.value
    const pivot={...spec,page:r/ROWS+1,column_page:c/COLS+1}
    const controller=new AbortController()
    pending.set(key,controller)
    try{
      const body=JSON.stringify(preview?{...preview,pivot}:pivot)
      const data=await api(path,{method:'POST',body,signal:controller.signal})
      if(controller.signal.aborted)return
      cache.set(key,{r,c,data})
      if(!meta.value){
        const {samples,total,row_count,column_count}=data
        meta.value={samples,total,row_count,column_count}
      }
      const keep=Math.max(CACHE_LIMIT,visible.value?.blocks.length||0)
      while(cache.size>keep)cache.delete(cache.keys().next().value)
    }catch(e){
      if(!controller.signal.aborted)error.value=e.message
    }finally{
      if(!controller.signal.aborted){
        pending.delete(key)
        drain()
      }
    }
  }

  // 每次取数都需要在原样本上聚合。限制并发，快速滚动时优先处理最终停留的区域。
  function drain(){
    while(queue.length&&pending.size<MAX_PENDING)load(queue.shift())
  }
  function cancelOutside(keys){
    queue=[]
    for(const [key,controller] of pending){
      if(keys.has(key))continue
      controller.abort()
      pending.delete(key)
    }
  }
  function retry(){
    error.value=''
    queue=[...(visible.value?.blocks||[first])]
    drain()
  }
  watch(request,current=>{
    cancelOutside(new Set())
    cache.clear()
    meta.value=null
    error.value=''
    if(current)load(first)
  },{immediate:true})
  watch(visible,(area,_,cleanup)=>{
    if(!area)return
    error.value=''
    cancelOutside(new Set(area.blocks.map(b=>b.key)))
    // 复用最近看过的块。拖动滚动条跳转时，跳过快速经过的中间区域。
    for(const {key} of area.blocks){
      const hit=cache.get(key)
      if(hit){cache.delete(key);cache.set(key,hit)}
    }
    if(area.blocks.every(({key})=>cache.has(key)||pending.has(key)))return
    const jump=area.blocks.every(({key})=>!cache.has(key))
    const timer=setTimeout(()=>{
      queue=area.blocks.filter(({key})=>!cache.has(key)&&!pending.has(key))
      drain()
    },jump?90:25)
    cleanup(()=>clearTimeout(timer))
  })
  onScopeDispose(()=>cancelOutside(new Set()))
  return {meta,visible,grid,busy,error,retry}
}
