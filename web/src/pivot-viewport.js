// 两个透视接口均按 30 行 × 12 列取数。窗口按绝对行列定位，滚动时只保留附近的单元格。
import {computed,shallowRef,watch} from 'vue'
import {useMatrixBlocks} from './matrix-blocks.js'

const ROWS=30, COLS=12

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
  const meta=shallowRef(null)
  watch(request,()=>{meta.value=null})
  const visible=computed(previous=>{
    if(!meta.value?.samples)return null
    const next=pivotWindow(meta.value,view.value)
    if(previous && previous.rows.start===next.rows.start && previous.rows.end===next.rows.end &&
      previous.cols.start===next.cols.start && previous.cols.end===next.cols.end)return previous
    return next
  })
  // 首块返回样本量和矩阵大小，之后只加载视口附近的数据。
  const first={blocks:[{r:0,c:0,key:'0:0'}]}
  const area=computed(()=>meta.value?visible.value:first)
  const {cache,busy,error,retry}=useMatrixBlocks(request,area,({path,preview,spec},{r,c},signal)=>{
    const pivot={...spec,page:r/ROWS+1,column_page:c/COLS+1}
    const body=JSON.stringify(preview?{...preview,pivot}:pivot)
    return api(path,{method:'POST',body,signal})
  })
  watch(()=>cache.get('0:0'),block=>{
    if(!block||meta.value)return
    const {samples,total,row_count,column_count}=block.data
    meta.value={samples,total,row_count,column_count}
  },{flush:'sync'})
  const grid=computed(()=>visible.value&&joinPivot(visible.value,cache.values()))
  return {meta,visible,grid,busy,error,retry}
}
