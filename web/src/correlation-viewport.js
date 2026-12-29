import {computed} from 'vue'
import {useMatrixBlocks} from './matrix-blocks.js'

// 两轴共用同一个像素步长。轴名、色阶和滚动条不占用热力格的绘图面积。
export function heatmapLayout(rows,columns,{width,height,left,top},labels){
  const margin=labels?labels.rows.width+16:Math.min(132,Math.floor(width*.44))
  const columnHeight=labels?.columns.width??110
  const lineSpace=labels?Math.max(labels.rows.lines,labels.columns.lines)*14+6:0
  const padding=58+columnHeight // 顶边、垂直字段名与底部色阶
  const minSide=Math.max(24,lineSpace),widthLimit=Math.floor((width-margin-12)/columns)
  // 默认高度独立于拖动后的实际视口，恢复时不受上一次格宽影响。
  const defaultSide=Math.max(minSide,Math.min(56,Math.floor(480/rows),widthLimit))
  const side=Math.max(minSide,Math.min(Math.floor((height-padding)/rows),widthLimit))
  function axis(total,space,offset){
    const count=Math.min(total,Math.max(1,Math.floor(space/side)))
    const start=Math.max(0,Math.min(total-count,Math.round(offset/side)))
    return {start,end:start+count,size:count*side,overflow:(total-count)*side}
  }
  const x=axis(columns,width-margin-12,left),y=axis(rows,height-padding,top)
  const reservedHeight=padding+(x.overflow?10:0)
  return {
    x,y,side,labels,
    height:reservedHeight+Math.min(480,rows*defaultSide),
    minHeight:reservedHeight+minSide,
    grid:{left:Math.max(margin,Math.floor((width-x.size)/2)),top:8,width:x.size,height:y.size,containLabel:false},
    track:{width:`calc(100% + ${x.overflow}px)`,height:`calc(100% + ${y.overflow}px)`},
    canvas:{width:width+'px',height:height+'px'},
  }
}

export function correlationTableLayout(rows,columns,{width,height,left,top}){
  const cellWidth=144,headerHeight=34,rowHeight=36
  function axis(total,space,offset,step){
    const start=Math.max(0,Math.min(total-1,Math.floor(offset/step)-1))
    const end=Math.min(total,Math.ceil((offset+space)/step)+1)
    return {start,end,before:start*step,after:(total-end)*step,step}
  }
  const x=axis(columns,width-cellWidth,left,cellWidth),y=axis(rows,height-headerHeight,top,rowHeight)
  return {x,y,span:1+Number(!!x.before)+x.end-x.start+Number(!!x.after),
    style:{width:(columns+1)*cellWidth+'px','--table-row-height':rowHeight+'px','--table-header-height':headerHeight+'px'}}
}

// 接口每轴最多接收 64 个字段。按两轴位置取块，正方形对称矩阵只需计算一侧。
const BLOCK=32
function origin(index){return Math.floor(index/BLOCK)*BLOCK}
function blockAt(r,c,symmetric){
  if(symmetric&&r>c)return {r:c,c:r,key:c+':'+r,transpose:true}
  return {r,c,key:r+':'+c}
}

export function useCorrelationViewport(request,layout,api){
  const visible=computed(previous=>{
    if(!request.value||!layout.value)return null
    const {rows,columns}=request.value,{x,y}=layout.value
    const blocks=new Map()
    for(let r=origin(Math.max(0,y.start-2));r<Math.min(rows.length,y.end+2);r+=BLOCK){
      for(let c=origin(Math.max(0,x.start-2));c<Math.min(columns.length,x.end+2);c+=BLOCK){
        const block=blockAt(r,c,rows===columns)
        blocks.set(block.key,block)
      }
    }
    const keys=[...blocks.keys()].join(',')
    return previous?.keys===keys?previous:{keys,blocks:[...blocks.values()]}
  })
  const {cache,busy,error,retry}=useMatrixBlocks(request,visible,({path,rows,columns},{r,c},signal)=>
    api(path,{method:'POST',signal,body:JSON.stringify({rows:rows.slice(r,r+BLOCK),columns:columns.slice(c,c+BLOCK)})}))
  const matrix=computed(()=>{
    if(!visible.value)return null
    const {rows,columns}=request.value,{x,y}=layout.value
    const rowNames=rows.slice(y.start,y.end),columnNames=columns.slice(x.start,x.end)
    const values=rowNames.map((_,i)=>columnNames.map((_,j)=>{
      const r=y.start+i,c=x.start+j
      const {key,transpose}=blockAt(origin(r),origin(c),rows===columns)
      const block=cache.get(key)?.data.values
      return transpose?block?.[c%BLOCK][r%BLOCK]:block?.[r%BLOCK][c%BLOCK]
    }))
    return {rows:rowNames,columns:columnNames,values}
  })
  return {matrix,busy,error,retry}
}
