// 行数由后端分页限制。横向滚动时仅挂载视口及左右缓冲区中的列。
export const columnWidth=136
export const wideThreshold=24

export function horizontalWindow(count,left,width,step,buffer){
  const first=Math.min(Math.max(0,count-1),Math.max(0,Math.floor(left/step)))
  const start=Math.max(0,first-buffer)
  const end=Math.min(count,Math.max(first+1,Math.ceil((left+width)/step))+buffer)
  return {first,start,end}
}

export function previewWindow(count,left,width){
  const {first,start,end}=horizontalWindow(count,left,width,columnWidth,3)
  // 对齐较大的取数块，避免每滚过一列就发出新请求。
  const from=Math.max(0,Math.floor(first/16)*16-4)
  return {start,end,from,to:Math.min(count,Math.max(from+40,end))}
}

export function previewSlots(columns,window,pinned){
  const slots=[]
  let cursor=0
  function gap(end){
    if(end>cursor)slots.push({key:'gap-'+cursor,width:(end-cursor)*columnWidth})
    cursor=end
  }
  columns.forEach((col,i)=>{
    if((i<window.start||i>=window.end)&&!pinned.has(col.name))return
    gap(i)
    slots.push({key:'field-'+col.name,width:columnWidth,index:i,column:col})
    cursor=i+1
  })
  gap(columns.length)
  return slots
}

