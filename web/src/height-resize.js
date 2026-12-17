// 高度手柄先区分横向滑动和纵向拖动，确定方向后保持到松手。
export function dragAxis(dx,dy){
  if(Math.max(Math.abs(dx),Math.abs(dy))<4)return null
  return Math.abs(dy)>Math.abs(dx)?'vertical':'horizontal'
}

// 页底缩表时浏览器会自行回卷，只补偿手柄主动滚动的距离。
export function draggedHeight({start,startClientY,clientY,scrolled,min}){
  return Math.max(min,Math.round(start+clientY-startClientY+scrolled))
}

// 只在指针靠近拖动方向的边缘时滚动，反向拖动立刻停止。
export function edgeScrollStep(drag,top,bottom){
  const edge=Math.min(48,(bottom-top)/4)
  const distance=drag.direction>0?bottom-drag.clientY:drag.clientY-top
  if(!drag.direction||edge<=0||distance>=edge)return 0
  const step=Math.ceil(8*(1-Math.max(0,distance)/edge)**2)
  return drag.direction>0?step:Math.max(-step,drag.min-draggedHeight(drag))
}
