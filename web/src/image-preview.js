export function imageFilename({file,title},type){
  if(file)return file
  const ext={'image/jpeg':'jpg','image/gif':'gif','image/webp':'webp'}[type]||'png'
  return title.replace(/[\\/:*?"<>|]/g,'-')+'.'+ext
}

// 按旋转后的包围盒适配，100% 始终对应原始像素。
export function imageBounds(image,frame,angle){
  const rotated=angle%180!==0
  const width=rotated?image.height:image.width, height=rotated?image.width:image.height
  const fit=Math.min(1,frame.width/width,frame.height/height)
  return {width,height,fit,min:Math.min(fit,0.1),max:16}
}

// 坐标原点在视口中心。滚轮与双指缩放时，保持锚点下的图像内容不动。
export function moveImage(view,bounds,frame,scale,anchor={x:0,y:0},delta={x:0,y:0}){
  scale=Math.max(bounds.min,Math.min(scale,bounds.max))
  function position(axis,size){
    const offset=anchor[axis]+(view[axis]-anchor[axis])*scale/view.scale+delta[axis]
    const edge=(frame[size]+bounds[size]*scale)/2
    const limit=edge-Math.min(48,frame[size]/2,bounds[size]*scale/2)
    return Math.max(-limit,Math.min(offset,limit))
  }
  return {scale,x:position('x','width'),y:position('y','height')}
}
