export function imageFilename({file,title},type){
  if(file)return file
  const ext={'image/jpeg':'jpg','image/gif':'gif','image/webp':'webp'}[type]||'png'
  return title.replace(/[\\/:*?"<>|]/g,'-')+'.'+ext
}

// 已完整显示的缩略图留在原位。跨屏切换时将目标移到中间，首尾按轨道宽度限制。
export function thumbnailOffset(index,count,step,width,left){
  const start=index*step
  const offset=start>=left&&start+step<=left+width?left:start+(step-width)/2
  return Math.max(0,Math.min(count*step-width,Math.round(offset)))
}

// 剪贴板统一写入 PNG。直接复用原始 PNG，其他格式按原始分辨率转换，不包含预览变换和工具栏。
function asPng(img){
  return new Promise((resolve,reject)=>{
    const canvas=document.createElement('canvas')
    canvas.width=img.naturalWidth
    canvas.height=img.naturalHeight
    canvas.getContext('2d').drawImage(img,0,0)
    canvas.toBlob(blob=>blob?resolve(blob):reject(new Error('图片转换失败')),'image/png')
  })
}

export async function copyPreviewImage(blob,img){
  if(!navigator.clipboard?.write||!globalThis.ClipboardItem){
    throw new Error('当前浏览器或页面不支持复制图片，请右键复制图片或下载原图')
  }
  // 在点击事件内直接调用 write，异步编码交给 ClipboardItem，保留浏览器要求的用户操作上下文。
  const png=blob.type==='image/png'?blob:asPng(img)
  try{
    await navigator.clipboard.write([new ClipboardItem({'image/png':png})])
  }catch(e){
    if(e.name==='NotAllowedError')throw new Error('浏览器未允许写入剪贴板，请允许后重试或右键复制图片')
    throw new Error('复制图片失败，请重试或下载原图')
  }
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
