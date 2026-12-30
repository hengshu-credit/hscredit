<script setup>
import {computed,onBeforeUnmount,onMounted,ref,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {Aim,ArrowLeft,ArrowRight,CopyDocument,Download,FullScreen,Grid,Refresh,RefreshLeft,RefreshRight,ScaleToOriginal,ZoomIn,ZoomOut} from '@element-plus/icons-vue'
import {copyPreviewImage,imageBounds,imageFilename,moveImage} from '../image-preview'
import {useImage} from '../use-image'
import ImagePreviewStrip from './ImagePreviewStrip.vue'

const props=defineProps({images:Array,index:Number,thumbnail:Object})
const emit=defineEmits(['close'])
// 全屏阅读 Excel 时，弹窗必须是全屏元素的后代。
const target=document.fullscreenElement||document.body
const index=ref(props.index),showStrip=ref(true)
const item=computed(()=>props.images[index.value])
const {image,error,retry}=useImage(()=>item.value?.path,props.thumbnail)
const stage=ref(null), frame=ref(null), size=ref(null), angle=ref(0), view=ref(null)
const picture=ref(null),copying=ref(false),fullscreen=ref(false)
const fullscreenLabel=computed(()=>fullscreen.value?'退出全屏':'全屏')
const panel=()=>stage.value?.closest('.image-preview')
function syncFullscreen(){
  fullscreen.value=!!document.fullscreenElement&&document.fullscreenElement===panel()
}
async function exitFullscreen(){
  // 只退出图片这一层，保留已经进入全屏阅读的工作表。
  if(document.fullscreenElement&&document.fullscreenElement===panel()){
    try{await document.exitFullscreen()}catch{syncFullscreen()}
  }else fullscreen.value=false
}
async function toggleFullscreen(){
  if(fullscreen.value)return exitFullscreen()
  try{
    await panel().requestFullscreen()
    syncFullscreen()
  }catch{
    // 不支持浏览器全屏的设备或嵌入页面仍可铺满当前视口。
    fullscreen.value=true
  }
}
onMounted(()=>document.addEventListener('fullscreenchange',syncFullscreen))
onBeforeUnmount(()=>{
  document.removeEventListener('fullscreenchange',syncFullscreen)
  exitFullscreen()
})
async function copy(){
  if(copying.value||!size.value||!picture.value||!image.value)return
  copying.value=true
  try{
    await copyPreviewImage(image.value.blob,picture.value)
    ElMessage.success({message:'图片已复制到剪贴板',appendTo:document.fullscreenElement||document.body})
  }catch(e){
    ElMessage.error({message:e.message,appendTo:document.fullscreenElement||document.body})
  }finally{copying.value=false}
}
const bounds=computed(()=>size.value&&frame.value&&imageBounds(size.value,frame.value,angle.value))
const current=computed(()=>view.value||{scale:bounds.value?.fit||1,x:0,y:0})
const transform=computed(()=>{
  const {x,y,scale}=current.value
  return `translate(-50%,-50%) translate(${x}px,${y}px) rotate(${angle.value}deg) scale(${scale})`
})
const pointers=new Map()
function reset(){
  pointers.clear()
  angle.value=0
  view.value=null
}
watch(image,()=>{
  // 切图时工具按钮会禁用或卸载，保留键盘焦点以支持连续翻图。
  stage.value?.focus({preventScroll:true})
  size.value=null
  reset()
})
watch(stage,(element,_,cleanup)=>{
  if(!element)return
  const observer=new ResizeObserver(([{contentRect}])=>{
    if(!contentRect.width||!contentRect.height)return
    frame.value=contentRect
    if(view.value)zoom(view.value.scale)
  })
  observer.observe(element)
  cleanup(()=>observer.disconnect())
})
function loaded({target}){
  size.value={width:target.naturalWidth,height:target.naturalHeight}
}
function zoom(scale,anchor,delta){
  if(bounds.value)view.value=moveImage(current.value,bounds.value,frame.value,scale,anchor,delta)
}
function rotate(degrees){
  angle.value=(angle.value+degrees)%360
  if(view.value)view.value={scale:view.value.scale,x:0,y:0}
}
function point(event){
  const box=stage.value.getBoundingClientRect()
  return {x:event.clientX-box.left-box.width/2,y:event.clientY-box.top-box.height/2}
}
function wheel(event){
  if(event.deltaY)zoom(current.value.scale*(event.deltaY<0?1.2:1/1.2),point(event))
}
function toggleZoom(event){
  if(!bounds.value)return
  if(view.value)view.value=null
  else zoom(bounds.value.fit<1?1:2,point(event))
}
function start(event){
  if(!bounds.value||event.button!==0||pointers.size>=2)return
  stage.value.setPointerCapture(event.pointerId)
  pointers.set(event.pointerId,point(event))
}
function move(event){
  const last=pointers.get(event.pointerId)
  if(!last)return
  const next=point(event)
  pointers.set(event.pointerId,next)
  const dx=next.x-last.x, dy=next.y-last.y
  if(pointers.size===1)return zoom(current.value.scale,undefined,{x:dx,y:dy})
  const other=[...pointers.values()].find(p=>p!==next)
  const distance=p=>Math.hypot(p.x-other.x,p.y-other.y)
  if(distance(last)>0)zoom(current.value.scale*distance(next)/distance(last),other)
}
function step(delta){
  const next=index.value+delta
  if(next>=0&&next<props.images.length)index.value=next
}
function keyboard(event){
  if(event.key==='Escape'&&fullscreen.value){
    event.preventDefault()
    event.stopPropagation()
    return exitFullscreen()
  }
  if((event.ctrlKey||event.metaKey)&&!event.altKey&&!event.shiftKey&&event.key.toLowerCase()==='c'&&!window.getSelection()?.toString()){
    event.preventDefault()
    event.stopPropagation()
    return copy()
  }
  if(event.ctrlKey||event.metaKey||event.altKey)return
  switch(event.key){
    case 'Home':index.value=0;break
    case 'End':index.value=props.images.length-1;break
    case 'ArrowLeft':step(-1);break
    case 'ArrowRight':step(1);break
    case '+':case '=':case 'ArrowUp':zoom(current.value.scale*1.25);break
    case '-':case 'ArrowDown':zoom(current.value.scale/1.25);break
    case '0':reset();break
    default:return
  }
  event.preventDefault()
  event.stopPropagation()
}
</script>
<template>
  <el-dialog :model-value="true" :append-to="target" align-center class="image-preview" width="94vw"
    :class="{'preview-fullscreen':fullscreen}" :close-on-press-escape="!fullscreen"
    @keydown="keyboard" @close="exitFullscreen" @closed="emit('close',size?index:props.index)">
    <template #header="{titleId}">
      <div class="preview-bar">
        <strong :id="titleId" :title="item.title" aria-live="polite">{{item.title}}</strong>
        <span v-if="size" class="dimensions">{{size.width}} × {{size.height}}</span>
        <div v-if="images.length>1" class="preview-paging">
          <button type="button" aria-label="上一张" title="上一张（←）" :disabled="index===0" @click="step(-1)"><ArrowLeft width="17" height="17"/></button>
          <span>{{index+1}} / {{images.length}}</span>
          <button type="button" aria-label="下一张" title="下一张（→）" :disabled="index===images.length-1" @click="step(1)"><ArrowRight width="17" height="17"/></button>
        </div>
        <button v-if="images.length>1" type="button" aria-label="缩略图" :aria-pressed="showStrip"
          :title="showStrip?'收起缩略图':'显示缩略图'" @click="showStrip=!showStrip">
          <Grid width="17" height="17"/><span>缩略图</span>
        </button>
        <button type="button" title="复制图片到剪贴板" aria-label="复制图片" aria-keyshortcuts="Control+c Meta+c"
          :disabled="!size||copying||!!error" @click="copy">
          <CopyDocument width="17" height="17"/><span>复制图片</span>
        </button>
        <a :href="!error&&image?image.src:undefined" :download="imageFilename(item,image?.type)" title="下载原图" aria-label="下载原图">
          <Download width="17" height="17"/><span>下载原图</span>
        </a>
        <button type="button" :title="fullscreenLabel" :aria-label="fullscreenLabel" :aria-pressed="fullscreen" @click="toggleFullscreen">
          <FullScreen width="17" height="17"/><span>{{fullscreenLabel}}</span>
        </button>
      </div>
    </template>
    <div ref="stage" class="preview-stage" tabindex="-1" @wheel.prevent="wheel" @dblclick="toggleZoom"
      @pointerdown="start" @pointermove="move" @lostpointercapture="pointers.delete($event.pointerId)">
      <div v-if="error" role="alert">{{error}} <el-button link type="primary" @click="retry">重新加载</el-button></div>
      <span v-else-if="!bounds" role="status">正在加载图片…</span>
      <img v-if="image&&!error" ref="picture" :key="image.src" :src="image.src" :alt="item.title" draggable="false"
        :style="{transform,visibility:bounds?'visible':'hidden'}" @load="loaded" @error="error='图片无法显示'"/>
    </div>
    <ImagePreviewStrip v-if="images.length>1&&showStrip" :images="images" :index="index" :thumbnail="thumbnail" @select="index=$event"/>
    <div class="preview-tools" role="group" aria-label="图片操作">
      <span class="preview-hint">滚轮缩放 · 拖动平移 · 双击切换比例</span>
      <button type="button" title="缩小（−）" aria-label="缩小" :disabled="!bounds||current.scale<=bounds.min" @click="zoom(current.scale/1.25)"><ZoomOut width="17" height="17"/></button>
      <output>{{bounds?Math.round(current.scale*100)+'%':'—'}}</output>
      <button type="button" title="放大（+）" aria-label="放大" :disabled="!bounds||current.scale>=bounds.max" @click="zoom(current.scale*1.25)"><ZoomIn width="17" height="17"/></button>
      <i/>
      <button type="button" title="原图大小（1:1）" aria-label="原图大小" :disabled="!bounds" @click="view={scale:1,x:0,y:0}"><ScaleToOriginal width="17" height="17"/><span>原图</span></button>
      <button type="button" title="适应窗口" aria-label="适应窗口" :disabled="!bounds" @click="view=null"><Aim width="17" height="17"/><span>适应窗口</span></button>
      <i/>
      <button type="button" title="向左旋转 90°" aria-label="向左旋转" :disabled="!bounds" @click="rotate(-90)"><RefreshLeft width="17" height="17"/></button>
      <button type="button" title="向右旋转 90°" aria-label="向右旋转" :disabled="!bounds" @click="rotate(90)"><RefreshRight width="17" height="17"/></button>
      <button type="button" title="重置（0）" aria-label="重置" :disabled="!bounds" @click="reset"><Refresh width="17" height="17"/><span>重置</span></button>
    </div>
    <WindowResizeHandle v-if="!fullscreen"/>
  </el-dialog>
</template>
<style>
.el-dialog.image-preview{height:92dvh;padding:0;container-type:inline-size}
.el-dialog.image-preview:has(.preview-strip){min-height:min(320px,calc(100dvh - 12px))}
html:has(.image-preview.preview-fullscreen){scrollbar-gutter:auto}
.el-dialog.image-preview.preview-fullscreen{
  width:100vw!important;height:100dvh!important;max-width:none;max-height:none;margin:0
}
.image-preview>.el-dialog__header{margin:0;padding:6px 48px 6px 16px}
.image-preview .el-dialog__headerbtn{height:46px}
.image-preview>.el-dialog__body{display:flex;flex-direction:column;overflow:hidden;scrollbar-gutter:auto}
.image-preview :is(button:enabled,a):is(:hover,:focus-visible){background:var(--accent-soft);color:var(--accent-text)}
.image-preview button:disabled{color:var(--muted);opacity:.45;cursor:default}
.image-preview :is(.preview-bar,.preview-tools,.preview-paging){display:flex;align-items:center;gap:4px;font-variant-numeric:tabular-nums;color:var(--text)}
.image-preview .preview-bar{gap:8px;min-height:34px;font-size:var(--font-body);white-space:nowrap}
.image-preview .preview-bar strong{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:var(--font-section)}
.image-preview .preview-bar .dimensions{color:var(--muted);font-size:var(--font-caption)}
.image-preview :is(.preview-bar,.preview-tools) :is(a,button){display:inline-flex;align-items:center;justify-content:center;gap:6px;height:34px;min-width:34px;padding:0 7px;border:0;background:none;color:inherit;text-decoration:none}
.image-preview .preview-bar a,.image-preview .preview-bar button[aria-pressed=true]{color:var(--accent-text)}
.image-preview .preview-bar a:not([href]){visibility:hidden}
.image-preview :is(.preview-bar,.preview-tools) svg{flex:none;fill:currentColor}
.image-preview .preview-stage{position:relative;display:grid;place-items:center;overflow:hidden;flex:1;min-height:0;background:var(--page);touch-action:none;user-select:none;overscroll-behavior:contain;outline:none}
.image-preview .preview-stage img{position:absolute;left:50%;top:50%;width:auto;height:auto;max-width:none;max-height:none;background:#fff;cursor:grab}
.image-preview .preview-stage img:active{cursor:grabbing}
.image-preview .preview-tools{position:relative;justify-content:center;flex:none;border-top:1px solid var(--border);padding:7px 0;font-size:var(--font-body)}
.image-preview .preview-hint{display:none;position:absolute;left:16px;font-size:var(--font-caption);color:var(--muted)}
@container (min-width:1000px){.image-preview .preview-hint{display:block}}
.image-preview .preview-tools output{width:6ch;text-align:center}
.image-preview .preview-tools i{height:16px;border-left:1px solid var(--border);margin:0 6px}
@container (max-width:760px){
  .image-preview .preview-bar :is(a,button) span,.image-preview .preview-bar .dimensions{display:none}
  .image-preview .preview-bar{gap:2px}
}
@container (max-width:600px){
  .image-preview .preview-tools span{display:none}
  .image-preview .preview-tools{gap:2px}
  .image-preview .preview-tools i{margin:0 2px}
}
@container (max-width:460px){
  .image-preview>.el-dialog__header{padding:4px 8px}
  .image-preview .el-dialog__headerbtn{width:36px;height:34px}
  .image-preview .preview-bar{flex-wrap:wrap;justify-content:flex-end}
  .image-preview .preview-bar strong{flex:1 0 100%;padding-right:32px;line-height:26px}
  .image-preview .preview-paging{margin-right:auto}
}
@container (max-width:340px){
  .image-preview .preview-tools i{display:none}
  .image-preview .preview-tools button,.image-preview .preview-bar :is(button,a){padding:0;min-width:28px}
  .image-preview .preview-paging{gap:0;font-size:var(--font-caption)}
}
</style>
