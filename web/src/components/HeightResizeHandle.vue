<script setup>
import {computed,onBeforeUnmount,ref} from 'vue'
import {dragAxis,draggedHeight,edgeScrollStep} from '../height-resize'

const props=defineProps({target:Object,label:{type:String,required:true},minHeight:{type:Number,default:0}})
const height=defineModel({type:Number,default:null})
const emit=defineEmits(['commit'])
const dragging=ref(false),displayHeight=ref(null)
let drag=null

function minimum(){
  return Math.max(props.minHeight,parseFloat(getComputedStyle(props.target).minHeight)||0)
}

function scrollParent(){
  let node=props.target?.parentElement
  while(node&&node!==document.body&&node!==document.documentElement){
    const style=getComputedStyle(node)
    if(/auto|scroll|overlay/.test(style.overflowY)&&node.scrollHeight>node.clientHeight+1)return node
    node=node.parentElement
  }
  return window
}

function scrollStep(){
  const bounds=drag.scrollHost===window?{top:0,bottom:window.innerHeight}:drag.scrollHost.getBoundingClientRect()
  return edgeScrollStep(drag,Math.max(0,bounds.top),Math.min(window.innerHeight,bounds.bottom))
}

function updateHeight(){
  const next=draggedHeight(drag)
  displayHeight.value=next
  if(height.value!==next)height.value=next
}

function scheduleAutoScroll(){
  if(!drag||drag.raf)return
  const tick=()=>{
    if(!drag)return
    drag.raf=0
    const step=scrollStep()
    if(!step)return
    const host=drag.scrollHost===window?document.scrollingElement:drag.scrollHost
    const before=host.scrollTop
    host.scrollTop+=step
    if(host.scrollTop===before)return
    drag.scrolled+=host.scrollTop-before
    updateHeight()
    drag.raf=requestAnimationFrame(tick)
  }
  drag.raf=requestAnimationFrame(tick)
}

function start(e){
  if(drag||!props.target||!e.isPrimary||e.button!==0)return
  drag={id:e.pointerId,startX:e.clientX,startClientY:e.clientY,clientY:e.clientY,start:props.target.offsetHeight,
    min:minimum(),previous:height.value,scrollHost:scrollParent(),scrolled:0,raf:0}
  e.currentTarget.setPointerCapture(e.pointerId)
  e.currentTarget.focus({preventScroll:true})
  window.addEventListener('blur',cancel)
  e.preventDefault()
}

function move(e){
  if(drag?.id!==e.pointerId)return
  if(!dragging.value){
    const axis=dragAxis(e.clientX-drag.startX,e.clientY-drag.startClientY)
    if(!axis)return
    if(axis==='horizontal'){cleanup();return}
    dragging.value=true
    document.documentElement.classList.add('is-height-resizing')
  }
  if(e.clientY!==drag.clientY)drag.direction=Math.sign(e.clientY-drag.clientY)
  drag.clientY=e.clientY
  updateHeight()
  if(scrollStep())scheduleAutoScroll()
  e.preventDefault()
}

function cleanup(){
  if(drag?.raf)cancelAnimationFrame(drag.raf)
  window.removeEventListener('blur',cancel)
  document.documentElement.classList.remove('is-height-resizing')
  dragging.value=false
  displayHeight.value=null
  drag=null
}

function finish(e){
  if(!drag||drag.id!==e.pointerId)return
  if(e.type!=='pointerup'){cancel();return}
  move(e)
  if(!drag)return
  if(dragging.value&&displayHeight.value!==drag.previous)emit('commit',displayHeight.value)
  cleanup()
}

function cancel(){
  if(!drag)return
  height.value=drag.previous
  cleanup()
}

function save(value){
  height.value=value
  emit('commit',value)
}

function keyboard(e){
  if(!props.target)return
  if(e.key==='Escape'&&drag){cancel();e.preventDefault();return}
  if(e.key==='Home')save(null)
  else if(e.key==='ArrowUp'||e.key==='ArrowDown')save(Math.max(minimum(),props.target.offsetHeight+(e.key==='ArrowUp'?-24:24)))
  else return
  e.preventDefault()
}

const ariaHeight=computed(()=>dragging.value?displayHeight.value:height.value)
const ariaText=computed(()=>ariaHeight.value==null?props.label:`${props.label}，当前 ${ariaHeight.value} 像素`)
onBeforeUnmount(cancel)
</script>
<template>
  <button type="button" class="height-resize-handle" :class="{'is-dragging':dragging}" :data-height="dragging?displayHeight+' px':undefined"
    :style="dragging?{'--resize-space':Math.max(0,drag.start-displayHeight)+'px'}:null"
    :aria-label="label" :aria-valuenow="ariaHeight??undefined" :aria-valuetext="ariaText" aria-keyshortcuts="ArrowUp ArrowDown Home"
    :title="'上下拖动或按上下方向键'+label+'，拖到页面边缘会自动滚动，按 Esc 取消，双击或按 Home 恢复默认高度'"
    @pointerdown="start" @pointermove="move" @pointerup="finish" @pointercancel="finish"
    @lostpointercapture="finish" @keydown="keyboard" @dblclick="save(null)"/>
</template>
<style scoped>
.height-resize-handle{position:relative;display:grid;place-items:center;width:100%;height:18px;min-height:18px;padding:0;touch-action:none;user-select:none;cursor:ns-resize;border:0;border-block:1px solid transparent;background:var(--soft);color:var(--muted);transition:background-color .15s,color .15s}
.height-resize-handle::after{content:'';width:40px;height:5px;border-block:2px solid currentColor}
.height-resize-handle::before{content:attr(data-height);position:absolute;bottom:calc(100% + 5px);left:50%;z-index:2;padding:2px 7px;border:1px solid var(--accent-text);background:var(--surface);color:var(--accent-text);font-size:11px;line-height:16px;white-space:nowrap;pointer-events:none;opacity:0;transform:translateX(-50%);box-shadow:0 2px 8px var(--shadow)}
.height-resize-handle[data-height]::before{opacity:1}
.height-resize-handle:is(:hover,:focus-visible,:active),.height-resize-handle.is-dragging{color:var(--accent-text);background:var(--accent-soft)}
:global(html.is-height-resizing),:global(html.is-height-resizing *){cursor:ns-resize!important;user-select:none!important}
</style>
