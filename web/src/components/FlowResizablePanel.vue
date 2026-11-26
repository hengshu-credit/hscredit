<script setup>
import {computed,onBeforeUnmount,onMounted,ref} from 'vue'
import {readDraft,writeDraft} from '../form-drafts'

const props=defineProps({
  storageKey:{type:String,required:true},resizeLabel:{type:String,required:true},
  edge:{type:String,required:true},defaultWidth:{type:Number,required:true},minWidth:{type:Number,required:true},
  maxWidth:{type:Number,default:Infinity},maxFraction:{type:Number,default:1}
})
const panel=ref(null),available=ref(props.defaultWidth/props.maxFraction)
const preference=ref(Number(readDraft(props.storageKey))||props.defaultWidth)
const max=computed(()=>Math.min(props.maxWidth,available.value,Math.max(props.minWidth,Math.floor(available.value*props.maxFraction))))
const min=computed(()=>Math.min(props.minWidth,max.value))
const clamp=value=>Math.max(min.value,Math.min(max.value,value))
const width=computed(()=>clamp(preference.value))
const direction=computed(()=>props.edge==='left'?-1:1)
let drag=null,observer

onMounted(()=>{
  const container=panel.value.parentElement
  const measure=()=>{if(container.clientWidth)available.value=container.clientWidth}
  measure()
  observer=new ResizeObserver(measure)
  observer.observe(container)
})
onBeforeUnmount(()=>observer?.disconnect())
function save(value){
  preference.value=value
  writeDraft(props.storageKey,value)
}
function start(e){
  if(!e.isPrimary||e.button!==0)return
  drag={id:e.pointerId,x:e.clientX,width:width.value,previous:preference.value}
  e.currentTarget.setPointerCapture(e.pointerId)
  e.currentTarget.focus({preventScroll:true})
  e.preventDefault()
}
function move(e){
  if(drag?.id===e.pointerId)preference.value=clamp(drag.width+direction.value*(e.clientX-drag.x))
}
function finish(e,cancel=false){
  if(drag?.id!==e.pointerId)return
  if(cancel)preference.value=drag.previous
  else {move(e);save(preference.value)}
  drag=null
}
function keyboard(e){
  const step=direction.value*16
  const value={ArrowLeft:width.value-step,ArrowRight:width.value+step,Home:min.value,End:max.value}[e.key]
  if(value===undefined)return
  e.preventDefault();save(clamp(value))
}
</script>
<template>
  <aside ref="panel" class="resizable-panel" :style="{'--flow-panel-width':width+'px'}">
    <slot/>
    <div class="panel-resize" :class="edge" role="separator" aria-orientation="vertical" :aria-label="resizeLabel"
      :aria-valuenow="width" :aria-valuemin="min" :aria-valuemax="max" :aria-valuetext="width+' 像素'" tabindex="0"
      title="拖动调整宽度，双击恢复默认宽度" @pointerdown="start" @pointermove="move" @pointerup="finish($event)"
      @pointercancel="finish($event,true)" @lostpointercapture="finish($event,true)" @keydown="keyboard" @dblclick="save(defaultWidth)"/>
  </aside>
</template>
<style scoped>
.resizable-panel{position:relative}
.panel-resize{position:absolute;top:0;bottom:0;width:8px;z-index:2;cursor:col-resize;touch-action:none;user-select:none}
.panel-resize.left{left:-4px}.panel-resize.right{right:-4px}
.panel-resize::after{content:'';position:absolute;top:calc(50% - 16px);left:3px;width:3px;height:32px;border-radius:2px;background:var(--muted)}
.panel-resize:hover::after,.panel-resize:focus-visible::after,.panel-resize:active::after{background:var(--accent-text)}
</style>
