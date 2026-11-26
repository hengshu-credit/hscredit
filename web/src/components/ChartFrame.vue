<script setup>
import {computed,onBeforeUnmount,ref} from 'vue'

const props=defineProps({label:{type:String,required:true},widthLimit:Function})
const size=defineModel({type:Object})
const emit=defineEmits(['preview'])
const area=ref(null), frame=ref(null), pending=ref(null)
const style=computed(()=>{
  const dimensions=pending.value ?? size.value ?? {}
  return {width:dimensions.width && dimensions.width+'px','--frame-height':dimensions.height && dimensions.height+'px'}
})
let drag=null
function geometry(){
  const {width,height}=frame.value.getBoundingClientRect()
  return {width,height,maxWidth:props.widthLimit?.() ?? area.value.clientWidth}
}
function dimensions(start,dx,dy){
  const next={...size.value}
  if(dx)next.width=Math.round(Math.min(start.maxWidth,Math.max(160,start.width+dx)))
  if(dy)next.height=Math.round(Math.max(Math.min(start.height,160),start.height+dy))
  return next
}
function start(event){
  if(event.button!==0||!event.isPrimary)return
  drag={...geometry(),x:event.clientX,y:event.clientY,id:event.pointerId}
  event.currentTarget.setPointerCapture(event.pointerId)
  event.currentTarget.focus({preventScroll:true})
  event.preventDefault()
}
function move(event){
  if(drag?.id!==event.pointerId)return
  pending.value=dimensions(drag,event.clientX-drag.x,event.clientY-drag.y)
  emit('preview',pending.value)
}
function finish(event){
  if(drag?.id!==event.pointerId)return
  if(event.type==='pointerup'&&pending.value)size.value=pending.value
  drag=null
  pending.value=null
  emit('preview',null)
}
function reset(){size.value=undefined}
onBeforeUnmount(()=>{if(drag)emit('preview',null)})
function keyboard(event){
  const delta={ArrowLeft:[-16,0],ArrowRight:[16,0],ArrowUp:[0,-16],ArrowDown:[0,16]}[event.key]
  if(delta)size.value=dimensions(geometry(),...delta)
  else if(event.key==='Home')reset()
  else return
  event.preventDefault()
  event.stopPropagation()
}
</script>
<template>
  <div ref="area" class="chart-area">
    <div ref="frame" class="chart-frame" :style="style">
      <slot/>
      <button type="button" class="chart-resize-handle" :aria-label="'调整'+label+'图表宽高'"
        title="拖动右下角调整图表宽高，双击恢复默认大小" aria-keyshortcuts="ArrowLeft ArrowRight ArrowUp ArrowDown Home"
        @pointerdown="start" @pointermove="move" @pointerup="finish" @pointercancel="finish" @lostpointercapture="finish"
        @dblclick="reset" @keydown="keyboard"/>
    </div>
  </div>
</template>
<style scoped>
.chart-area{min-width:0}
.chart-frame{position:relative;width:100%;max-width:100%;height:var(--frame-height,var(--chart-height,280px))}
.chart-frame > :deep(.chart){width:100%;height:100%}
</style>
