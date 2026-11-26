<script setup>
const props=defineProps({target:Object,label:{type:String,required:true},minHeight:{type:Number,default:0}})
const height=defineModel({type:Number,default:null})
const emit=defineEmits(['commit'])
let drag=null

function minimum(){
  return Math.max(props.minHeight,parseFloat(getComputedStyle(props.target).minHeight)||0)
}
function start(e){
  if(!props.target||!e.isPrimary||e.button!==0)return
  drag={id:e.pointerId,y:e.pageY,start:props.target.offsetHeight,min:minimum(),previous:height.value}
  e.currentTarget.setPointerCapture(e.pointerId)
  e.currentTarget.focus({preventScroll:true})
  e.preventDefault()
}
function move(e){
  if(drag?.id!==e.pointerId)return
  const delta=e.pageY-drag.y
  if(delta||height.value!==drag.previous)height.value=Math.max(drag.min,Math.round(drag.start+delta))
}
function finish(e){
  if(drag?.id!==e.pointerId)return
  if(e.type==='pointerup'){
    move(e)
    if(height.value!==drag.previous)emit('commit',height.value)
  }else height.value=drag.previous
  drag=null
}
function save(value){
  height.value=value
  emit('commit',value)
}
function keyboard(e){
  if(!props.target)return
  if(e.key==='Home')save(null)
  else if(e.key==='ArrowUp'||e.key==='ArrowDown')save(Math.max(minimum(),props.target.offsetHeight+(e.key==='ArrowUp'?-24:24)))
  else return
  e.preventDefault()
}
</script>
<template>
  <button type="button" class="height-resize-handle" :aria-label="label" aria-keyshortcuts="ArrowUp ArrowDown Home"
    :title="'上下拖动或按上下方向键'+label+'，双击或按 Home 恢复默认高度'"
    @pointerdown="start" @pointermove="move" @pointerup="finish" @pointercancel="finish"
    @lostpointercapture="finish" @keydown="keyboard" @dblclick="save(null)"/>
</template>
<style scoped>
.height-resize-handle{display:grid;place-items:center;width:100%;height:14px;padding:0;touch-action:none;user-select:none;cursor:ns-resize;border:0;background:var(--soft);color:var(--muted)}
.height-resize-handle::after{content:'';width:32px;height:4px;border-block:1px solid currentColor}
.height-resize-handle:is(:hover,:focus-visible,:active){color:var(--accent-text);background:var(--accent-soft)}
</style>
