<script setup>
import {computed,onBeforeUnmount,onMounted,ref} from 'vue'

const props=defineProps({items:{type:Array,required:true},columns:Number,heights:Array,leftPercent:Number,leftPixels:Number})
const saved=defineModel({type:Object})
const root=ref(null),width=ref(0),preview=ref(null)
const gap=12,minHeight=200
const count=computed(()=>Math.max(1,Math.min(props.columns,props.items.length,width.value&&width.value<=720?1:3)))
const rowCount=computed(()=>Math.ceil(props.items.length/count.value))
const defaults=computed(()=>{
  const n=count.value
  const ratio=props.leftPixels&&width.value>gap?Math.max(24,Math.min(76,100*(props.leftPixels+26)/(width.value-gap))):props.leftPercent
  const widths=n===2&&ratio?[ratio,100-ratio]:Array(n).fill(100/n)
  const heights=Array.from({length:rowCount.value},(_,i)=>Math.max(minHeight,props.heights?.[i]||props.heights?.[0]||350))
  return {widths,heights}
})
const tracks=computed(()=>preview.value||saved.value?.[count.value]||defaults.value)
const rowHeight=i=>tracks.value.heights[i]||defaults.value.heights[i]
// 记住图表区高度，展开的明细表另占空间，避免挤压图表。
const style=computed(()=>({gridTemplateColumns:tracks.value.widths.map(v=>'minmax(0,'+v+'fr)').join(' '),
  gridTemplateRows:defaults.value.heights.map((_,i)=>`minmax(${rowHeight(i)}px,auto)`).join(' ')}))
let observer,drag=null
onMounted(()=>{
  const measure=()=>{width.value=root.value.clientWidth}
  measure();observer=new ResizeObserver(measure);observer.observe(root.value)
})
onBeforeUnmount(()=>observer?.disconnect())
const clamp=(v,min,max)=>Math.min(max,Math.max(min,v))
function snapshot(){return {widths:[...tracks.value.widths],heights:defaults.value.heights.map((h,i)=>tracks.value.heights[i]||h)}}
function resize(axis,i,delta,initial){
  const next={widths:[...initial.widths],heights:[...initial.heights]}
  if(axis==='column'){
    const available=Math.max(1,width.value-gap*(count.value-1)), pair=initial.widths[i]+initial.widths[i+1]
    const min=Math.min(180/available*100,pair/2)
    next.widths[i]=clamp(initial.widths[i]+100*delta/available,min,pair-min)
    next.widths[i+1]=pair-next.widths[i]
  }else if(i+1<rowCount.value){
    const pair=initial.heights[i]+initial.heights[i+1]
    next.heights[i]=clamp(initial.heights[i]+delta,minHeight,pair-minHeight)
    next.heights[i+1]=pair-next.heights[i]
  }else next.heights[i]=Math.max(minHeight,initial.heights[i]+delta)
  return next
}
function commit(next){saved.value={...saved.value,[count.value]:next}}
function start(e,axis,i){
  if(!e.isPrimary||e.button!==0)return
  drag={id:e.pointerId,axis,i,cols:count.value,start:axis==='column'?e.clientX:e.clientY,initial:snapshot()}
  e.currentTarget.setPointerCapture(e.pointerId);e.currentTarget.focus({preventScroll:true});e.preventDefault()
}
function move(e){
  if(!drag||drag.id!==e.pointerId||count.value!==drag.cols)return
  preview.value=resize(drag.axis,drag.i,(drag.axis==='column'?e.clientX:e.clientY)-drag.start,drag.initial)
}
function end(e,cancel=false){
  if(!drag||drag.id!==e.pointerId)return
  if(!cancel&&drag.cols===count.value){move(e);commit(preview.value)}
  drag=null;preview.value=null
}
function reset(axis){
  commit({...snapshot(),[axis==='column'?'widths':'heights']:defaults.value[axis==='column'?'widths':'heights']})
}
function key(e,axis,i){
  if(e.key==='Home'){e.preventDefault();reset(axis);return}
  const d=(axis==='column'?{ArrowLeft:-16,ArrowRight:16}:{ArrowUp:-16,ArrowDown:16})[e.key]
  if(d){e.preventDefault();commit(resize(axis,i,d,snapshot()))}
}
</script>
<template>
  <div ref="root" class="chart-grid-tracks" :style="style">
    <div v-for="(item,i) in items" :key="item.key" class="chart-cell"
      :style="{gridColumn:1+i%count,gridRow:1+Math.floor(i/count),'--plot-height':rowHeight(Math.floor(i/count))+'px'}">
      <slot :item="item"/>
    </div>
    <div v-for="i in count-1" :key="'col'+i" class="split-handle col" role="separator" tabindex="0"
      aria-orientation="vertical" :aria-label="'调整第 '+i+'、'+(i+1)+' 列宽度'" :aria-valuenow="Math.round(tracks.widths[i-1])"
      :style="{gridColumn:i+' / '+(i+1),gridRow:'1 / -1'}" title="左右拖动调整列宽，双击恢复"
      @pointerdown="start($event,'column',i-1)" @pointermove="move" @pointerup="end" @pointercancel="end($event,true)" @lostpointercapture="end($event,true)"
      @dblclick="reset('column')" @keydown="key($event,'column',i-1)"/>
    <div v-for="i in rowCount" :key="'row'+i" class="split-handle row" role="separator" tabindex="0"
      aria-orientation="horizontal" :aria-label="'调整第 '+i+' 行高度'" :aria-valuenow="tracks.heights[i-1]"
      :aria-valuemin="minHeight" :aria-valuemax="i<rowCount?tracks.heights[i-1]+tracks.heights[i]-minHeight:undefined"
      :style="{gridRow:i+' / '+(i+1),gridColumn:'1 / -1'}" title="上下拖动调整行高，双击恢复"
      @pointerdown="start($event,'row',i-1)" @pointermove="move" @pointerup="end" @pointercancel="end($event,true)" @lostpointercapture="end($event,true)"
      @dblclick="reset('row')" @keydown="key($event,'row',i-1)"/>
  </div>
</template>
<style scoped>
.chart-grid-tracks{display:grid;position:relative;gap:12px;margin:8px 0 16px;min-width:0}
.chart-cell{min-height:0;min-width:0;display:flex}
.split-handle{position:absolute;z-index:1;display:grid;place-items:center;touch-action:none;user-select:none;border-radius:var(--radius)}
.split-handle.col{inset-block:0;right:-12px;width:12px;cursor:col-resize}
.split-handle.row{inset-inline:0;bottom:-12px;height:12px;cursor:row-resize}
.split-handle::after{content:'';background:var(--border);border-radius:2px}
.split-handle.col::after{width:3px;height:24px}
.split-handle.row::after{height:3px;width:24px}
.split-handle:is(:hover,:focus-visible,:active){background:var(--accent-soft)}
.split-handle:is(:hover,:focus-visible,:active)::after{background:var(--accent-text)}
</style>
