<script setup>
import {computed,nextTick,ref,watch,onMounted,onBeforeUnmount} from 'vue'
import {Minus, Plus, ScaleToOriginal} from '@element-plus/icons-vue'
import ChartFrame from './ChartFrame.vue'
import ImageThumbnail from './ImageThumbnail.vue'
const props=defineProps({images:Array,index:Number,lazy:Boolean,tree:Boolean})
const emit=defineEmits(['select'])
const title=computed(()=>props.images[props.index].title)
const isTree=computed(()=>props.tree||title.value==='树图'||title.value.startsWith('报告预览 / tree_report.xlsx / '))
const zoom=ref(100), viewport=ref(null), aspect=ref(null)
const minZoom=25, maxZoom=400
async function setZoom(value){
  const el=viewport.value
  if(!el)return
  const center=(el.scrollLeft+el.clientWidth/2)/el.scrollWidth
  const top=el.scrollHeight?el.scrollTop/el.scrollHeight:0
  zoom.value=Math.max(minZoom,Math.min(maxZoom,Number(value)))
  await nextTick()
  el.scrollLeft=center*el.scrollWidth-el.clientWidth/2
  el.scrollTop=top*el.scrollHeight
}
const host=ref(null),visible=ref(!props.lazy)
let observer
onMounted(()=>{
  if (!props.lazy || !window.IntersectionObserver) {visible.value=true;return}
  observer=new IntersectionObserver(entries=>{
    if(entries.some(entry=>entry.isIntersecting)){visible.value=true;observer.disconnect()}
  },{rootMargin:'240px'})
  observer.observe(host.value)
})
watch(()=>props.images[props.index].path,()=>{zoom.value=100;aspect.value=null})
onBeforeUnmount(()=>observer?.disconnect())
</script>
<template>
  <div ref="host" class="report-image" :class="{'tree-figure':isTree}">
    <div class="figure-heading"><h3>{{title}}</h3>
      <div class="figure-zoom" :class="{'zoom-pending':!aspect}" role="group" :aria-label="title+'缩放'">
        <button type="button" aria-label="缩小图片" title="缩小图片" :disabled="zoom===minZoom" @click="setZoom(zoom-25)"><Minus aria-hidden="true"/></button>
        <button type="button" aria-label="放大图片" title="放大图片" :disabled="zoom===maxZoom" @click="setZoom(zoom+25)"><Plus aria-hidden="true"/></button>
        <span class="zoom-value">{{zoom}}%</span>
        <button type="button" class="zoom-fit" title="适应窗口" aria-label="适应窗口" :disabled="zoom===100" @click="setZoom(100)">
          <ScaleToOriginal aria-hidden="true"/><span>适应窗口</span>
        </button>
      </div>
    </div>
    <ChartFrame v-if="visible" :label="title" style="--chart-height:auto">
      <div ref="viewport" class="figure-viewport" tabindex="0" :aria-label="title" :style="{'--figure-scale':zoom/100,'--image-aspect':aspect||1}">
        <ImageThumbnail :images="images" :index="index" @load="aspect=$event.naturalWidth/$event.naturalHeight" @select="emit('select',$event)"/>
      </div>
    </ChartFrame>
    <el-skeleton v-else :rows="5" animated/>
  </div>
</template>
<style scoped>
.report-image{--figure-height:min(58vh,560px);min-width:0}
.tree-figure{grid-column:1/-1}
.figure-heading{container-type:inline-size;display:flex;align-items:center;justify-content:space-between;gap:6px 12px;flex-wrap:wrap;margin-bottom:8px}
.figure-heading h3{margin:0;overflow-wrap:anywhere}
.figure-zoom{display:inline-flex;align-items:center;gap:2px;max-width:100%;padding:2px;margin-inline-start:auto;
  background:var(--surface);border:1px solid var(--border);border-radius:4px;color:var(--muted);font-size:12px;line-height:1}
.zoom-pending{visibility:hidden}
.figure-zoom button{display:inline-flex;align-items:center;justify-content:center;gap:5px;height:28px;min-width:28px;padding:0;border:0;border-radius:2px;color:inherit;background:transparent}
.figure-zoom button svg{width:14px;height:14px;fill:currentColor}
.figure-zoom button:enabled:hover,.figure-zoom button:enabled:focus-visible{color:var(--accent-text);background:var(--accent-soft)}
.figure-zoom button:disabled{color:color-mix(in srgb,var(--muted) 60%,var(--surface));cursor:default}
.zoom-value{width:5ch;text-align:center;color:var(--text);font:600 12px/1 system-ui,sans-serif;font-variant-numeric:tabular-nums;flex:none}
.figure-zoom .zoom-fit{position:relative;margin-left:3px;padding:0 7px 0 9px;white-space:nowrap}
.zoom-fit::before{content:'';position:absolute;left:0;height:14px;border-left:1px solid var(--line-soft)}
@container (max-width:340px){.zoom-fit span{display:none}.figure-zoom .zoom-fit{padding-inline:6px}}
.figure-viewport{overflow:auto;height:var(--frame-height,auto);max-height:var(--frame-height,var(--figure-height))}
.figure-viewport .image-thumbnail{width:calc(min(100%,var(--frame-height,var(--figure-height)) * var(--image-aspect)) * var(--figure-scale));margin-inline:auto}
.figure-viewport :deep(img){height:auto;background:#fff}
</style>
