<script setup>
import {computed,nextTick,onBeforeUnmount,onMounted,ref,watch} from 'vue'
import {ArrowLeft,ArrowRight,Picture} from '@element-plus/icons-vue'
import {horizontalWindow} from '../preview-window'
import {thumbnailOffset} from '../image-preview'
import {useThumbnails} from '../use-image'

const props=defineProps({images:Array,index:Number,thumbnail:Object})
const emit=defineEmits(['select'])
const pane=ref(null),left=ref(0),width=ref(0)
const step=computed(()=>width.value<440?96:128)
const total=computed(()=>props.images.length*step.value)
const range=computed(()=>horizontalWindow(props.images.length,left.value,width.value,step.value,1))
const start=computed(()=>range.value.start),end=computed(()=>range.value.end)
const visible=computed(()=>width.value?props.images.slice(start.value,end.value):[])
const source=useThumbnails(()=>visible.value.map(item=>item.path),props.thumbnail)

// 只在打开、切图和调整窗口时定位，用户单独滚动列表时不改变主图。
function reveal(){
  const el=pane.value
  if(!el?.clientWidth)return
  width.value=el.clientWidth
  left.value=thumbnailOffset(props.index,props.images.length,step.value,width.value,el.scrollLeft)
  nextTick(()=>{if(pane.value)el.scrollLeft=left.value})
}
function page(direction){
  const count=Math.max(1,Math.floor(width.value/step.value))
  pane.value.scrollLeft+=direction*count*step.value
}
function wheel(event){
  if(event.ctrlKey||event.deltaX||!event.deltaY||total.value<=width.value)return
  event.preventDefault()
  pane.value.scrollLeft+=event.deltaY*(event.deltaMode===1?step.value:1)
}
let observer
onMounted(()=>{
  reveal()
  observer=new ResizeObserver(reveal)
  observer.observe(pane.value)
})
onBeforeUnmount(()=>observer.disconnect())
watch(()=>props.index,reveal)
</script>

<template>
  <div class="preview-strip" role="group" aria-label="图片缩略图">
    <button type="button" class="strip-page" aria-label="向前滚动缩略图" title="向前滚动缩略图"
      :disabled="left<=0" @click="page(-1)"><ArrowLeft width="17" height="17"/></button>
    <div ref="pane" class="strip-pane" @scroll.passive="left=$event.target.scrollLeft" @wheel="wheel">
      <div class="strip-track" :style="{width:total+'px',paddingLeft:start*step+'px','--tile-width':step+'px'}">
        <button v-for="(item,i) in visible" :key="start+i" type="button" class="strip-tile"
          :aria-label="'查看第 '+(start+i+1)+' 张：'+item.title" :title="item.title"
          :aria-current="start+i===index?'true':undefined" :tabindex="start+i===index?0:-1"
          @click="emit('select',start+i)">
          <img v-if="source(item.path)" :src="source(item.path)" alt="" draggable="false" decoding="async"/>
          <span v-else class="strip-placeholder"><Picture width="17" height="17"/></span>
          <span class="strip-caption">{{item.file?(start+i+1)+' · '+item.title:'图 '+(start+i+1)}}</span>
        </button>
      </div>
    </div>
    <button type="button" class="strip-page" aria-label="向后滚动缩略图" title="向后滚动缩略图"
      :disabled="left+width>=total-1" @click="page(1)"><ArrowRight width="17" height="17"/></button>
  </div>
</template>

<style scoped>
.preview-strip{display:flex;align-items:center;gap:4px;flex:none;padding:6px 8px 4px;background:var(--soft);border-top:1px solid var(--border)}
button{color:var(--muted);background:transparent;border:0;padding:0}
.strip-page{display:grid;place-items:center;flex:none;width:28px;height:48px}
.strip-page:disabled{visibility:hidden}
.strip-pane{min-width:0;flex:1;overflow-x:auto;overflow-y:hidden;overscroll-behavior:contain;overflow-anchor:none;scrollbar-width:thin}
.strip-track{display:flex;box-sizing:border-box;margin:auto}
.strip-tile{display:flex;flex-direction:column;align-items:center;flex:none;width:calc(var(--tile-width) - 8px);margin:0 4px;
  padding:2px;border:1px solid var(--border);background:var(--surface);outline-offset:-3px}
.strip-tile:is(:hover,:focus-visible,[aria-current]){border-color:var(--accent-text);color:var(--accent-text)}
.strip-tile[aria-current]{box-shadow:inset 0 0 0 1px var(--accent-text);background:var(--accent-soft)}
.strip-tile[aria-current] .strip-caption{background:var(--accent-text);color:var(--surface)}
.strip-tile img,.strip-placeholder{display:grid;place-items:center;width:100%;height:clamp(32px,6.5dvh,64px);object-fit:contain;background:#fff}
.strip-placeholder{background:var(--soft)}
.strip-caption{width:100%;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;font-size:var(--font-caption);line-height:19px;font-variant-numeric:tabular-nums}
@container (max-width:520px){
  .preview-strip{padding-inline:2px;gap:0}
  .strip-page{width:24px}
  .strip-tile img,.strip-placeholder{height:42px}
}
</style>
