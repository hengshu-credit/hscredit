<script setup>
import {computed,ref,watch} from 'vue'

const props=defineProps({names:{type:Array,required:true},placeholder:String})
const viewport=ref(null)
// 共用一个文本节点，让浏览器按可用宽度连续排版，避免按字段数强制换行。
const text=computed(()=>props.names.join('、'))
watch(text,()=>{if(viewport.value)viewport.value.scrollTop=0})
function page(direction){
  const box=viewport.value
  if(!box)return
  const style=getComputedStyle(box)
  const visible=box.clientHeight-parseFloat(style.paddingTop)-parseFloat(style.paddingBottom)
  const line=parseFloat(style.lineHeight)
  box.scrollBy(0,direction*Math.max(1,Math.floor(visible/line))*line)
}
defineExpose({page})
</script>
<template>
  <span ref="viewport" class="selected-names">
    <span v-if="!names.length" class="muted">{{placeholder}}</span>
    <template v-else>{{text}}</template>
  </span>
</template>
<style scoped>
.selected-names{display:block;flex:1;min-width:0;max-height:80px;overflow:auto;overscroll-behavior:contain;text-align:left;white-space:normal;overflow-wrap:anywhere;line-height:20px;font-size:var(--font-body)}
.selected-names>.muted{line-height:inherit}
</style>
