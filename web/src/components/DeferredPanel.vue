<script setup>
// 首次接近视口才请求整表统计，挂载后保留已选字段、筛选器和滚动位置。
import {onBeforeUnmount,onMounted,ref} from 'vue'
defineProps({label:String})
const ready=ref(!window.IntersectionObserver)
const anchor=ref(null)
let observer
onMounted(()=>{
  if(ready.value)return
  observer=new IntersectionObserver(entries=>{
    if(entries.some(entry=>entry.isIntersecting)){
      observer.disconnect()
      ready.value=true
    }
  },{rootMargin:'120px 0px'})
  observer.observe(anchor.value)
})
onBeforeUnmount(()=>observer?.disconnect())
</script>

<template>
  <slot v-if="ready"/>
  <section v-else ref="anchor" class="panel" :aria-label="label"><h2>{{label}}</h2></section>
</template>

