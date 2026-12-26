<script setup>
import {computed,ref,watch} from 'vue'
import {runningStatuses} from '../exploration'
import {taskElapsed} from '../task-center'

const props=defineProps({job:{type:Object,required:true}})
const now=ref(Date.now())
const label=computed(()=>taskElapsed(props.job,now.value))
// 仅让活动任务的计时文字每秒刷新，避免重绘整张表和日志。
watch(()=>runningStatuses.includes(props.job.status),(active,_,cleanup)=>{
  if(!active)return
  now.value=Date.now()
  const timer=setInterval(()=>{if(!document.hidden)now.value=Date.now()},1000)
  cleanup(()=>clearInterval(timer))
},{immediate:true})
</script>
<template>
  <span v-if="label" class="muted"><slot/>{{label}}</span>
</template>
