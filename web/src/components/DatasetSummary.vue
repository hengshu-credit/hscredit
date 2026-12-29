<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {computed,ref,watch} from 'vue'
import {api} from '../api'
import DataTable from './DataTable.vue'

const {datasetLabel}=useDatasetLabels()
const props=defineProps({dataset:{type:Object,required:true}})
const result=ref(null),error=ref(''),retry=ref(0)
const columns=computed(()=>result.value?.summary_columns?.map(c=>c.label==='特征名'?{...c,fixed:'left',minWidth:184}:c))
watch([()=>props.dataset.id,()=>props.dataset.revision||1,()=>props.dataset.dictionary_revision||0,retry],async ([id,revision],_,onCleanup)=>{
  const controller=new AbortController()
  onCleanup(()=>controller.abort())
  result.value=null
  error.value=''
  try{
    const summary=await api(`/datasets/${id}/summary?revision=${revision}`,{signal:controller.signal})
    if(!controller.signal.aborted)result.value=summary
  }catch(e){
    if(!controller.signal.aborted)error.value=e.message
  }
},{immediate:true})
</script>

<template>
  <section class="panel" aria-label="字段概况" :aria-busy="!result&&!error">
    <div class="panel-heading"><h2>字段概况</h2><span class="muted">{{datasetLabel(dataset)}} · 无标签</span></div>
    <DataTable data-assistant-stats v-if="result" field-filters :rows="result.summary" :column-groups="columns"/>
    <div v-else-if="error" role="alert">{{error}} <el-button link type="primary" @click="retry++">重试</el-button></div>
    <p v-else class="muted" role="status">正在读取字段概况…</p>
  </section>
</template>
