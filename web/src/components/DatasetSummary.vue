<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {useFieldLabels,useTargetLabels} from '../use-field-labels'
import {fieldSummaryColumns} from '../exploration-chart'
import {computed,ref,watch} from 'vue'
import {api} from '../api'
import DataTable from './DataTable.vue'

const {datasetLabel}=useDatasetLabels()
const props=defineProps({dataset:{type:Object,required:true},config:{type:Object,required:true}})
const {conditionLabel}=useFieldLabels(undefined,()=>props.dataset)
const {targetLabel}=useTargetLabels(()=>props.dataset.target_definition,()=>props.dataset)
const result=ref(null),error=ref(''),retry=ref(0)
const scope=computed(()=>{
  if(!props.dataset.target_definition)return '无标签'
  const {conditions,primary,draft}=props.config
  const name=draft.mode==='dict'?primary:conditionLabel(primary)
  return conditions.length>1?name+'（主标签，共 '+conditions.length+' 个口径）':name
})
const columns=computed(()=>{
  const columns=fieldSummaryColumns(result.value)
  columns[0]={...columns[0],label:'特征名',minWidth:184}
  return columns.map(col=>col.children&&!['统计详情','分布详情'].includes(col.label)
    ?{...col,key:col.label,label:targetLabel(col.label)}:col)
})
// 同一数据版本可修改或继承新的目标定义。只在当前数据集的实际定义变化时刷新。
watch([()=>props.dataset.id,()=>props.dataset.revision||1,()=>props.dataset.dictionary_revision||0,
  ()=>JSON.stringify(props.dataset.target_definition),retry],async ([id,revision],_,onCleanup)=>{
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
    <div class="panel-heading"><h2>字段概况</h2><span class="muted">{{datasetLabel(dataset)}} · {{scope}}</span></div>
    <DataTable data-assistant-stats v-if="result" field-filters :rows="result.summary" :column-groups="columns"/>
    <div v-else-if="error" role="alert">{{error}} <el-button link type="primary" @click="retry++">重试</el-button></div>
    <p v-else class="muted" role="status">正在读取字段概况…</p>
  </section>
</template>
<style scoped>
.panel-heading .muted{overflow-wrap:anywhere}
.data-table{--fixed-column-width:184px}
</style>
