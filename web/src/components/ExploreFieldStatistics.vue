<script setup>
import {computed,inject,ref,shallowRef,watch} from 'vue'
import {api} from '../api'
import {fieldSummaryTable} from '../exploration-chart'
import {useFieldLabels,useTargetLabels} from '../use-field-labels'
import {groupedFieldTable} from '../grouped-distribution'
import {profileValue} from '../column-profile'
import DataTable from './DataTable.vue'

const props=defineProps({view:{type:Object,required:true},psi:Object,parameters:Object})
const dataset=inject('fieldPickerDataset',ref(null))
const dictionaryVersion=computed(()=>dataset.value?.dictionary_revision||0)
const fields=computed(()=>props.view.interaction.axes.map(axis=>axis.name))
const {fieldLabel}=useFieldLabels()
const group=computed(()=>props.view.interaction.target)
const targetNames=computed(()=>(props.view.interaction.target_counts||[]).map(row=>row['标签']))
const response=shallowRef(null), loading=ref(false), error=ref(''), retry=ref(0)
const requestKey=computed(()=>{
  const p=props.view.preview
  if(!p)return ''
  return JSON.stringify([p.datasetId,{revision:p.body.revision,features:[...fields.value].sort(),labels:p.body.labels,
    group:p.body.group,group_time:p.body.group_time,
    psi_dataset:props.psi||null,library_params:props.parameters||{}},dictionaryVersion.value])
})
watch([requestKey,retry],async([key],_,cleanup)=>{
  error.value=''
  loading.value=false
  if(!key||key===response.value?.key)return
  const [id,body,version]=JSON.parse(key)
  const context={id,revision:body.revision,version,order:[...fields.value],labels:body.labels,names:targetNames.value}
  const controller=new AbortController()
  cleanup(()=>controller.abort())
  loading.value=true
  try{
    const data=await api('/datasets/'+encodeURIComponent(id)+'/field-summary',{method:'POST',body:JSON.stringify(body),signal:controller.signal})
    if(!controller.signal.aborted)response.value={key,data,...context}
  }catch(e){if(!controller.signal.aborted)error.value=e.message}
  finally{if(!controller.signal.aborted)loading.value=false}
},{immediate:true})
const displayed=computed(()=>{
  if(props.view.job)return {data:props.view,order:fields.value,labels:props.view.job.config}
  const last=response.value,p=props.view.preview
  if(!last||last.id!==p?.datasetId||last.revision!==p.body.revision||last.version!==dictionaryVersion.value||
    (group.value||last.data.grouped_summary)&&last.key!==requestKey.value)return null
  return last.key===requestKey.value?{...last,order:fields.value}:last
})
const {targetLabel,reportLabel}=useTargetLabels(()=>displayed.value?.labels||props.view.preview?.body.labels)
const scope=computed(()=>{
  if(props.view.job)return '完整分析样本 · 任务统计'
  const names=displayed.value?.names||targetNames.value
  return '全样本 · '+(names.length?names.map(targetLabel).join('、'):'无标签')
})
const source=computed(()=>fieldSummaryTable(displayed.value?.data,displayed.value?.order||[],reportLabel))
const byGroup=computed(()=>groupedFieldTable(source.value,displayed.value?.data.grouped_summary||[]))
</script>
<template>
  <section class="panel explore-summary-panel" aria-labelledby="field-statistics-title" :aria-busy="loading">
    <header class="panel-heading"><h2 id="field-statistics-title">基础字段统计</h2><div class="summary-actions"><span class="muted" role="status">{{loading?'正在计算… · ':''}}{{scope}}</span><slot/></div></header>
    <p v-if="error" role="alert">{{error}} <el-button link type="primary" @click="retry++">重新加载</el-button></p>
    <DataTable data-assistant-stats compact header-filters v-if="displayed" :rows="source.rows" :column-groups="source.columns" :format-value="profileValue" aria-label="所选字段统计对比"/>
  </section>
  <section v-if="group" class="panel explore-summary-panel grouped-statistics" aria-labelledby="group-statistics-title" :aria-busy="loading">
    <header class="panel-heading">
      <h2 id="group-statistics-title">分组字段统计</h2>
      <span class="muted">按 {{fieldLabel(group)}} 分组 · 全样本</span>
    </header>
    <p v-if="loading" role="status" class="muted">正在计算各组统计…</p>
    <DataTable data-assistant-stats v-else-if="displayed?.data.grouped_summary" compact header-filters total-key="分组标签"
      :rows="byGroup.rows" :column-groups="byGroup.columns" :format-value="profileValue" aria-label="字段分组统计明细"/>
    <p v-else-if="!error" class="muted">本次结果未保存分组统计，请重新运行分析。</p>
  </section>
</template>
<style scoped>
.summary-actions{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
.explore-summary-panel{min-width:0}
.explore-summary-panel header{flex-wrap:wrap;gap:6px 16px}
</style>
