<script setup>
import {useFieldLabels} from '../use-field-labels'
import { computed, inject, ref, watch } from 'vue'
import DataTable from './DataTable.vue'
import ReportImage from './ReportImage.vue'
const {fieldLabel}=useFieldLabels()
const {reportLabel}=inject('targetLabels',{reportLabel:name=>name})
const props=defineProps({job:String,feature:String,dataset:String,tables:Array,tableHeaders:Object,images:Array})
const prefix=computed(()=>props.dataset+' / '+props.feature+' / ')
const tables=computed(()=>props.tables.filter(([name])=>name.startsWith(prefix.value)))
const plots=computed(()=>props.images.filter(img=>img.title.startsWith(prefix.value)))
const table=ref(''),plot=ref('')
watch(tables,val=>{table.value=val[0]?.[0]||''},{immediate:true})
watch(plots,val=>{plot.value=val[0]?.file||''},{immediate:true})
const rows=computed(()=>tables.value.find(([key])=>key===table.value)?.[1]||[])
const image=computed(()=>plots.value.find(img=>img.file===plot.value))
</script>
<template><section class="variable-section"><h3>{{fieldLabel(feature)}}</h3>
  <el-select v-if="tables.length>1" v-model="table" aria-label="选择分箱表"><el-option v-for="([name]) in tables" :key="name" :value="name" :label="reportLabel(name.slice(prefix.length))"/></el-select>
  <DataTable data-assistant-stats continuous :rows="rows" :report-headers="tableHeaders?.[table]"/>
  <el-select v-if="plots.length>1" v-model="plot" filterable aria-label="选择变量图表"><el-option v-for="img in plots" :key="img.file" :value="img.file" :label="reportLabel(img.title.slice(prefix.length))"/></el-select>
  <ReportImage v-if="image" lazy :key="image.file" :job="job" :file="image.file" :title="reportLabel(image.title.slice(prefix.length))"/>
</section></template>
<style scoped>.variable-section{min-width:0;border-top:1px solid var(--border);padding:10px 0}.variable-section :deep(.el-select){max-width:360px}</style>
