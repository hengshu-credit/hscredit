<script setup>
import {useFieldLabels} from '../use-field-labels'
import { computed, inject, ref, watch } from 'vue'
import DataTable from './DataTable.vue'
import StrategyBinTables from './StrategyBinTables.vue'
import ReportImage from './ReportImage.vue'
import {chartImages} from '../use-image'
const {fieldLabel}=useFieldLabels()
const {reportLabel}=inject('targetLabels',{reportLabel:name=>name})
const props=defineProps({job:String,feature:String,dataset:String,tables:Array,tableHeaders:Object,images:Array,binTables:Array,amountLabel:String})
const prefix=computed(()=>props.dataset+' / '+props.feature+' / ')
const tables=computed(()=>props.tables.filter(([name])=>name.startsWith(prefix.value)&&!(props.binTables?.length&&name===prefix.value+'金额口径分箱表')))
const plots=computed(()=>props.images.filter(img=>img.title.startsWith(prefix.value)))
const table=ref(''),plot=ref('')
watch(tables,val=>{table.value=val[0]?.[0]||''},{immediate:true})
watch(plots,val=>{plot.value=val[0]?.file||''},{immediate:true})
const rows=computed(()=>tables.value.find(([key])=>key===table.value)?.[1]||[])
const charts=computed(()=>chartImages(props.job,plots.value,title=>reportLabel(title.slice(prefix.value.length))))
const imageIndex=computed(()=>charts.value.findIndex(img=>img.file===plot.value))
</script>
<template><section class="variable-section"><h3>{{fieldLabel(feature)}}</h3>
  <el-select v-if="tables.length>1" v-model="table" aria-label="选择分箱表"><el-option v-for="([name]) in tables" :key="name" :value="name" :label="reportLabel(name.slice(prefix.length))"/></el-select>
  <StrategyBinTables v-if="binTables?.length&&table===prefix+'单变量分箱表'" :label="fieldLabel(feature)+'的单变量分箱表'" :tables="binTables" :amount-label="amountLabel"/>
  <DataTable v-else data-assistant-stats continuous :rows="rows" :report-headers="tableHeaders?.[table]"/>
  <el-select v-if="charts.length>1" v-model="plot" filterable aria-label="选择变量图表"><el-option v-for="img in charts" :key="img.file" :value="img.file" :label="img.title"/></el-select>
  <ReportImage v-if="imageIndex>=0" lazy :images="charts" :index="imageIndex" @select="plot=charts[$event].file"/>
</section></template>
<style scoped>.variable-section{min-width:0;border-top:1px solid var(--border);padding:10px 0}.variable-section :deep(.el-select){max-width:360px}</style>
