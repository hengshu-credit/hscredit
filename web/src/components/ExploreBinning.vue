<script setup>
import {useFieldLabels,useTargetLabels} from '../use-field-labels'
import {computed, ref, watch} from 'vue'
import Chart from './Chart.vue'
import DataTable from './DataTable.vue'
import PairBinning from './PairBinning.vue'
const {fieldLabel}=useFieldLabels()

const props=defineProps({data:{type:Object,required:true},themeKey:String,labelConfig:Object})
const {targetLabel:conditionLabel}=useTargetLabels(()=>props.labelConfig)
const trendFeature=ref(''),trendLabel=ref(''),multiFeature=ref(''),multiLabel=ref(''),twoDLabel=ref('')

const trendItems=computed(()=>props.data?.trend?.items||[])
const multiItems=computed(()=>props.data?.multi_label?.items||[])
const twoDItems=computed(()=>props.data?.two_d||[])

watch(trendItems,items=>{
  if(!items.some(item=>item.feature===trendFeature.value))trendFeature.value=items[0]?.feature||''
  const labels=items.find(item=>item.feature===trendFeature.value)?.labels||[]
  if(!labels.some(item=>item.name===trendLabel.value))trendLabel.value=labels[0]?.name||''
},{immediate:true})
watch(multiItems,items=>{
  if(!items.some(item=>item.feature===multiFeature.value))multiFeature.value=items[0]?.feature||''
  const labels=items.find(item=>item.feature===multiFeature.value)?.labels||[]
  if(!labels.some(item=>item.name===multiLabel.value))multiLabel.value=labels[0]?.name||''
},{immediate:true})
watch(twoDItems,items=>{
  if(!items.some(item=>item.name===twoDLabel.value))twoDLabel.value=items[0]?.name||''
},{immediate:true})

const trendCurrent=computed(()=>{
  const item=trendItems.value.find(row=>row.feature===trendFeature.value)
  return item?.labels?.find(row=>row.name===trendLabel.value)||item?.labels?.[0]||null
})
const trendRows=computed(()=>{
  const rows=[]
  for(const panel of trendCurrent.value?.panels||[]){
    for(const row of panel.rows||[])rows.push({'分组或时间':panel.name,...row})
  }
  return rows
})
const trendChart=computed(()=>{
  const panels=trendCurrent.value?.panels||[]
  const bins=[...new Set(panels.flatMap(panel=>(panel.rows||[]).map(row=>String(row['分箱标签']??row['分箱']??''))))]
  return {semanticRole:'bad',tooltip:{trigger:'axis'},legend:{type:'scroll',top:0},grid:{left:70,right:24,top:38,bottom:60},xAxis:{type:'category',data:panels.map(panel=>panel.name),axisLabel:{rotate:panels.length>8?28:0}},yAxis:{type:'value',name:'坏样本率',min:0,max:1,axisLabel:{formatter:value=>(value*100).toFixed(0)+'%'}},series:bins.map(bin=>({name:bin,type:'line',showSymbol:panels.length<=24,data:panels.map(panel=>{const row=(panel.rows||[]).find(value=>String(value['分箱标签']??value['分箱']??'')===bin);return row?.['坏样本率']??null})}))}
})

const multiCurrent=computed(()=>multiItems.value.find(row=>row.feature===multiFeature.value)||null)
const multiRows=computed(()=>{
  const rows=[]
  for(const label of multiCurrent.value?.labels||[]){
    for(const row of label.rows||[])rows.push({'标签':label.name,...row})
  }
  return rows
})
const multiChart=computed(()=>{
  const labels=multiCurrent.value?.labels||[]
  const bins=[...new Set(labels.flatMap(label=>(label.rows||[]).map(row=>String(row['分箱标签']??row['分箱']??''))))]
  return {semanticRole:'bad',tooltip:{trigger:'axis'},legend:{type:'scroll',top:0},grid:{left:70,right:24,top:38,bottom:75},xAxis:{type:'category',data:bins,axisLabel:{rotate:bins.length>6?28:0}},yAxis:{type:'value',name:'坏样本率',min:0,max:1,axisLabel:{formatter:value=>(value*100).toFixed(0)+'%'}},series:labels.map(label=>({name:conditionLabel(label.name),type:'line',showSymbol:true,data:bins.map(bin=>{const row=(label.rows||[]).find(value=>String(value['分箱标签']??value['分箱']??'')===bin);return row?.['坏样本率']??null})}))}
})

const twoDCurrent=computed(()=>twoDItems.value.find(row=>row.name===twoDLabel.value)||twoDItems.value[0]||null)
const twoDRows=computed(()=>twoDCurrent.value?.rows||[])
</script>

<template>
  <section v-if="trendItems.length||multiItems.length||twoDItems.length" class="panel explore-binning" aria-label="分箱分析">
    <header class="panel-heading"><div><h2>分箱分析</h2><p class="muted">分箱统计沿用当前标签口径。趋势图按配置的时间频率或分组展示坏样本率。</p></div></header>
    <section v-if="trendItems.length" class="binning-block" aria-label="分箱趋势">
      <div class="binning-heading"><h3>变量分箱趋势</h3><div class="binning-controls"><el-select filterable v-model="trendFeature" aria-label="趋势字段"><el-option v-for="item in trendItems" :key="item.feature" :value="item.feature" :label="fieldLabel(item.feature)"/></el-select><el-select filterable v-model="trendLabel" aria-label="趋势标签"><el-option v-for="item in (trendItems.find(row=>row.feature===trendFeature)?.labels||[])" :key="item.name" :value="item.name" :label="conditionLabel(item.name)"/></el-select></div></div>
      <p class="muted">{{data.trend.date?'时间频率 '+data.trend.freq:''}}{{data.trend.date&&data.trend.group?' · ':''}}{{data.trend.group?'分组 '+data.trend.group:''}}</p>
      <Chart v-if="trendCurrent?.panels?.length" :option="trendChart" :theme-key="themeKey"/>
      <el-empty v-else description="当前口径没有可用的趋势面板"/>
      <DataTable data-assistant-stats continuous v-if="trendRows.length" :rows="trendRows" :height="260"/>
    </section>
    <section v-if="multiItems.length" class="binning-block" aria-label="多标签分箱">
      <div class="binning-heading"><h3>多标签分箱</h3><div class="binning-controls"><el-select filterable v-model="multiFeature" aria-label="多标签字段"><el-option v-for="item in multiItems" :key="item.feature" :value="item.feature" :label="fieldLabel(item.feature)"/></el-select></div></div>
      <Chart v-if="multiCurrent?.labels?.length" :option="multiChart" :theme-key="themeKey"/>
      <DataTable data-assistant-stats continuous v-if="multiRows.length" :rows="multiRows" :height="260"/>
    </section>
    <section v-if="twoDItems.length" class="binning-block" aria-label="二维分箱">
      <div class="binning-heading"><h3>二维分箱</h3><div class="binning-controls"><span class="muted">{{twoDCurrent?.features?.map(fieldLabel).join(' × ')}}</span><el-select filterable v-if="twoDItems.length>1" v-model="twoDLabel" aria-label="二维分箱标签"><el-option v-for="item in twoDItems" :key="item.name" :value="item.name" :label="conditionLabel(item.name)"/></el-select></div></div>
      <PairBinning v-if="twoDRows.length" :key="twoDCurrent.name" :features="twoDCurrent.features" :grid="twoDRows" :merged="twoDCurrent.merged_rows" :marginals="twoDCurrent.marginals"/>
      <el-alert v-else-if="twoDCurrent?.error" :title="twoDCurrent.error" type="error" :closable="false"/>
    </section>
  </section>
</template>

<style scoped>
.explore-binning{min-width:0}.binning-block{border-top:1px solid var(--line-soft);padding-top:14px;margin-top:16px}.binning-heading{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}.binning-heading h3{margin:0;font-size:var(--font-section)}.binning-controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.binning-controls .el-select{width:180px;max-width:100%}.binning-block>.chart{height:340px;margin:8px 0 12px}
</style>
