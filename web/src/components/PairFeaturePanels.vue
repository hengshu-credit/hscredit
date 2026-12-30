<script setup>
import {computed,ref} from 'vue'
import {useFieldLabels} from '../use-field-labels'
import {binMetrics,binValue,gridRows,jointDistribution} from '../pair-binning'
import {distributionRows,fieldChart} from '../explore-formats'
import {strategyChart} from '../strategy-preview'
import Chart from './Chart.vue'
import ChartFrame from './ChartFrame.vue'
import PairDataTable from './PairDataTable.vue'
import StrategyBinTables from './StrategyBinTables.vue'

const props=defineProps({marginals:{type:Array,required:true},grid:{type:Array,required:true},tables:Array,amountLabel:String})
const sizes=defineModel('sizes',{type:Object,default:()=>({})})
const {fieldLabel}=useFieldLabels()
const mode=ref('bins')
const column=(key,minWidth=100,label=key)=>({key,label,minWidth})
const binColumns=[column('分箱',80),column('分箱标签',168),...binMetrics.map(key=>column(key))]
const rawColumns=[column('区间',180),...['样本数','占比（%）','好样本','坏样本','坏样本率（%）'].map(key=>column(key,110))]
const jointColumns=computed(()=>[
  column('特征1标签',184,'特征 1 · '+fieldLabel(props.marginals[0].feature)),
  column('特征2标签',184,'特征 2 · '+fieldLabel(props.marginals[1].feature)),
  ...binColumns.slice(2,7),
])
const observed=computed(()=>props.grid.filter(row=>row.样本总数>0))
const joint=computed(()=>jointDistribution(props.grid))
const outside=computed(()=>observed.value.filter(row=>row.分箱<0).reduce((n,row)=>n+row.样本总数,0))
const panels=computed(()=>props.marginals.map(dist=>{
  const raw=mode.value==='raw'
  const rows=raw?distributionRows(dist):gridRows(dist.rows)
  const format=dist.kind==='category'?'rank':dist.kind==='date'?'line':'bar'
  const option=raw?fieldChart(dist,format):strategyChart(rows,'single')
  return {dist,rows,option,title:fieldLabel(dist.feature),height:raw&&format==='rank'?Math.max(280,rows.length*23+60):280}
}))
function rawValue(key,value){
  if(value==null)return '—'
  if(key.endsWith('（%）'))return value.toFixed(2)+'%'
  return typeof value==='number'?value.toLocaleString():value
}
</script>

<template>
  <section class="pair-features" aria-label="二维分箱特征分布">
    <header>
      <h3>特征分布</h3>
      <el-radio-group size="small" v-model="mode" aria-label="特征分布视图">
        <el-radio-button value="bins">单特征分箱</el-radio-button>
        <el-radio-button value="raw">原始分布</el-radio-button>
        <el-radio-button value="joint">联合分布</el-radio-button>
      </el-radio-group>
    </header>
    <template v-if="mode==='joint'">
      <p class="muted">横轴为特征 2 的分箱，按特征 1 的分箱堆叠。<template v-if="outside">另有 {{outside.toLocaleString()}} 条特殊值或未分配样本，仅计入下表。</template></p>
      <ChartFrame v-model="sizes.joint" label="联合分布"><Chart :option="joint" aria-label="两个特征的分箱联合分布"/></ChartFrame>
      <PairDataTable v-model="sizes.jointTable" label="联合分布统计" :rows="observed" :column-groups="jointColumns" :format-value="binValue"/>
    </template>
    <div v-else class="pair-columns" :class="{'full-bins':mode==='bins'&&tables?.length}">
      <article v-for="({dist,title,option,rows,height},i) in panels" :key="dist.feature" :aria-label="title+'的特征分布'">
        <h4 :title="title">特征 {{i+1}} · {{title}}</h4>
        <p class="muted">有效 {{dist.valid.toLocaleString()}} · 缺失 {{dist.missing.toLocaleString()}}<template v-if="dist.invalid"> · 无效 {{dist.invalid.toLocaleString()}}</template> · 唯一值 {{dist.unique.toLocaleString()}}</p>
        <ChartFrame v-model="sizes[mode+i]" :label="title" :style="{'--chart-height':height+'px'}"><Chart :option="option" :aria-label="title+(mode==='bins'?'的单特征分箱':'的原始分布')"/></ChartFrame>
        <StrategyBinTables v-if="mode==='bins'&&tables?.length" v-model="sizes[mode+i+'Table']" :tables="tables" :part="i"
          :amount-label="amountLabel" :label="title+'的单特征分箱表'" :height="310"/>
        <PairDataTable v-else v-model="sizes[mode+i+'Table']" :key="mode" continuous :rows="rows" :column-groups="mode==='bins'?binColumns:rawColumns" :format-value="mode==='bins'?binValue:rawValue"
          :show-tools="rows.length>10" :height="310" :label="title+(mode==='bins'?'的单特征分箱表':'的原始分布表')"/>
      </article>
    </div>
  </section>
</template>

<style scoped>
.pair-features{min-width:0;container-type:inline-size;margin-top:16px}
header{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:10px}
.pair-features header h3,h4{margin:0;font-size:var(--font-section);overflow-wrap:anywhere}
.pair-columns{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
article{min-width:0;padding:12px;border:1px solid var(--border)}
p{margin:6px 0 10px;font-size:var(--font-caption)}
.chart-area{margin-bottom:10px}
@container (max-width:880px){.pair-columns{grid-template-columns:1fr}}
@container (max-width:1380px){.pair-columns.full-bins{grid-template-columns:1fr}}
</style>
