<script setup>
import {computed,shallowRef,ref} from 'vue'
import {binMetrics,binValue,gridRows,mergedBins,pairMatrix,pairMetrics} from '../pair-binning'
import {useFieldLabels} from '../use-field-labels'
import DataTable from './DataTable.vue'
import PairFeaturePanels from './PairFeaturePanels.vue'

const props=defineProps({features:Array,grid:Array,merged:Array,clip:Number,marginals:Array})
const {fieldLabel}=useFieldLabels()
const metric=ref('坏样本率'),hover=shallowRef(null)
const detail=computed(()=>gridRows(props.grid))
const summary=computed(()=>props.merged?.length?props.merged:mergedBins(detail.value,props.clip))
const chart=computed(()=>pairMatrix(detail.value,metric.value))
const metrics=computed(()=>pairMetrics.filter(key=>detail.value.some(row=>row[key]!=null)))
const rowName=computed(()=>fieldLabel(props.features[0])),columnName=computed(()=>fieldLabel(props.features[1]))
const column=(key,label=key,minWidth=100)=>({key,label,minWidth})
const stats=binMetrics.map(key=>column(key,key,key==='分档WOE值'?112:94))
const regionColumns=[column('分箱','二维分箱',88),column('分箱标签','合并分箱区间',318),...stats]
const cellColumns=[column('分箱','网格编号',88),column('二维分箱','二维分箱',88),column('分箱标签','网格区间',235),...stats]
const bound=computed(()=>Math.max(Math.abs(chart.value.min),chart.value.max))
function shade(value){
  if(value==null)return {}
  const ratio=bound.value?Math.sqrt(Math.abs(value)/bound.value):0
  return {'--tone':value<0?'var(--chart-good)':'var(--chart-bad)','--intensity':(4+ratio*58)+'%'}
}
</script>

<template>
  <div class="pair-binning">
    <div class="bin-heading">
      <h3>2D 分箱图</h3>
      <el-radio-group v-model="metric" size="small" aria-label="二维分箱着色指标">
        <el-radio-button v-for="key in metrics" :key="key" :value="key">{{key}}</el-radio-button>
      </el-radio-group>
    </div>
    <div data-assistant-stats class="matrix-scroll" tabindex="0" role="region" aria-label="二维分箱图" @mouseleave="hover=null" @scroll="hover=null">
      <table :style="{'--cols':chart.x.length}">
        <thead>
          <tr><th class="axis" :title="rowName" rowspan="2">{{rowName}}</th><th :colspan="chart.x.length" :title="columnName">{{columnName}}</th></tr>
          <tr><th v-for="x in chart.x" :key="x.id" :title="x.label">{{x.label}}</th></tr>
        </thead>
        <tbody>
          <tr v-for="(line,i) in chart.matrix" :key="chart.y[i].id">
            <th :title="chart.y[i].label">{{chart.y[i].label}}</th>
            <td v-for="(cell,j) in line" :key="chart.x[j].id" :class="[cell.edges,{empty:cell.value==null,active:hover===cell.row,dim:hover?.二维分箱>=0&&hover.二维分箱!==cell.region}]"
                :style="shade(cell.value)" @mouseenter="hover=cell.row" @mouseleave="hover=null">
              <small v-if="cell.first">#{{cell.region}}</small>{{binValue(metric,cell.value)}}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="matrix-note muted" role="status">
      <template v-if="hover">
        <span>{{hover.分箱标签}}</span><span>二维分箱 {{binValue('二维分箱',hover.二维分箱)}}</span>
        <span>样本数 {{binValue('样本总数',hover.样本总数)}}</span><span>坏样本率 {{binValue('坏样本率',hover.坏样本率)}}</span>
        <span>LIFT {{binValue('LIFT值',hover.LIFT值)}}</span>
      </template>
      <template v-else>轮廓和编号表示合并后的分箱，格内显示{{metric}}，无样本的格子显示「—」。</template>
    </div>
    <PairFeaturePanels v-if="marginals?.length===2" :marginals="marginals" :grid="detail"/>
    <section aria-label="合并分箱表">
      <h3>合并分箱表 <span class="muted">{{summary.length}} 个分箱</span></h3>
      <DataTable data-assistant-stats compact continuous :rows="summary" :column-groups="regionColumns" :format-value="binValue" :show-tools="summary.length>10" :height="380"/>
    </section>
    <section aria-label="逐格明细表">
      <h3>逐格明细表 <span class="muted">{{chart.y.length}} 行 × {{chart.x.length}} 列{{detail.some(r=>r.分箱===-2)?'，另含特殊值箱':''}}</span></h3>
      <DataTable data-assistant-stats compact continuous :rows="detail" :column-groups="cellColumns" :format-value="binValue" :height="420"/>
    </section>
  </div>
</template>

<style scoped>
.pair-binning{min-width:0;--axis-width:148px}
.bin-heading,.matrix-note{display:flex;align-items:center;flex-wrap:wrap;gap:8px 16px}
.bin-heading{justify-content:space-between;margin:14px 0 10px}
.pair-binning h3{font-size:var(--font-section);margin:0}
.pair-binning section h3{margin:18px 0 10px}
.pair-binning .muted{font-weight:400;font-size:var(--font-caption)}
.pair-binning h3 span{margin-left:8px}
.matrix-scroll{overflow:auto;max-height:520px;isolation:isolate;border:1px solid var(--line-soft)}
table{table-layout:fixed;width:100%;min-width:calc(var(--axis-width) + var(--cols)*132px);border-spacing:0;text-align:center;font-size:var(--font-body);font-variant-numeric:tabular-nums}
th,td{padding:0 5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
th{height:31px;background:var(--soft);font-size:var(--font-caption);font-weight:500}
thead{position:sticky;top:0;z-index:2}
thead tr:first-child th{background:var(--table-head);font-weight:600}
.axis{width:var(--axis-width)}
tbody th,.axis{position:sticky;left:0;z-index:1}
td{height:44px;position:relative;background:color-mix(in srgb,var(--tone) var(--intensity),var(--surface));box-shadow:inset 0 0 0 .5px var(--surface)}
td.empty{background:var(--soft);color:var(--muted)}
td.dim{opacity:.52}
td::after{content:"";position:absolute;inset:0;border:solid var(--accent-text);border-width:var(--t,0) var(--r,0) var(--b,0) var(--l,0);pointer-events:none}
td.top{--t:1px}td.right{--r:1px}td.bottom{--b:1px}td.left{--l:1px}
td.active{box-shadow:inset 0 0 0 2px var(--accent-text)}
td small{position:absolute;top:2px;left:5px;color:var(--accent-text);font-size:10px;font-weight:600}
.matrix-note{margin:7px 0 0;min-height:20px;overflow-wrap:anywhere}
@media(max-width:720px){.pair-binning{--axis-width:108px}}
</style>
