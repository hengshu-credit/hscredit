<script setup>
import {computed,nextTick,shallowRef,ref,watch} from 'vue'
import {Setting} from '@element-plus/icons-vue'
import {binMetrics,binValue,gridRows,mergedBins,pairViews} from '../pair-binning'
import {useFieldLabels} from '../use-field-labels'
import PairDataTable from './PairDataTable.vue'
import ChartFrame from './ChartFrame.vue'
import ExploreChartGrid from './ExploreChartGrid.vue'
import PairFeaturePanels from './PairFeaturePanels.vue'
import StrategyBinTables from './StrategyBinTables.vue'

const props=defineProps({features:Array,grid:Array,merged:Array,clip:Number,marginals:Array,tables:Array,amountLabel:String})
const {fieldLabel}=useFieldLabels()
const metric=ref('全部'),hover=shallowRef(null),heading=ref(null)
const detail=computed(()=>gridRows(props.grid))
const summary=computed(()=>props.merged?.length?props.merged:mergedBins(detail.value,props.clip))
const view=computed(()=>pairViews(detail.value,metric.value))
const overview=computed(()=>view.value.active==='全部'&&view.value.charts.length>1)
const firstChart=computed(()=>view.value.charts[0])
const columns=ref(3),grids=ref({}),sizes=ref({features:{}})
const chartHeight=computed(()=>{
  const rows=firstChart.value?.y.length||0
  return Math.min(520,Math.max(232,overview.value?54+rows*36:64+rows*44))
})
function resetLayout(){
  columns.value=3
  grids.value={}
  sizes.value={features:{}}
}
const rowName=computed(()=>fieldLabel(props.features[0])),columnName=computed(()=>fieldLabel(props.features[1]))
const column=(key,label=key,minWidth=100)=>({key,label,minWidth})
const stats=binMetrics.map(key=>column(key,key,key==='分档WOE值'?112:94))
const regionColumns=[column('分箱','二维分箱',88),column('分箱标签','合并分箱区间',318),...stats]
const cellColumns=[column('分箱','网格编号',88),column('二维分箱','二维分箱',88),column('分箱标签','网格区间',235),...stats]
watch(()=>props.grid,()=>{metric.value='全部';hover.value=null})
async function selectMetric(key){
  hover.value=null
  metric.value=key
  await nextTick()
  if(heading.value?.getBoundingClientRect().top<0)heading.value.scrollIntoView({block:'start'})
}
function shade(value,bound){
  if(value==null)return {}
  const ratio=bound?Math.sqrt(Math.abs(value)/bound):0
  return {'--tone':value<0?'var(--chart-good)':'var(--chart-bad)','--intensity':(4+ratio*58)+'%'}
}
</script>

<template>
  <div class="pair-binning">
    <div ref="heading" class="bin-heading">
      <h3>2D 分箱图</h3>
      <div class="bin-actions">
        <el-radio-group :model-value="view.active" size="small" aria-label="二维分箱着色指标" @change="selectMetric">
          <el-radio-button value="全部">全部</el-radio-button>
          <el-radio-button v-for="key in view.metrics" :key="key" :value="key">{{key}}</el-radio-button>
        </el-radio-group>
        <el-popover trigger="click" placement="bottom-end" :width="292">
          <template #reference><el-button :icon="Setting">布局与显示</el-button></template>
          <div class="layout-settings">
            <label v-if="overview">每行图表数<el-radio-group v-model="columns" size="small" aria-label="每行图表数">
              <el-radio-button v-for="n in [1,2,3]" :key="n" :value="n">{{n}} 列</el-radio-button>
            </el-radio-group></label>
            <p>拖动分隔条调整列宽或行高，拖动右下角单独调整图表大小。双击可恢复默认尺寸。</p>
            <el-button size="small" @click="resetLayout">恢复默认布局</el-button>
          </div>
        </el-popover>
      </div>
    </div>
    <ExploreChartGrid v-if="firstChart" :key="view.active" v-model="grids[view.active]" :items="view.charts" :columns="columns"
        :heights="[chartHeight]" class="matrix-grid" :class="{overview,'three-columns':columns===3}" v-slot="{item:chart}">
      <ChartFrame v-model="sizes[overview?'grid:'+columns+':'+chart.key:chart.key]" class="matrix-frame" :label="chart.key">
        <div class="matrix-panel">
          <div data-assistant-stats class="matrix-scroll" tabindex="0" role="region" :aria-label="'二维分箱图 · '+chart.key"
              @keydown.enter.self="overview&&selectMetric(chart.key)" @mouseleave="hover=null" @scroll="hover=null">
            <table :style="{'--cols':chart.x.length}" @click="overview&&selectMetric(chart.key)">
              <thead>
                <tr>
                  <th class="axis metric-name">{{chart.key}}</th>
                  <th :colspan="chart.x.length" :title="columnName">{{columnName}}</th>
                </tr>
                <tr>
                  <th class="axis" :title="rowName">{{rowName}}</th>
                  <th v-for="x in chart.x" :key="x.id" :title="x.label">{{x.label}}</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="(line,i) in chart.matrix" :key="chart.y[i].id">
                  <th :title="chart.y[i].label">{{chart.y[i].label}}</th>
                  <td v-for="(cell,j) in line" :key="chart.x[j].id" :class="[cell.edges,{empty:cell.value==null,active:hover===cell.row,dim:hover?.二维分箱>=0&&hover.二维分箱!==cell.region}]"
                      :style="shade(cell.value,chart.bound)" @mouseenter="hover=cell.row" @mouseleave="hover=null">
                    <small v-if="cell.first">#{{cell.region}}</small>{{binValue(chart.key,cell.value)}}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </ChartFrame>
    </ExploreChartGrid>
    <div v-if="firstChart" class="matrix-note muted" role="status">
      <template v-if="hover">
        <span>{{hover.分箱标签}}</span><span>二维分箱 {{binValue('二维分箱',hover.二维分箱)}}</span>
        <span>样本数 {{binValue('样本总数',hover.样本总数)}}</span><span>坏样本率 {{binValue('坏样本率',hover.坏样本率)}}</span>
        <span>LIFT {{binValue('LIFT值',hover.LIFT值)}}</span>
      </template>
      <template v-else>轮廓和编号表示合并后的分箱，无样本的格子显示「—」。{{overview?'点击任意图单独查看。':'格内显示'+firstChart.key+'。'}}</template>
    </div>
    <PairFeaturePanels v-if="marginals?.length===2" v-model:sizes="sizes.features" :marginals="marginals" :grid="detail" :tables="tables" :amount-label="amountLabel"/>
    <section aria-label="合并分箱表">
      <h3>合并分箱表 <span class="muted">{{summary.length}} 个分箱</span></h3>
      <StrategyBinTables v-if="tables?.length" v-model="sizes.summary" label="合并分箱表" :tables="tables" :amount-label="amountLabel"/>
      <PairDataTable v-else v-model="sizes.summary" label="合并分箱表" continuous :rows="summary" :column-groups="regionColumns" :format-value="binValue" :show-tools="summary.length>10" :height="380"/>
    </section>
    <section aria-label="逐格明细表">
      <h3>逐格明细表 <span v-if="firstChart" class="muted">{{firstChart.y.length}} 行 × {{firstChart.x.length}} 列{{detail.some(r=>r.分箱===-2)?'，另含特殊值箱':''}}</span></h3>
      <StrategyBinTables v-if="tables?.length" v-model="sizes.detail" label="逐格明细表" :tables="tables" part="grid" :amount-label="amountLabel" :height="420"/>
      <PairDataTable v-else v-model="sizes.detail" label="逐格明细表" continuous :rows="detail" :column-groups="cellColumns" :format-value="binValue" :height="420"/>
    </section>
  </div>
</template>

<style scoped>
.pair-binning{min-width:0;container-type:inline-size;--axis-width:148px;--cell-width:132px}
.bin-heading,.matrix-note{display:flex;align-items:center;flex-wrap:wrap;gap:8px 16px}
.bin-heading{justify-content:space-between;margin:14px 0 10px}
.bin-actions,.layout-settings label{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.bin-actions :deep(.el-radio-button__inner),.bin-actions :deep(.el-button){height:var(--control-height)}
.layout-settings p{color:var(--muted);margin:8px 0 12px}
.pair-binning h3{font-size:var(--font-section);margin:0}
.pair-binning section h3{margin:18px 0 10px}
.pair-binning .muted{font-weight:400;font-size:var(--font-caption)}
.pair-binning h3 span{margin-left:8px}
/* 三列两行时，竖向手柄的中心恰好落在横向分隔条上。 */
.matrix-grid.three-columns :deep(.split-handle.col){z-index:2}
.matrix-frame{width:100%;--chart-height:var(--plot-height)}
.matrix-panel{container-type:inline-size;display:flex;flex-direction:column;min-width:0;height:100%;border:1px solid var(--line-soft)}
.overview .matrix-panel:hover{border-color:var(--accent-text)}
.metric-name{color:var(--accent-text)}
.overview table{cursor:zoom-in;--axis-width:clamp(70px,30cqi,124px);--cell-width:66px;font-size:var(--font-caption)}
.overview th{height:26px}
.overview td{height:36px;padding:8px 2px 0}
.overview td small{line-height:1;left:3px;top:3px}
.matrix-scroll{overflow:auto;flex:1;min-height:0;isolation:isolate}
table{table-layout:fixed;width:100%;height:100%;min-width:calc(var(--axis-width) + var(--cols)*var(--cell-width));border-spacing:0;text-align:center;font-size:var(--font-body);font-variant-numeric:tabular-nums}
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
@container (max-width:640px){table{--axis-width:108px}}
@container (max-width:300px){.overview table{--axis-width:70px;--cell-width:62px}}
</style>
