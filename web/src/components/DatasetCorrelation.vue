<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {useFieldLabels} from '../use-field-labels'
import {tooltipText} from '../chart-labels'
import {categoryLabels,chartMeasure} from '../chart-layout'
import TableFrame from './TableFrame.vue'
import HeightResizeHandle from './HeightResizeHandle.vue'
import {computed, inject, markRaw, ref, shallowRef, watch} from 'vue'
import {InfoFilled} from '@element-plus/icons-vue'
import {api} from '../api'
import {correlationAxes,correlationColor} from '../correlation-chart'
import {correlationTableLayout,heatmapLayout,useCorrelationViewport} from '../correlation-viewport'
import Chart from './Chart.vue'
import FieldSelect from './FieldSelect.vue'
const {fieldLabel}=useFieldLabels()

const {datasetLabel}=useDatasetLabels()
const props = defineProps({dataset:{type:Object,required:true}, themeKey:String})
const theme = inject('platformTheme')
// 刷新资产列表会替换元数据对象；相同字段顺序无需重置滚动位置和缓存。
const fieldNames = computed(previous => {
  const names = props.dataset.columns.map(field => field.name)
  return previous?.length === names.length && names.every((name,i) => previous[i] === name) ? previous : names
})
const kinds = computed(() => new Map(props.dataset.columns.map(field => [field.name,field.kind])))
const rows = ref([]), separateColumns = ref(null)
const separate = ref(false), view = ref('chart')
const rowFields = computed(() => rows.value.length ? rows.value : fieldNames.value)
const columnFields = computed(() => separate.value && separateColumns.value !== null
  ? (separateColumns.value.length ? separateColumns.value : fieldNames.value) : rowFields.value)
function changeMode(value) {
  if (value && separateColumns.value === null) separateColumns.value = [...rows.value]
  separate.value = value
}
const request = computed(() => rowFields.value.length && columnFields.value.length ? {
  path:`/datasets/${props.dataset.id}/correlation?revision=${props.dataset.revision || 1}`,
  rows:rowFields.value, columns:columnFields.value,
} : null)
const pane = ref(null), viewport = shallowRef(null), chartHeight = ref(null)
// 只在字段或可用宽度改变时量字，连续滚动时沿用同一格宽和坐标边距。
const rowLimit=computed(()=>Math.max(64,Math.min(220,Math.floor((viewport.value?.width||0)*.45))))
const measureText=chartMeasure()
const labels=computed(()=>({
  rows:categoryLabels(rowFields.value.map(fieldLabel),rowLimit.value,measureText),
  columns:categoryLabels(columnFields.value.map(fieldLabel),220,measureText),
}))
const layout = computed(() => {
  if (!viewport.value || !request.value) return null
  const rows=rowFields.value.length,columns=columnFields.value.length
  return view.value==='chart'?heatmapLayout(rows,columns,viewport.value,labels.value)
    :correlationTableLayout(rows,columns,viewport.value)
})
function sync() {
  const el = pane.value
  if (!el?.clientWidth || !el.clientHeight) return
  const {clientWidth:width,clientHeight:height,scrollLeft:left,scrollTop:top} = el
  // 热力图整格滚动，同一格内移动无需重绘画布。
  const side = layout.value?.side
  if (side && width===viewport.value.width && height===viewport.value.height &&
      Math.round(left/side)===layout.value.x.start && Math.round(top/side)===layout.value.y.start) return
  viewport.value = {width,height,left,top}
}
let anchor
function changeView(next) {
  const current = layout.value
  if (current) anchor = {
    column:current.side ? current.x.start : Math.floor(pane.value.scrollLeft/current.x.step),
    row:current.side ? current.y.start : Math.floor(pane.value.scrollTop/current.y.step),
  }
  view.value = next
}
watch(pane, (el,_,cleanup) => {
  if (!el) return
  if (anchor && layout.value) {
    const {side,x,y} = layout.value
    el.scrollTo(anchor.column*(side||x.step),anchor.row*(side||y.step))
    anchor = null
  }
  const observer = new ResizeObserver(sync)
  observer.observe(el)
  cleanup(() => observer.disconnect())
  sync()
}, {flush:'post'})
watch(request, () => {
  pane.value?.scrollTo(0,0)
  sync()
})
const {matrix,busy,error,retry} = useCorrelationViewport(request,layout,api)
const statusText = computed(() => {
  if (!request.value) return '暂无可分析字段'
  const size = `${rowFields.value.length} 行 × ${columnFields.value.length} 列`
  return busy.value ? size+' · 正在计算…' : size
})

function method(a,b) {
  const count = Number(kinds.value.get(a) === 'category') + Number(kinds.value.get(b) === 'category')
  return ['Pearson r','相关比 η','Cramér’s V'][count]
}
const display = value => value === undefined ? '…' : value === null ? '—' : value.toFixed(4)
const chart = computed(() => {
  const {rows,columns,values} = matrix.value
  // 每次滚动都生成新坐标数组，图表无需再逐格深度监听。
  const data = markRaw([])
  for (const [i,row] of values.entries()) {
    row.forEach((value,j) => { if (value != null) data.push([j,i,value]) })
  }
  return {
    animation:false,
    tooltip:{trigger:'item',formatter:({value:[j,i,v]}) => tooltipText(`${fieldLabel(rows[i])} × ${fieldLabel(columns[j])}\n${method(rows[i],columns[j])}  ${display(v)}`)},
    ...correlationAxes(layout.value,matrix.value,fieldLabel),
    visualMap:{
      min:-1,max:1,dimension:2,orient:'horizontal',left:'center',bottom:0,text:['+1','−1'],
      hoverLink:true,precision:2,itemHeight:Math.max(48,Math.min(240,viewport.value.width-80)),itemWidth:14,indicatorSize:'70%',
    },
    series:[{
      type:'heatmap',semanticRole:'correlation',data,progressive:0,
      animation:true,animationDuration:0,animationDurationUpdate:0,stateAnimation:{duration:110,easing:'cubicOut'},
      emphasis:{focus:'self'},
      blur:{itemStyle:{opacity:.22}},
    }],
  }
})
</script>

<template>
  <section class="panel correlation-panel" aria-label="字段相关性">
    <div class="panel-heading">
      <h2>字段相关性 <span class="subtle">/ {{datasetLabel(dataset)}}</span></h2>
      <el-popover placement="bottom-end" trigger="click" :width="280">
        <template #reference><el-button link :icon="InfoFilled">计算说明</el-button></template>
        <div class="popover-scroll">每对字段使用共同有效的样本。数值之间用 Pearson r，类别之间用 Cramér’s V，类别与数值之间用相关比 η。日期按时间先后、布尔值按 0/1 计算。常量或有效样本不足时，图中留空，表中显示「—」。</div>
        <WindowResizeHandle/>
      </el-popover>
    </div>
    <div class="matrix-controls">
      <div class="matrix-field">
        <span>{{separate?'行字段':'分析字段'}}</span>
        <FieldSelect v-model="rows" :fields="dataset.columns" multiple :label="separate?'行字段':'分析字段'"
          :placeholder="`全部 ${fieldNames.length} 个字段 · 点击筛选`"/>
      </div>
      <div v-if="separate" class="matrix-field">
        <span>列字段</span>
        <FieldSelect v-model="separateColumns" :fields="dataset.columns" multiple label="列字段"
          :placeholder="`全部 ${fieldNames.length} 个字段 · 点击筛选`"/>
      </div>
      <el-checkbox class="option-toggle" :model-value="separate" @update:model-value="changeMode">单独选择列字段</el-checkbox>
    </div>
    <div class="matrix-heading">
      <el-radio-group :model-value="view" @update:model-value="changeView" size="small" aria-label="相关性视图">
        <el-radio-button value="chart">热力图</el-radio-button>
        <el-radio-button value="table">相关性表</el-radio-button>
      </el-radio-group>
      <span class="muted" role="status">{{statusText}}</span>
    </div>
    <div v-if="request" class="matrix-window" :aria-busy="busy">
      <template v-if="view==='chart'">
        <div ref="pane" class="matrix-scroll matrix-chart" tabindex="0"
          :style="{height:(chartHeight??layout?.height??350)+'px',minHeight:(layout?.minHeight??0)+'px'}" @scroll.passive="sync">
          <div v-if="matrix" :style="layout.track">
            <div class="matrix-canvas" :style="layout.canvas">
              <Chart :option="chart" :theme-key="themeKey" aria-label="字段相关性热力图"/>
            </div>
          </div>
        </div>
        <HeightResizeHandle v-model="chartHeight" class="matrix-height-handle" :target="pane" label="调整相关性热力图高度"/>
      </template>
      <TableFrame v-else v-slot="{viewportStyle}">
        <div ref="pane" class="matrix-scroll matrix-table" tabindex="0" @scroll.passive="sync"
          :style="{maxHeight:theme.table==='fixed'?'420px':'620px',...viewportStyle}">
          <table v-if="matrix" :style="layout.style" aria-label="相关性表" :aria-rowcount="rowFields.length+1" :aria-colcount="columnFields.length+1">
            <colgroup>
              <col>
              <col v-if="layout.x.before" :style="{width:layout.x.before+'px'}">
              <col v-for="name in matrix.columns" :key="name">
              <col v-if="layout.x.after" :style="{width:layout.x.after+'px'}">
            </colgroup>
            <thead><tr>
              <th scope="col">字段</th>
              <th v-if="layout.x.before" class="spacer" aria-hidden="true"/>
              <th v-for="(name,j) in matrix.columns" :key="name" scope="col" :aria-colindex="layout.x.start+j+2"
                :title="fieldLabel(name)">{{fieldLabel(name)}}</th>
              <th v-if="layout.x.after" class="spacer" aria-hidden="true"/>
            </tr></thead>
            <tbody>
              <tr v-if="layout.y.before" aria-hidden="true"><td class="spacer" :colspan="layout.span" :style="{height:layout.y.before+'px'}"/></tr>
              <tr v-for="(row,i) in matrix.rows" :key="row" :aria-rowindex="layout.y.start+i+2" :class="{striped:(layout.y.start+i)%2}">
                <th scope="row" :title="fieldLabel(row)">{{fieldLabel(row)}}</th>
                <td v-if="layout.x.before" class="spacer" aria-hidden="true"/>
                <td v-for="(col,j) in matrix.columns" :key="col" :aria-colindex="layout.x.start+j+2"
                  :style="{color:correlationColor(matrix.values[i][j])}" :title="method(row,col)">{{display(matrix.values[i][j])}}</td>
                <td v-if="layout.x.after" class="spacer" aria-hidden="true"/>
              </tr>
              <tr v-if="layout.y.after" aria-hidden="true"><td class="spacer" :colspan="layout.span" :style="{height:layout.y.after+'px'}"/></tr>
            </tbody>
          </table>
        </div>
      </TableFrame>
      <div v-if="error" class="matrix-error" role="alert">
        {{error}} <el-button link type="primary" @click="retry">重试</el-button>
      </div>
    </div>
  </section>
</template>

<style scoped>
.matrix-controls,.matrix-heading{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.matrix-controls{background:var(--soft);border:1px solid var(--line-soft);padding:10px 12px;gap:12px 20px}
.matrix-field{display:flex;align-items:center;gap:10px;flex:1 1 230px;min-width:0}
.matrix-field>span{flex:none;font-size:12px;color:var(--muted)}
.matrix-controls .el-checkbox{margin:0}
.matrix-heading{display:grid;grid-template-columns:auto 1fr;margin:14px 0 10px}
.matrix-heading [role=status]{text-align:right;font-size:12px}
.matrix-window{position:relative;min-width:0}
/* 手柄跟着图表移动，避免浏览器的滚动锚定抵消拖动时的页面滚动。 */
.matrix-height-handle{overflow-anchor:none}
.matrix-scroll{overflow:auto;overflow-anchor:none;max-width:100%}
.matrix-canvas{position:sticky;top:0;left:0}
.matrix-canvas .chart{height:100%}
.matrix-table table{table-layout:fixed;border-spacing:0;font-variant-numeric:tabular-nums}
.matrix-table :is(th,td){height:var(--table-row-height);padding:0 8px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;text-align:right}
.matrix-table .spacer{padding:0;height:0}
.matrix-table th:first-child{position:sticky;left:0;text-align:left;background:inherit}
.matrix-table thead{position:sticky;top:0;z-index:1}
.matrix-table thead tr{background:var(--table-head)}
.matrix-table thead th{height:var(--table-header-height);border-bottom:1px solid var(--table-rule)}
.matrix-table tbody tr{background:var(--table-row)}
.matrix-table tbody tr.striped{background:var(--table-stripe)}
.matrix-table tbody tr:hover{background:var(--table-hover)}
.matrix-error{position:absolute;inset:0 0 auto;z-index:4;display:flex;justify-content:center;align-items:center;gap:8px;padding:6px 10px;background:var(--danger-bg);color:var(--danger);overflow-wrap:anywhere}
@media(max-width:640px){.matrix-field{flex-basis:100%}}
</style>
