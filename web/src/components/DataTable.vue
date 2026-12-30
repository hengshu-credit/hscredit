<script setup>
import TableFrame from './TableFrame.vue'
import {computed,inject,ref,shallowRef,toRaw,watch} from 'vue'
import TableFilters from './TableFilters.vue'
import TableHeaderFilter from './TableHeaderFilter.vue'
import {pageSizes, useTablePagination} from '../table-pagination'
import {isFieldReference,isTargetReference,filterColumns} from '../field-labels'
import {useFieldLabels} from '../use-field-labels'
import {filterRows, summaryFields, useTableFilters,valueLabel} from '../table-filters'
import {reportColumns,featureBinValue} from '../report-columns'
import {hasQuantileValues,profileValue} from '../column-profile'
import {isFeatureSummary,isKsMetric,ksColumns,metricStyles} from '../report-format'
import {headerOptions,sortHeaderRows} from '../header-filters'
const props=defineProps({rows:{type:Array,default:()=>[]},columnGroups:{type:Array,default:()=>[]},reportHeaders:Object,height:{default:440},fieldHeaders:Boolean,fieldFilters:Boolean,headerFilters:Boolean,totalKey:String,compact:Boolean,continuous:Boolean,fill:Boolean,showTools:{type:Boolean,default:true},formatValue:Function,live:Boolean,fixedMetricScale:Boolean,externalSort:Boolean,highlightRow:Object})
const emit=defineEmits(['sort-change','table-scroll','row-hover'])
const table=ref(null)
const tableHeight=defineModel('tableHeight',{type:Number,default:null})
const sortable=computed(()=>props.headerFilters||props.externalSort?'custom':true)
defineExpose({
  clearSort:()=>table.value?.clearSort(),
  scrollTo:({scrollLeft,scrollTop})=>table.value?.scrollTo(scrollLeft,scrollTop),
})
const theme=inject('platformTheme',{table:'auto'})
const {page, pageSize, pageRows} = useTablePagination()
const search=ref(''),columnSearch=ref('')
const {aliases,fieldLabel,conditionLabel}=useFieldLabels()
const {targetLabel,reportLabel}=inject('targetLabels',{targetLabel:conditionLabel,reportLabel:name=>name})
const {drafts,conditions}=useTableFilters()
const rawColumns=computed(()=>Object.keys(props.rows[0]||{}).map(name=>({name})))
// 已配置的列和原始数据预览不走报告表头识别。
const reportGroups=computed(()=>props.fieldHeaders||props.columnGroups.length?[]:reportColumns(props.rows,reportLabel,props.reportHeaders))
const summary=computed(()=>!props.fieldHeaders&&isFeatureSummary(rawColumns.value.map(c=>c.name)))
const hasQuantiles=computed(()=>hasQuantileValues(rawColumns.value.map(c=>c.name)))
const compactTable=computed(()=>props.compact||summary.value||reportGroups.value.length>0)
const binning=computed(()=>reportGroups.value.some(c=>c.key==='分箱详情'||c.key==='规则详情'))
const searchColumns=computed(()=>!props.columnGroups.length&&!reportGroups.value.length&&(props.fieldHeaders||rawColumns.value.some(c=>!isFieldReference(c.name)&&aliases.value.has(c.name))))
const columns=computed(()=>{
  if(props.columnGroups.length)return props.columnGroups
  if(reportGroups.value.length)return reportGroups.value
  const shown=searchColumns.value?filterColumns(rawColumns.value,columnSearch.value,aliases.value):rawColumns.value
  return shown.map(({name})=>({key:name,label:props.fieldHeaders?fieldLabel(name):isFieldReference(name)?name:reportLabel(fieldLabel(name))}))
})
const ksKeys=computed(()=>props.fieldHeaders?new Set():ksColumns(columns.value))
const ksCell=(row,key)=>!props.fieldHeaders&&(ksKeys.value.has(key)||isKsMetric(row?.统计项))
const metricStyle=computed(()=>props.fieldHeaders?null:metricStyles(columns.value,props.rows,{
  hasQuantiles:hasQuantiles.value,totalKey:props.totalKey,fixed:props.live||props.externalSort||props.fixedMetricScale,
}))
function cellStyle({row,column}){
  return metricStyle.value?.(row,column.property)
}
const references=computed(()=>{
  const result=new Map()
  if(props.fieldHeaders)return result
  const fields=columns.value.flatMap(col=>col.children||[col])
  const named=fields.some(c=>c.label==='中文名称')
  for(const c of fields){
    // 字典已单列展示，保留原始字段，避免追加重复名称或混入新版字典。
    if(named&&['特征名','字段名','字段'].includes(c.label))continue
    if(isFieldReference(c.key)||isFieldReference(c.label))result.set(c.key,fieldLabel)
    else if(isTargetReference(c.label))result.set(c.key,targetLabel)
  }
  return result
})
const alignColumn=key=>{
  if(!compactTable.value)return undefined
  return typeof props.rows.find(row=>row[key]!=null)?.[key]==='number'?'right':'left'
}
const fields=computed(()=>summaryFields(columns.value).map(c=>{
  const describe=references.value.get(c.key)
  return describe?{...c,valueLabel:value=>valueLabel(describe(value))}:c
}))
const searched=computed(()=>{
  const subset=filterRows(props.rows,fields.value,conditions.value)
  const term=search.value.trim().toLowerCase()
  if(!term)return subset
  const names=references.value
  const metrics=new Map(columns.value.flatMap(c=>c.children||[c]).map(c=>[c.key,c]))
  return subset.filter(row=>Object.entries(row).some(([key,v])=>{
    if(String(names.get(key)?.(v)??v).toLowerCase().includes(term))return true
    // 同时支持搜索原始数值及表内显示的百分比、千分位和中文类型。
    return metrics.has(key)&&String(format(v,metrics.get(key),row)).toLowerCase().includes(term)
  }))
})
const headerConditions=shallowRef([]),sort=shallowRef(null)
const headerValues=key=>headerConditions.value.find(item=>item.key===key)?.values
const choices=column=>headerOptions(searched.value,fields.value,headerConditions.value,column,format)
function applyHeader(key,values){
  const next=headerConditions.value.filter(item=>item.key!==key)
  if(values.length)next.push({key,values})
  headerConditions.value=next
}
function sortChanged({prop,order}){
  if(props.externalSort)emit('sort-change',{prop,order})
  if(props.headerFilters)sort.value={prop,order}
}
const filtered=computed(()=>props.headerFilters
  ?sortHeaderRows(filterRows(searched.value,fields.value,headerConditions.value),sort.value)
  :searched.value)
watch(()=>props.headerFilters&&fields.value,current=>{
  if(!current){headerConditions.value=[];sort.value=null;return}
  const keys=new Set(current.map(c=>c.key))
  const next=headerConditions.value.filter(item=>keys.has(item.key))
  if(next.length!==headerConditions.value.length)headerConditions.value=next
  if(sort.value&&!keys.has(sort.value.prop))sort.value=null
})
watch(()=>props.rows,()=>{
  if(props.live){
    // 同一任务的统计预览会分批到达，保留正在使用的检索词和页码。
    page.value=Math.min(page.value,Math.max(1,Math.ceil(filtered.value.length/pageSize.value)))
    return
  }
  page.value=1;search.value='';columnSearch.value='';drafts.value=[];headerConditions.value=[]
})
watch([search,conditions,headerConditions,sort],()=>page.value=1)
function format(v,col,row){
  const label=references.value.get(col.key)?.(v)
  if(label!=null&&label!==v)return label
  if(ksCell(row,col.key)&&typeof v==='number')return profileValue('KS',v)
  if(summary.value)return profileValue(col.label,v,hasQuantiles.value)
  if(props.formatValue)return props.formatValue(col.label,v)
  if(binning.value||(!props.fieldHeaders&&typeof col.label==='string'&&col.label.endsWith('风险拒绝比')))return featureBinValue(col.label,v)
  if(v==null)return '—'
  if(typeof v==='number'&&!Number.isInteger(v))return Number(v.toPrecision(6))
  return typeof v==='object'?JSON.stringify(v):String(v)
}
function columnWidth(c){
  const named=searchColumns.value&&aliases.value.has(c.key)||references.value.has(c.key)&&(aliases.value.size||props.headerFilters)
  const width=c.minWidth||(named?184:compactTable.value&&!c.fixed?100:124)
  // 同时预留筛选按钮、排序箭头和内边距，避免「字段类型」等短标题被截断。
  return props.headerFilters?Math.max(width,Math.min(248,72+13*String(c.label).length)):width
}
const rowClass=({row})=>props.highlightRow&&toRaw(row)===toRaw(props.highlightRow)?'current-row':props.totalKey&&row[props.totalKey]==='合计'?'total-row':''
</script>
<template><div class="data-table" :class="{'data-table-fill':fill,'data-table-compact':compactTable,'with-header-filters':headerFilters}">
  <TableFilters v-if="fieldFilters" v-model="drafts" :fields="fields" :rows="rows" :has-search="!!search" @reset="search=''">
    <template #search><el-input v-model="search" :placeholder="references.size?'搜索字段名、中文名称或内容':'搜索表格内容'" clearable aria-label="搜索表格内容"/></template>
  </TableFilters>
  <div v-if="showTools" class="table-tools">
    <span class="muted" role="status">{{fieldFilters ? `显示 ${filtered.length} / ${rows.length} 个字段` : `共 ${filtered.length} 条`}}</span>
    <el-button v-if="headerFilters&&headerConditions.length" class="clear-columns" link type="primary" @click="headerConditions=[]">清空列筛选（{{headerConditions.length}}）</el-button>
    <el-input v-if="searchColumns" v-model="columnSearch" clearable aria-label="搜索表格字段" placeholder="搜索字段名或中文名称" style="width:220px"/>
    <el-input v-if="!fieldFilters" v-model="search" :placeholder="references.size?'搜索字段名、中文名称或内容':'搜索表格内容'" clearable aria-label="搜索表格内容" style="width:240px"/>
  </div>
  <p v-if="searchColumns&&!columns.length" role="status" class="muted">没有匹配的字段</p>
  <TableFrame v-else v-model="tableHeight" :fill="fill" :max-height="continuous||theme.table==='fixed'?height:''" v-slot="{tableSize}">
    <el-table ref="table" v-bind="tableSize" :data="continuous?filtered:pageRows(filtered)" stripe :border="compactTable" :cell-style="cellStyle" :row-class-name="totalKey||highlightRow?rowClass:undefined" :scrollbar-always-on="compactTable||continuous" @sort-change="sortChanged"
      @scroll="emit('table-scroll',$event)" @cell-mouse-enter="emit('row-hover',$event)" @cell-mouse-leave="emit('row-hover',null)"
      :scrollbar-tabindex="compactTable?0:undefined" :empty-text="fieldFilters?'没有符合条件的字段':'暂无结果'" style="width:100%">
      <template v-for="c in columns" :key="c.children?'group:'+(c.key||c.label):'column:'+c.key">
        <el-table-column v-if="c.children" :label="c.label" align="center">
          <el-table-column v-for="child in c.children" :key="child.key" :prop="child.key" :label="child.label" :min-width="columnWidth(child)" :align="alignColumn(child.key)" :sortable="sortable" show-overflow-tooltip>
            <template v-if="headerFilters" #header><TableHeaderFilter :column="child" :group="c.label" :values="headerValues(child.key)" :options="choices" @apply="applyHeader"/></template>
            <template #default="{row}">{{format(row[child.key],child,row)}}</template>
          </el-table-column>
        </el-table-column>
        <el-table-column v-else :prop="c.key" :label="c.label" :fixed="c.fixed" :align="alignColumn(c.key)" :min-width="columnWidth(c)" :sortable="sortable" show-overflow-tooltip>
          <template v-if="headerFilters" #header><TableHeaderFilter :column="c" :values="headerValues(c.key)" :options="choices" @apply="applyHeader"/></template>
          <template #default="{row}">{{format(row[c.key],c,row)}}</template>
        </el-table-column>
      </template>
    </el-table>
  </TableFrame>
  <el-pagination v-if="!continuous&&filtered.length>pageSizes[0]" v-model:current-page="page" v-model:page-size="pageSize" :page-sizes="pageSizes"
    :total="filtered.length" :pager-count="5" layout="sizes,prev,pager,next,total"/>
</div></template>
<style scoped>
.clear-columns{margin-right:auto}
.with-header-filters :deep(tr.total-row>td.el-table__cell){background:var(--accent-soft);font-weight:600}
.with-header-filters{container-type:inline-size}
.with-header-filters :deep(th.is-leaf>.cell){display:flex;align-items:center;gap:2px}
.with-header-filters :deep(th.is-leaf.is-right>.cell){justify-content:flex-end}
.with-header-filters :deep(th.is-leaf>.cell .caret-wrapper){flex:none}
/* 窄图卡或小屏中，避免两列冻结后挡住其余指标的筛选按钮。 */
@container (max-width:540px){
  .with-header-filters :deep(.el-table-fixed-column--left:not(:first-child)){position:relative!important;left:auto!important}
}
@container (max-width:360px){
  .with-header-filters :deep(.el-table-fixed-column--left){position:relative!important;left:auto!important}
}
.data-table-compact{--scroll-height:0px;--header-rows:1}
.data-table-compact:has(.el-table--scrollable-x){--scroll-height:12px}
.data-table-compact:has(.el-table--group){--header-rows:2}
/* 当一组指标超过表格宽度时，让标题随视口移动，始终留在本组范围内。 */
.data-table:has(.el-table--group){container-type:inline-size}
.data-table :deep(thead.is-group th:not(.is-leaf)>.cell){white-space:normal;overflow-wrap:anywhere}
.data-table :deep(.el-table--scrollable-x thead.is-group th:not(.is-leaf)){overflow:visible}
.data-table :deep(.el-table--scrollable-x thead.is-group th:not(.is-leaf)>.cell){
  position:sticky;left:var(--fixed-column-width,0px);right:0;width:max-content;max-width:min(100%,100cqi - var(--fixed-column-width,0px))
}
/* 高度手柄读取内容区的最小高度。缩到最小时也能看到表头、一行数据和横向滚动条。 */
.data-table-compact :deep(.table-frame-content){
  min-height:calc(var(--header-rows) * var(--table-header-height) + var(--table-row-height) + var(--scroll-height) + 4px)
}
.data-table-compact :deep(.el-table.el-table--border .el-table__cell),
.data-table-compact :deep(.el-table.el-table--border .el-table-fixed-column--left.is-last-column){border-right:0}
.data-table-compact :deep(.el-table thead.is-group th.el-table__cell){background-color:var(--table-head)}
.data-table-compact :deep(.el-table--border::before),.data-table-compact :deep(.el-table--border::after),
.data-table-compact :deep(.el-table__border-left-patch),.data-table-compact :deep(.el-table--border .el-table__inner-wrapper::after){display:none}
.data-table-compact :deep(.el-table){height:auto;min-height:inherit;font-variant-numeric:tabular-nums;--el-table-fixed-left-column:none}
.data-table-compact :deep(th .cell){white-space:nowrap}
.data-table-compact :deep(.el-table thead.is-group tr+tr th.el-table__cell){
  background-color:color-mix(in srgb,var(--table-head) 55%,var(--surface))
}
/* 各级表头用同样的居中短竖线，冻结列不画线。 */
.data-table-compact :deep(th.el-table__cell:not(.el-table-fixed-column--left,.el-table-fixed-column--right,:last-child)::after){
  content:'';position:absolute;right:2px;top:50%;transform:translateY(-50%);height:14px;width:1px;background:var(--table-rule);pointer-events:none
}
.data-table-compact :deep(th.el-table__cell.is-leaf:hover::after){width:2px;background:var(--accent-text)}

/* 给横向滚动条单独留一行，透明边缘也可抓取，最后一行数据仍可点击。 */
.data-table-compact :deep(.el-scrollbar){padding-bottom:var(--scroll-height)}
.data-table-compact :deep(.el-table:not(.el-table--scrollable-x) .el-scrollbar__bar.is-horizontal),
.data-table-compact :deep(.el-table:not(.el-table--scrollable-y) .el-scrollbar__bar.is-vertical){display:none}
.data-table-compact :deep(.el-scrollbar__bar.is-vertical){bottom:calc(var(--scroll-height) + 2px)}
.data-table-compact :deep(.el-scrollbar__bar.is-horizontal){
  bottom:0;height:var(--scroll-height);background:var(--soft);cursor:pointer
}
.data-table-compact :deep(.is-horizontal>.el-scrollbar__thumb){
  border-block:3px solid transparent;background-clip:padding-box;cursor:grab;opacity:.8
}
.data-table-compact :deep(.is-horizontal>.el-scrollbar__thumb::after){
  content:'';position:absolute;inset:0;margin:auto;width:10px;height:4px;pointer-events:none;
  background:repeating-linear-gradient(90deg,var(--surface) 0 2px,transparent 2px 4px)
}
.data-table-compact :deep(.is-horizontal>.el-scrollbar__thumb:is(:hover,:active)){border-block-width:2px;opacity:1}
.data-table-compact :deep(.is-horizontal>.el-scrollbar__thumb:active){cursor:grabbing;background-color:var(--accent-text)}
.data-table-compact :deep(.el-scrollbar__wrap:focus-visible){outline:2px solid var(--accent-text);outline-offset:-2px}
/* 向上拖时暂留收起的空间，防止页底回卷使手柄脱离指针。 */
.data-table-compact :deep(.table-height-handle){width:min(100%,104px);height:22px;margin:4px auto var(--resize-space,0px)}

.data-table-fill{display:flex;flex-direction:column;flex:1 0 120px;min-height:120px;min-width:0}
</style>
