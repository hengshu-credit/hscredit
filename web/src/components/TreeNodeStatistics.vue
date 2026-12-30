<script setup>
import {computed,nextTick,onBeforeUnmount,onMounted,ref,shallowRef,useId,watch} from 'vue'
import {connect,disconnect} from 'echarts/core'
import {useTargetLabels} from '../use-field-labels'
import {nodeDistributions,nodeStatistics,nodeTableRows} from '../tree-statistics'
import Chart from './Chart.vue'
import ChartFrame from './ChartFrame.vue'
import DataTable from './DataTable.vue'

const props=defineProps({result:{type:Object,required:true},config:Object,primary:String,basis:String,sideBySide:Boolean,amountLabel:String})
const activeNode=defineModel('activeNode')
const {targetLabel}=useTargetLabels(()=>props.config)
const stats=computed(()=>nodeStatistics(props.result,props.primary,targetLabel))
const labelIndex=ref(0),query=ref(''),sort=shallowRef(null)
const chartSize=ref(),tableHeight=ref(null)
const group='node-distribution-'+useId()
const charts=computed(()=>nodeDistributions(stats.value,labelIndex.value,props.config.strategy_mode))
const panes=computed(()=>charts.value.filter(pane=>charts.value.length===1||props.basis==='compare'||props.basis===pane.basis))
const rows=computed(()=>nodeTableRows(stats.value,panes.value,query.value,sort.value))
const activeIndex=computed(()=>stats.value.rows.findIndex(row=>row.节点编号===activeNode.value))
const activeRow=computed(()=>stats.value.rows[activeIndex.value])
const tables=new Map()
function setTable(basis,table){
  if(table)tables.set(basis,table)
  else tables.delete(basis)
}
function sortTables(basis,order){
  sort.value=order
  for(const [name,table] of tables)if(name!==basis)table.clearSort()
}
let position={scrollTop:0,scrollLeft:0}
function scrollTables(basis,event){
  if(position.scrollLeft===event.scrollLeft&&position.scrollTop===event.scrollTop)return
  position=event
  for(const [name,table] of tables)if(name!==basis)table.scrollTo(event)
}
watch(labelIndex,index=>{
  const columns=panes.value[0].columns
  let left=0,groupIndex=0
  for(const column of columns){
    if(column.children){
      if(groupIndex++===index)break
      left+=column.children.reduce((n,child)=>n+child.minWidth,0)
    }else if(!column.fixed)left+=column.minWidth
  }
  for(const table of tables.values())table.scrollTo({...position,scrollLeft:index?left:0})
})
watch(()=>props.basis,async()=>{
  activeNode.value=null
  await nextTick()
  for(const table of tables.values())table.scrollTo(position)
})
onMounted(()=>connect(group))
onBeforeUnmount(()=>disconnect(group))
</script>
<template>
  <section class="tree-statistics" aria-label="节点分布与统计">
    <div class="statistics-tools">
      <h3>节点分布与统计</h3>
      <template v-if="stats.labels.length>1">
        <span class="muted">图表标签</span>
        <el-select v-model="labelIndex" class="chart-target" aria-label="图表标签" :title="stats.labels[labelIndex]">
          <el-option v-for="(name,i) in stats.labels" :key="i" :value="i" :label="name+(i===0?'（主标签）':'')"/>
        </el-select>
      </template>
      <span class="muted count" role="status">共 {{rows.length}} 条</span>
      <el-input v-model="query" class="node-search" clearable aria-label="搜索节点统计" placeholder="搜索编号、条件或指标值"/>
    </div>
    <div class="tree-distributions" :class="{'side-by-side':sideBySide&&panes.length>1}"
         :style="{'--fixed-column-width':stats.panes[0].columns[0].minWidth+'px'}">
      <section v-for="pane in panes" :key="pane.basis" class="stats-pane" :data-basis="pane.basis">
        <header v-if="charts.length>1" class="basis-title">
          <strong>{{pane.label}}</strong>
          <span v-if="pane.basis==='amount'" class="muted" :title="amountLabel">{{amountLabel}}</span>
        </header>
        <ChartFrame v-model="chartSize" :label="pane.label+'节点分布'">
          <Chart :option="pane.chart" :aria-label="pane.label+'节点分布与坏样本率'" :sync-group="group" :active-index="activeIndex"
                 @hover-index="activeNode=stats.rows[$event]?.节点编号??null"/>
        </ChartFrame>
        <DataTable :ref="el=>setTable(pane.basis,el)" data-assistant-stats compact continuous external-sort
                   :rows="rows" :column-groups="pane.columns" :height="390" v-model:table-height="tableHeight"
                   :format-value="pane.format" :show-tools="false" :aria-label="pane.label+'节点统计表'" :highlight-row="activeRow"
                   @row-hover="activeNode=$event?.节点编号??null" @sort-change="sortTables(pane.basis,$event)"
                   @table-scroll="scrollTables(pane.basis,$event)"/>
      </section>
    </div>
  </section>
</template>
<style scoped>
.tree-statistics,.stats-pane{min-width:0}
/* 表格的最大高度包含表头。把横向滑条的留白计入滚动内容，防止外层被滚动而裁掉标签名。 */
.stats-pane :deep(.el-table--fluid-height){box-sizing:content-box}
.stats-pane :deep(.data-table-compact .el-scrollbar){padding-bottom:0}
.stats-pane :deep(.data-table-compact .el-scrollbar__view){padding-bottom:var(--scroll-height)}
.statistics-tools{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:0 0 10px}
.statistics-tools h3{font-size:var(--font-body);margin:0 8px 0 0}
.statistics-tools .muted{font-size:var(--font-caption)}
.statistics-tools .count{margin-left:auto}
.node-search{width:min(240px,100%)}
.chart-target{flex:1 1 320px;min-width:0;max-width:min(690px,100%)}
.chart-target :deep(.el-select__placeholder){position:static;transform:none;line-height:20px;white-space:normal;overflow-wrap:anywhere}
.tree-distributions{display:grid;grid-template-columns:minmax(0,1fr);gap:12px}
.tree-distributions.side-by-side{grid-template-columns:repeat(2,minmax(0,1fr))}
.basis-title{box-sizing:border-box;display:flex;align-items:center;gap:10px;height:34px;padding:0 12px;border:1px solid var(--line-soft);background:var(--table-head);font-size:var(--font-caption)}
.basis-title strong{flex:none;font-weight:600}
.basis-title .muted{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.chart-area{margin:6px 0 12px}
</style>
