<script setup>
import {computed,inject} from 'vue'
import {api} from '../api'
import {targetPreviewRequest,targetStatisticsRows,useTargetStatistics} from '../target-statistics'
import {useTargetLabels} from '../use-field-labels'
import TableFrame from './TableFrame.vue'

const props=defineProps({
  config:{type:Object,required:true},dataset:{type:Object,required:true},
  training:{type:Boolean,default:true},refreshable:Boolean,
})
const {targetLabel}=useTargetLabels(()=>props.config.payload,()=>props.dataset)
const request=computed(()=>targetPreviewRequest(props.dataset,props.config))
const {preview,busy,error,refresh}=useTargetStatistics(()=>request.value,api,inject('targetPreviewCache',{}))
const rows=computed(()=>targetStatisticsRows(preview.value,props.config,props.training))
const columns=['总样本数','有效样本数','缺失样本数','灰样本数','剔除样本数','好样本数','坏样本数','坏样本率']
function format(key,value){
  if(!Number.isFinite(value))return '—'
  return key==='坏样本率'?(100*value).toFixed(2)+'%':value.toLocaleString('zh-CN')
}
</script>

<template>
  <section v-if="request" class="target-statistics" aria-label="目标样本统计" :aria-busy="busy">
    <header v-if="refreshable">
      <h3>样本分布 <small class="muted">{{config.conditions.length}} 个口径</small></h3>
      <el-button size="small" :loading="busy" @click="refresh">预览样本分布</el-button>
    </header>
    <p v-if="busy" role="status" class="muted">正在统计目标样本…</p>
    <p v-else-if="error" role="alert">{{error}} <el-button link type="primary" @click="refresh">重试</el-button></p>
    <TableFrame v-else-if="rows.length" :max-height="250" v-slot="{tableSize}">
      <el-table v-bind="tableSize" data-assistant-stats :data="rows" row-key="标签" stripe scrollbar-always-on size="small" aria-label="目标样本统计表">
        <el-table-column fixed="left" prop="标签" label="标签" min-width="224" sortable>
          <template #default="{row}">
            <div class="label-name">
              <span :title="targetLabel(row.标签)">{{targetLabel(row.标签)}}</span>
              <el-tag v-if="row.primary" size="small" disable-transitions>主标签</el-tag>
            </div>
          </template>
        </el-table-column>
        <el-table-column v-for="key in columns" :key="key" :prop="key" :label="key" sortable
                         :min-width="key.length>4?112:104" align="right">
          <template #default="{row}">{{format(key,row[key])}}</template>
        </el-table-column>
      </el-table>
    </TableFrame>
  </section>
</template>

<style scoped>
.target-statistics{min-width:0;margin:0 0 12px;container-type:inline-size}
header{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:10px}
h3,p{margin:0}
small{margin-left:6px}
[role=alert]{color:var(--danger)}
.label-name{overflow-wrap:anywhere;white-space:normal}
.label-name .el-tag{margin-left:6px;vertical-align:middle}
.target-statistics :deep(.el-table--fluid-height){box-sizing:content-box}
.target-statistics :deep(.el-table--scrollable-x .el-scrollbar__view){padding-bottom:12px}
.target-statistics :deep(.el-table--scrollable-x .el-scrollbar__bar.is-vertical){bottom:14px}
.target-statistics :deep(.el-table--scrollable-y td:last-child .cell){padding-right:14px}
.target-statistics :deep(.table-frame-content){min-height:calc(var(--table-header-height) + var(--table-row-height) + 4px)}
.target-statistics :deep(.table-frame-content:has(.el-table--scrollable-x)){min-height:calc(var(--table-header-height) + var(--table-row-height) + 16px)}
.target-statistics :deep(th .cell){white-space:nowrap}
@container (max-width:440px){
  .target-statistics :deep(.el-table-fixed-column--left){position:relative!important;left:auto!important}
}
</style>
