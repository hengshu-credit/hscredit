<script setup>
import {computed,ref,watch} from 'vue'
import {useTargetLabels} from '../use-field-labels'
import {profileValue} from '../column-profile'
import {strategyChart} from '../strategy-preview'
import {featureBinValue} from '../report-columns'
import Chart from './Chart.vue'
import DataTable from './DataTable.vue'

const props=defineProps({dataset:Object,profile:Object,visible:Boolean,themeKey:String})
const emit=defineEmits(['resize'])
const {targetLabel}=useTargetLabels(()=>props.dataset.target_definition,()=>props.dataset)
const selected=ref(props.profile.target_index)
const active=computed(()=>props.profile.binning[selected.value])
const option=computed(()=>({...strategyChart(active.value.rows,'single'),animation:false}))
const columns=[
  {key:'分箱标签',label:'分箱',minWidth:158,fixed:'left'},
  ...['样本总数','样本占比','好样本数','坏样本数','坏样本率','LIFT值','分档WOE值','分档IV值','分档KS值']
    .map(key=>({key,label:key,minWidth:key==='分档WOE值'?116:105})),
]
const method=computed(()=>({numeric:'全量等频分箱，最多 10 箱',category:'按频数保留前 12 类，其余合并',date:'按时间分组（UTC）',boolean:'按真、假分组'}[props.profile.kind]))
watch(selected,()=>emit('resize'))
</script>

<template>
  <div class="profile-bins">
    <div class="profile-target">
      <span>目标标签</span>
      <el-select v-if="profile.binning.length>1" v-model="selected" :teleported="false" aria-label="目标标签" size="small" @keydown.esc.stop>
        <el-option v-for="(item,i) in profile.binning" :key="item.name" :label="targetLabel(item.name)" :value="i">
          <span>{{targetLabel(item.name)}}</span>
          <el-tag v-if="i===profile.target_index" size="small" effect="plain">主标签</el-tag>
        </el-option>
      </el-select>
      <strong v-else>{{targetLabel(active.name)}}</strong>
      <el-tag v-if="selected===profile.target_index" size="small" effect="plain">主标签</el-tag>
    </div>
    <div class="profile-cards">
      <div v-for="key in ['样本总数','坏样本数','坏样本率']" :key="key">
        <span>{{key==='样本总数'?'有效样本数':key}}</span><strong>{{profileValue(key,active.total[key])}}</strong>
      </div>
    </div>
    <template v-if="active.rows.length">
      <Chart v-if="visible" :option="option" :theme-key="themeKey" class="profile-chart" style="height:230px"/>
      <DataTable :rows="active.rows" :column-groups="columns" :height="232" :show-tools="false" :format-value="featureBinValue" continuous compact/>
      <p class="profile-note">{{method}}。各标签共用分箱，坏样本率按箱内有效样本计算。<span v-if="profile.rows>active.total.样本总数">本标签剔除 {{(profile.rows-active.total.样本总数).toLocaleString()}} 行。</span></p>
    </template>
    <el-empty v-else description="当前标签没有有效样本" :image-size="45"/>
  </div>
</template>

<style scoped>
.profile-target{display:flex;align-items:center;gap:8px;margin:0 0 10px;font-size:var(--font-body);color:var(--text)}
.profile-target>span{flex:none}
.profile-target .el-select{flex:1;min-width:0}
.profile-target strong{overflow-wrap:anywhere}
.profile-target :deep(.el-select-dropdown__item){display:flex;align-items:center;gap:6px}
.profile-target :deep(.el-select-dropdown__item>span:first-child){min-width:0;overflow:hidden;text-overflow:ellipsis}
.profile-bins .profile-chart{margin:8px 0}
.profile-bins .data-table{--fixed-column-width:158px}
.profile-bins :deep(.el-table--fluid-height){box-sizing:content-box}
.profile-bins :deep(.data-table-compact .el-scrollbar){padding-bottom:0}
.profile-bins :deep(.data-table-compact .el-scrollbar__view){padding-bottom:var(--scroll-height)}
</style>
