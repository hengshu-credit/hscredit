<script setup>
import {useDatasetLabels} from '../dataset-labels'
import TableFrame from './TableFrame.vue'
import {computed, ref, shallowRef, watch, inject, nextTick} from 'vue'
import {ElMessage} from 'element-plus'
import {taskModules, taskModule, taskName, taskUrl, taskStatusType} from '../task-center'
import {runningStatuses} from '../exploration'
import TaskDetail from './TaskDetail.vue'
import TaskReconfigure from './TaskReconfigure.vue'
import TableFilters from './TableFilters.vue'
import {filterRows, useTableFilters} from '../table-filters'
import {rememberForm} from '../form-drafts'
import {pageSizes, useTablePagination} from '../table-pagination'

const {jobDatasetLabel}=useDatasetLabels()
const props = defineProps({module:String, id:String, jobs:Array, datasets:Array, parameterCatalog:Object, catalog:Object, stopping:Array})
const emit = defineEmits(['stop','created'])
const theme = inject('platformTheme')
const editing = ref(null)
const {page, pageSize, pageRows} = useTablePagination()
const trackingId = ref(''), tracker = ref(null), trackedState = shallowRef(null)
watch(trackingId,()=>{trackedState.value=null},{flush:'sync'})
const rows = computed(() => props.jobs.filter(job => taskModule(job) === props.module))
const {drafts, conditions} = useTableFilters()
const fields = [
  {key:'status', label:'状态'}, {key:'dataset_name', label:'数据集', read:jobDatasetLabel},
  {key:'task', label:'任务', read:taskName}, {key:'version', label:'数据版本', read:job => job.dataset_revision || 1},
  {key:'date', label:'提交日期', read:job => new Date(job.created_at).toLocaleDateString()},
]
const filtered = computed(() => filterRows(rows.value, fields, conditions.value))
// 进度变化只更新当前页，避免重新筛选所有历史任务。
const visibleRows = computed(()=>pageRows(filtered.value).map(job=>{
  const state = trackedState.value
  return job.id===state?.id && runningStatuses.includes(job.status) ? {...job,...state} : job
}))
async function track(job) {
  trackingId.value = job.id
  await nextTick()
  tracker.value?.scrollIntoView({block:'start'})
}
watch(conditions, () => { page.value = 1 }, {flush:'sync'})
rememberForm('task-list/'+props.module, () => ({filters:drafts.value,page:page.value,pageSize:pageSize.value}), saved => {
  drafts.value=saved.filters || []
  if (pageSizes.includes(saved.pageSize)) pageSize.value=saved.pageSize
  page.value=saved.page || 1
})
// 只在进入列表、筛选或有新任务时自动选择，保留已完成任务的报告和手动收起状态。
const activeRows = computed(()=>filtered.value.filter(job=>runningStatuses.includes(job.status)))
watch([activeRows,()=>props.id,conditions], ([active,id,filters],[previous,oldId,oldFilters])=>{
  if(id)return
  if(filters!==oldFilters && !filtered.value.some(job=>job.id===trackingId.value))trackingId.value=''
  if(!active.length || active.some(job=>job.id===trackingId.value))return
  if(!oldId && filters===oldFilters && active.every(job=>previous?.some(old=>old.id===job.id)))return
  trackingId.value = (active.find(job=>job.status==='运行中') || active[0]).id
}, {immediate:true})
watch(() => filtered.value.length, count => { page.value = Math.min(page.value, Math.max(1, Math.ceil(count/pageSize.value))) })
watch(() => [props.module,props.id], () => { editing.value = null })
function selectModule(module) { location.hash = taskUrl(module) }
function edit(job){if(job.kind==='flow')location.hash='#flow/'+job.id;else editing.value=job}
function open(job) { location.hash = taskUrl(taskModule(job), job.id) }
function created(job) {
  editing.value = null
  emit('created', job)
  open(job)
  ElMessage.success('已提交新任务')
}
</script>
<template>
  <el-tabs :model-value="module" class="workbench-tabs" @update:model-value="selectModule"><el-tab-pane v-for="(label,key) in taskModules" :key="key" :name="key" :label="label"/></el-tabs>
  <template v-if="id">
    <a class="task-back" :href="taskUrl(module)">← 返回{{taskModules[module]}}任务列表</a>
    <TaskDetail :key="id" :id="id" :jobs="jobs" :stopping="stopping" @open="open" @edit="edit" @stop="emit('stop',$event)"/>
  </template>
  <section v-else class="panel"><div class="panel-heading"><h2>历史任务</h2><span class="muted" role="status">显示 {{filtered.length}} / {{rows.length}} 个任务</span></div>
    <TableFilters :key="module" v-model="drafts" :fields="fields" :rows="rows"/>
    <TableFrame :max-height="theme.table==='fixed'?520:undefined" v-slot="{tableSize}">
      <el-table v-bind="tableSize" :data="visibleRows" row-key="id" stripe :empty-text="rows.length?'没有符合条件的任务':'该模块还没有提交过任务'">
        <el-table-column label="任务" min-width="136"><template #default="{row}"><a :href="taskUrl(module,row.id)">{{taskName(row)}}</a></template></el-table-column>
        <el-table-column label="数据集" min-width="200" show-overflow-tooltip><template #default="{row}">{{jobDatasetLabel(row)}} · v{{row.dataset_revision||1}}</template></el-table-column>
        <el-table-column label="提交时间" min-width="158"><template #default="{row}">{{new Date(row.created_at).toLocaleString()}}</template></el-table-column>
        <el-table-column label="状态" width="86"><template #default="{row}"><el-tag :type="taskStatusType(row.status)">{{row.status}}</el-tag></template></el-table-column>
        <el-table-column label="进度与结果" min-width="170"><template #default="{row}">
          <div v-if="runningStatuses.includes(row.status)" class="track-row">
            <el-progress :percentage="row.progress"/>
            <el-button link type="primary" :aria-pressed="row.id===trackingId" @click="track(row)">{{row.id===trackingId?'跟踪中':'查看输出'}}</el-button>
          </div>
          <span :title="row.message">{{row.message}}</span>
        </template></el-table-column>
        <el-table-column label="操作" min-width="190"><template #default="{row}">
          <el-button link type="primary" @click="open(row)">{{row.status==='成功'?'查看报告':'查看详情'}}</el-button><el-button link @click="edit(row)">重新配置</el-button>
          <el-button v-if="runningStatuses.includes(row.status)" link type="danger" :loading="row.status==='停止中'||stopping.includes(row.id)" @click="emit('stop',row)">停止</el-button>
        </template></el-table-column>
      </el-table>
    </TableFrame>
    <el-pagination v-if="filtered.length>pageSizes[0]" v-model:current-page="page" v-model:page-size="pageSize" :page-sizes="pageSizes"
      :total="filtered.length" :pager-count="5" layout="sizes,prev,pager,next"/>
  </section>
  <div v-if="!id&&trackingId" ref="tracker" class="task-tracker">
    <TaskDetail :key="trackingId" :id="trackingId" :jobs="jobs" :stopping="stopping" embedded tracking
      @progress="trackedState=$event" @stop="emit('stop',$event)" @open="open" @select="track" @close="trackingId=''"/>
  </div>
  <TaskReconfigure v-if="editing" :key="editing.id" :job="editing" :datasets="datasets" :catalog="catalog" :parameter-catalog="parameterCatalog" @close="editing=null" @created="created"/>
</template>
<style scoped>
a{color:var(--accent-text);text-decoration:none}a:hover{text-decoration:underline}.task-back{display:inline-block;margin:0 0 14px}
.track-row{display:flex;align-items:center;gap:6px}.track-row .el-progress{flex:1;min-width:0}
.track-row :deep(.el-progress__text){min-width:34px}
.task-tracker{scroll-margin-top:72px}
</style>
