<script setup>
import {useDatasetLabels} from '../dataset-labels'
import TableFrame from './TableFrame.vue'
import {computed, defineAsyncComponent, ref, shallowRef, watch, inject, nextTick} from 'vue'
import {ElMessage} from 'element-plus'
import {Search} from '@element-plus/icons-vue'
import {taskModules, taskModule, taskName, taskUrl, taskStatusType, taskSummary, findTasks} from '../task-center'
import {runningStatuses} from '../exploration'
import TaskDetail from './TaskDetail.vue'
import TaskElapsed from './TaskElapsed.vue'
import TaskReconfigure from './TaskReconfigure.vue'
import TableFilters from './TableFilters.vue'
import {filterRows, useTableFilters} from '../table-filters'
import {rememberForm} from '../form-drafts'
import {pageSizes, useTablePagination} from '../table-pagination'

const {jobDatasetLabel}=useDatasetLabels()
const JobFlowViewer=defineAsyncComponent(()=>import('./JobFlowViewer.vue'))
const canvasId=ref('')
const props = defineProps({module:String, id:String, jobs:Array, datasets:Array, parameterCatalog:Object, catalog:Object, stopping:Array, compact:Boolean})
const emit = defineEmits(['stop','created'])
const theme = inject('platformTheme')
const editing = ref(null)
const {page, pageSize, pageRows} = useTablePagination()
const trackingId = ref(''), tracker = ref(null), trackedState = shallowRef(null)
watch(trackingId,()=>{trackedState.value=null},{flush:'sync'})
const rows = computed(() => props.jobs.filter(job => taskModule(job) === props.module))
const {drafts, conditions} = useTableFilters()
const keyword=ref(''), status=ref('')
const scopes={'':'全部',active:'进行中',成功:'成功',失败:'失败',已停止:'已停止'}
const activeByModule=computed(()=>{
  const counts={}
  for(const job of props.jobs){
    if(runningStatuses.includes(job.status)){
      const key=taskModule(job)
      counts[key]=(counts[key]||0)+1
    }
  }
  return counts
})
const fields = [
  {key:'status', label:'状态'}, {key:'dataset_name', label:'数据集', read:jobDatasetLabel},
  {key:'task', label:'任务', read:taskName}, {key:'version', label:'数据版本', read:job => job.dataset_revision || 1},
  {key:'date', label:'提交日期', read:job => new Date(job.created_at).toLocaleDateString()},
]
const searchRows=computed(()=>findTasks(filterRows(rows.value,fields,conditions.value),'',keyword.value,jobDatasetLabel))
const counts=computed(()=>{
  const values={'':searchRows.value.length,active:0,成功:0,失败:0,已停止:0}
  for(const job of searchRows.value)values[runningStatuses.includes(job.status)?'active':job.status]++
  return values
})
const filtered=computed(()=>findTasks(searchRows.value,status.value,'',jobDatasetLabel))
const criteria=computed(()=>[conditions.value,status.value,keyword.value])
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
watch(criteria, () => { page.value = 1 }, {flush:'sync'})
rememberForm('task-list/'+props.module, () => ({filters:drafts.value,status:status.value,keyword:keyword.value,page:page.value,pageSize:pageSize.value}), saved => {
  drafts.value=saved.filters || []
  status.value=Object.hasOwn(scopes,saved.status)?saved.status:''
  keyword.value=saved.keyword||''
  if (pageSizes.includes(saved.pageSize)) pageSize.value=saved.pageSize
  page.value=saved.page || 1
})
// 只在进入列表、筛选或有新任务时自动选择，保留已完成任务的报告和手动收起状态。
const activeRows = computed(()=>filtered.value.filter(job=>runningStatuses.includes(job.status)))
watch([activeRows,()=>props.id,criteria], ([active,id,filters],[previous,oldId,oldFilters])=>{
  if(id)return
  if(filters!==oldFilters && !filtered.value.some(job=>job.id===trackingId.value))trackingId.value=''
  if(!active.length || active.some(job=>job.id===trackingId.value))return
  if(!oldId && filters===oldFilters && active.every(job=>previous?.some(old=>old.id===job.id)))return
  trackingId.value = (active.find(job=>job.status==='运行中') || active[0]).id
}, {immediate:true})
watch(() => filtered.value.length, count => { page.value = Math.min(page.value, Math.max(1, Math.ceil(count/pageSize.value))) })
watch(() => [props.module,props.id], () => { editing.value = null;canvasId.value='' })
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
  <el-select v-if="compact" class="task-module" :model-value="module" aria-label="选择任务模块" @change="selectModule">
    <el-option v-for="(label,key) in taskModules" :key="key" :value="key" :label="label+(activeByModule[key]?' · '+activeByModule[key]+' 个进行中':'')"/>
  </el-select>
  <el-tabs v-else :model-value="module" class="workbench-tabs" @update:model-value="selectModule">
    <el-tab-pane v-for="(label,key) in taskModules" :key="key" :name="key">
      <template #label>{{label}}<span v-if="activeByModule[key]" class="running-count" :aria-label="activeByModule[key]+' 个任务进行中'">{{activeByModule[key]}}</span></template>
    </el-tab-pane>
  </el-tabs>
  <template v-if="id">
    <a class="task-back" :href="taskUrl(module)">← 返回{{taskModules[module]}}任务列表</a>
    <TaskDetail :key="id" :id="id" :jobs="jobs" :stopping="stopping" show-canvas @view-canvas="canvasId=$event" @open="open" @edit="edit" @stop="emit('stop',$event)"/>
  </template>
  <section v-else class="panel task-history">
    <div class="panel-heading">
      <h2>历史任务</h2>
      <div class="task-scopes" role="group" aria-label="按任务状态筛选">
        <button v-for="(label,key) in scopes" :key="key" type="button" :aria-pressed="status===key" @click="status=key">{{label}} <b>{{counts[key]}}</b></button>
      </div>
      <span class="muted" role="status">显示 {{filtered.length}} / {{rows.length}} 个任务</span>
    </div>
    <TableFilters :key="module" v-model="drafts" :fields="fields" :rows="rows" :has-search="!!(keyword||status)" @reset="keyword='';status=''">
      <template #search><el-input v-model="keyword" clearable :prefix-icon="Search" placeholder="搜索任务、数据集或任务编号" aria-label="搜索任务、数据集或任务编号"/></template>
    </TableFilters>
    <div v-if="compact" class="compact-tasks">
      <p v-if="!visibleRows.length" class="muted">{{rows.length?'没有符合条件的任务':'该模块还没有提交过任务'}}</p>
      <article v-for="row in visibleRows" :key="row.id">
        <header><a :href="taskUrl(module,row.id)">{{taskName(row)}}</a><span class="task-id muted">#{{row.id.slice(0,8)}}</span><el-tag :type="taskStatusType(row.status)">{{row.status}}</el-tag></header>
        <div>{{jobDatasetLabel(row)}} · v{{row.dataset_revision||1}}</div>
        <div class="muted">{{new Date(row.created_at).toLocaleString()}} <TaskElapsed :job="row"/></div>
        <el-progress v-if="runningStatuses.includes(row.status)" :percentage="row.progress"/>
        <span class="job-message">{{taskSummary(row)}}</span>
        <div class="row-actions">
          <el-button link type="primary" @click="open(row)">{{row.status==='成功'?'查看报告':'查看详情'}}</el-button>
          <el-button link type="primary" @click="canvasId=row.id">查看流程画布</el-button>
          <el-button link @click="edit(row)">重新配置</el-button>
          <template v-if="runningStatuses.includes(row.status)">
            <el-button link @click="track(row)">查看输出</el-button>
            <el-button link type="danger" :loading="row.status==='停止中'||stopping.includes(row.id)" @click="emit('stop',row)">停止</el-button>
          </template>
        </div>
      </article>
    </div>
    <TableFrame v-else :max-height="theme.table==='fixed'?520:undefined" v-slot="{tableSize}">
      <el-table v-bind="tableSize" :data="visibleRows" row-key="id" stripe :empty-text="rows.length?'没有符合条件的任务':'该模块还没有提交过任务'">
        <el-table-column label="任务" min-width="136"><template #default="{row}"><a :href="taskUrl(module,row.id)">{{taskName(row)}}</a><span class="task-id muted" :title="row.id">#{{row.id.slice(0,8)}}</span></template></el-table-column>
        <el-table-column label="数据集" min-width="200" show-overflow-tooltip><template #default="{row}">{{jobDatasetLabel(row)}} · v{{row.dataset_revision||1}}</template></el-table-column>
        <el-table-column label="提交时间 / 耗时" min-width="166"><template #default="{row}">{{new Date(row.created_at).toLocaleString()}}<TaskElapsed class="task-time" :job="row"/></template></el-table-column>
        <el-table-column label="状态" width="86"><template #default="{row}"><el-tag :type="taskStatusType(row.status)">{{row.status}}</el-tag></template></el-table-column>
        <el-table-column label="进度与结果" min-width="170"><template #default="{row}">
          <div v-if="runningStatuses.includes(row.status)" class="track-row">
            <el-progress :percentage="row.progress"/>
            <el-button link type="primary" :aria-pressed="row.id===trackingId" @click="track(row)">{{row.id===trackingId?'跟踪中':'查看输出'}}</el-button>
          </div>
          <span class="job-message" :title="taskSummary(row)">{{taskSummary(row)}}</span>
        </template></el-table-column>
        <el-table-column label="操作" width="300" fixed="right"><template #default="{row}">
          <div class="row-actions">
            <el-button link type="primary" @click="open(row)">{{row.status==='成功'?'查看报告':'查看详情'}}</el-button>
            <el-button link type="primary" @click="canvasId=row.id">查看流程画布</el-button>
            <el-button link @click="edit(row)">重新配置</el-button>
            <el-button v-if="runningStatuses.includes(row.status)" link type="danger" :loading="row.status==='停止中'||stopping.includes(row.id)" @click="emit('stop',row)">停止</el-button>
          </div>
        </template></el-table-column>
      </el-table>
    </TableFrame>
    <el-pagination v-if="filtered.length>pageSizes[0]" v-model:current-page="page" v-model:page-size="pageSize" :page-sizes="pageSizes"
      :total="filtered.length" :pager-count="5" :layout="compact?'prev,slot,next':'sizes,prev,pager,next'"><span v-if="compact">{{page}} / {{Math.ceil(filtered.length/pageSize)}}</span></el-pagination>
  </section>
  <div v-if="!id&&trackingId" ref="tracker" class="task-tracker">
    <TaskDetail :key="trackingId" :id="trackingId" :jobs="jobs" :stopping="stopping" embedded tracking show-canvas @view-canvas="canvasId=$event"
      @progress="trackedState=$event" @stop="emit('stop',$event)" @open="open" @select="track" @close="trackingId=''"/>
  </div>
  <TaskReconfigure v-if="editing" :key="editing.id" :job="editing" :datasets="datasets" :catalog="catalog" :parameter-catalog="parameterCatalog" @close="editing=null" @created="created"/>
  <JobFlowViewer v-if="canvasId" :key="canvasId" :id="canvasId" :models="catalog" @close="canvasId=''"/>
</template>
<style scoped>
a{color:var(--accent-text);text-decoration:none}a:hover{text-decoration:underline}.task-back{display:inline-block;margin:0 0 14px}
.running-count{background:var(--el-color-primary-light-9);color:var(--accent-text);margin-left:6px;padding:2px 6px;border-radius:12px;font-size:var(--font-caption);line-height:1.2}
.task-history .panel-heading{flex-wrap:wrap}
.task-scopes{display:flex;align-items:center;flex-wrap:wrap;gap:4px;margin-right:auto}
.task-scopes button{display:flex;align-items:center;gap:6px;padding:5px 10px;border:1px solid transparent;background:transparent;color:var(--muted);border-radius:var(--radius)}
.task-scopes button:hover{background:var(--soft);color:var(--text)}
.task-scopes button[aria-pressed=true]{background:var(--el-color-primary-light-9);color:var(--accent-text);border-color:var(--el-color-primary-light-7);font-weight:600}
.task-scopes b{font-variant-numeric:tabular-nums}
.task-id{display:block;font-family:var(--code-font)}
.task-time{display:block;font-variant-numeric:tabular-nums}
.task-module{margin-bottom:12px}
.compact-tasks article{display:grid;gap:6px;padding:12px 0;border-top:1px solid var(--line-soft);overflow-wrap:anywhere}
.compact-tasks header,.row-actions{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.compact-tasks header a{font-weight:600}
.compact-tasks header .el-tag{margin-left:auto}
.row-actions .el-button{margin:0;min-height:28px}
.job-message{overflow-wrap:anywhere;display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden}
.track-row{display:flex;align-items:center;gap:6px}.track-row .el-progress{flex:1;min-width:0}
.track-row :deep(.el-progress__text){min-width:34px}
.task-tracker{scroll-margin-top:72px}
</style>
