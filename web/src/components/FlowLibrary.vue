<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {computed, inject, onMounted, onScopeDispose, reactive, ref, watch} from 'vue'
import {ElMessage} from 'element-plus'
import {Plus, Refresh, Search} from '@element-plus/icons-vue'
import TaskDetail from './TaskDetail.vue'
import TableFrame from './TableFrame.vue'
import {api} from '../api'
import {flowCanvasDraftKey, readDraft, rememberForm, writeDraft} from '../form-drafts'
import {pageSizes, useTablePagination} from '../table-pagination'
import {flowReportUrl, taskModule, taskStatusType, taskUrl} from '../task-center'
import {windowMessageBox} from '../window-message-box'

const {datasetLabel}=useDatasetLabels()
const props = defineProps({jobs: {type: Array, default: () => []}, datasets: {type: Array, default: () => []}, compact:Boolean, stopping:{type:Array,default:()=>[]}})
const emit = defineEmits(['created','stop','open'])
function reportLink(id){
  const job=jobsById.value.get(id)
  return job&&job.kind!=='flow'?taskUrl(taskModule(job),id):flowReportUrl(id,location.hash)
}
function openReport(job){
  if(job.kind&&job.kind!=='flow')location.hash=taskUrl(taskModule(job),job.id)
  else emit('open',job)
}
const theme = inject('platformTheme')
const flows = ref([]), pending = ref(''), loading = ref(false), error = ref('')
const emptyFilters = () => ({query:'', status:'', datasetId:'', revision:'', createdRange:null, updatedRange:null})
const draft = reactive(emptyFilters()), applied = ref(emptyFilters())
const submittedId = defineModel('submittedId',{type:String,default:''})
const defaultTimes = [new Date(2000,0,1), new Date(2000,0,1,23,59,59)]
const {page, pageSize, pageRows} = useTablePagination()
const jobsById = computed(() => new Map(props.jobs.map(job => [job.id, job])))
const sourceIds = computed(() => [...new Set(flows.value.map(row => row.source?.id).filter(Boolean))])
const versions = computed(() => [...new Set(flows.value.map(row => row.revision))].sort((a,b)=>a-b))
const formatTime = value => value ? new Date(value).toLocaleString('zh-CN',{hour12:false}) : '—'
function runStatus(row){
  return row.job_id ? jobsById.value.get(row.job_id)?.status || '已关联' : '未关联'
}
const statusOptions = computed(()=>[...new Set(flows.value.map(runStatus))])
const hasFilters = computed(()=>Object.values(applied.value).some(Boolean))
function suggestNames(input, show){
  const term = input.trim().toLocaleLowerCase()
  const names = [...new Set(flows.value.map(row=>row.name))]
  show(names.filter(name=>name.toLocaleLowerCase().includes(term)).map(value=>({value})))
}
function inRange(timestamp, range){
  if (!range?.length) return true
  const time = Date.parse(timestamp)
  // 选择器精确到秒，包含结束秒内写入的所有记录。
  return time >= Number(range[0]) && time < Number(range[1]) + 1000
}
const filtered = computed(() => {
  const f = applied.value, term = f.query.trim().toLocaleLowerCase()
  return flows.value.filter(flow => flow.name.toLocaleLowerCase().includes(term)
    && (!f.status || runStatus(flow) === f.status)
    && (!f.datasetId || flow.source?.id===f.datasetId)
    && (!f.revision || flow.revision===f.revision)
    && inRange(flow.created_at,f.createdRange) && inRange(flow.updated_at,f.updatedRange))
})
const visibleRows = computed(()=>pageRows(filtered.value))
function search(){
  applied.value = {...draft,query:draft.query.trim()}
  page.value = 1
}
function reset(){
  Object.assign(draft,emptyFilters())
  search()
}
function legacyRange(value){
  if (!value) return null
  const start = new Date(Number(value)), end = new Date(start)
  start.setHours(0,0,0,0)
  end.setHours(23,59,59,0)
  return [start.getTime(),end.getTime()]
}
rememberForm('flow-library/list', () => ({draft:{...draft}, applied:applied.value, page:page.value, size:pageSize.value}), saved => {
  const restored = saved.applied || {query:saved.query||'', status:saved.status||'', datasetId:saved.datasetId||'', revision:saved.revision||'',
    createdRange:legacyRange(saved.createdDay), updatedRange:legacyRange(saved.updatedDay)}
  applied.value = {...emptyFilters(),...restored}
  Object.assign(draft, saved.draft || restored)
  if (pageSizes.includes(saved.size)) pageSize.value = saved.size
  page.value = saved.page || 1
})
function clampPage(){
  page.value = Math.min(page.value, Math.max(1, Math.ceil(filtered.value.length / pageSize.value)))
}
watch(()=>filtered.value.length, clampPage)
let request
async function refresh(){
  request?.abort()
  const current = new AbortController()
  request = current
  loading.value = true
  error.value = ''
  try {
    const rows = await api('/flows', {signal:current.signal})
    if (!current.signal.aborted) { flows.value = rows; clampPage() }
  } catch (e) {
    if (!current.signal.aborted) error.value = e.message
  } finally {
    if (request === current) loading.value = false
  }
}
onMounted(refresh)
onScopeDispose(() => request?.abort())

function updateEditorFile(row, saved){
  const draft = readDraft(flowCanvasDraftKey)
  if (draft?.file?.id !== row.id) return
  if (!saved) {
    writeDraft(flowCanvasDraftKey, draft.dirty ? {...draft, file:null} : {})
  } else if (draft.file.revision === row.revision) {
    const jobId=(!draft.dirty || draft.jobId===row.job_id) ? saved.job_id : draft.jobId
    writeDraft(flowCanvasDraftKey, {...draft, file:saved, jobId})
  }
}
async function manage(row, action){
  if (!row || pending.value) return
  pending.value = row.id
  try {
    if (action === 'delete') {
      await windowMessageBox.confirm('删除「'+row.name+'」？历史运行与报告仍可在任务管理中查看。','删除画布',{
        type:'warning', confirmButtonText:'删除', cancelButtonText:'取消', closeOnClickModal:false,
      })
      await api('/flows/'+row.id+'?expected_revision='+row.revision, {method:'DELETE'})
      updateEditorFile(row, null)
      ElMessage.success('已删除画布')
    } else if (action === 'run') {
      const {job,flow}=await api('/flows/'+row.id+'/run?expected_revision='+row.revision,{method:'POST'})
      updateEditorFile(row,flow)
      submittedId.value=job.id
      emit('created',job)
      ElMessage.success('已提交「'+row.name+'」')
    }
    await refresh()
  } catch (e) {
    if (e instanceof Error) { ElMessage.error(e.message); await refresh() }
  } finally {
    pending.value = ''
  }
}
</script>

<template>
  <section class="panel canvas-library" aria-label="画布管理">
    <div class="library-tools">
      <label class="library-filter filter-name"><span>画布名称</span>
        <el-autocomplete v-model="draft.query" :fetch-suggestions="suggestNames" :debounce="0" clearable :prefix-icon="Search" placeholder="搜索画布名称" aria-label="搜索画布名称"/>
      </label>
      <label class="library-filter"><span>运行状态</span>
        <el-select v-model="draft.status" clearable filterable placeholder="全部状态" aria-label="运行状态">
          <el-option v-for="value in statusOptions" :key="value" :value="value" :label="value"/>
        </el-select>
      </label>
      <label class="library-filter"><span>主数据集</span>
        <el-select v-model="draft.datasetId" clearable filterable placeholder="全部数据集" aria-label="主数据集">
          <el-option v-for="id in sourceIds" :key="id" :value="id" :label="datasetLabel(id)||id"/>
        </el-select>
      </label>
      <label class="library-filter"><span>画布版本</span>
        <el-select v-model="draft.revision" clearable filterable placeholder="全部版本" aria-label="画布版本">
          <el-option v-for="version in versions" :key="version" :value="version" :label="'v'+version"/>
        </el-select>
      </label>
      <label class="library-filter"><span>创建时间</span>
        <el-date-picker v-model="draft.createdRange" type="datetimerange" value-format="x" format="YYYY-MM-DD HH:mm:ss" :default-time="defaultTimes" clearable start-placeholder="开始时间" end-placeholder="结束时间" aria-label="创建时间"/>
      </label>
      <label class="library-filter"><span>更新时间</span>
        <el-date-picker v-model="draft.updatedRange" type="datetimerange" value-format="x" format="YYYY-MM-DD HH:mm:ss" :default-time="defaultTimes" clearable start-placeholder="开始时间" end-placeholder="结束时间" aria-label="更新时间"/>
      </label>
      <div class="filter-actions"><el-button type="primary" @click="search">查询</el-button><el-button @click="reset">重置</el-button></div>
      <div class="library-actions">
        <span class="muted" role="status">{{loading?'正在读取…':hasFilters?'匹配 '+filtered.length+' / '+flows.length+' 个画布':'共 '+flows.length+' 个画布'}}</span>
        <el-button :icon="Refresh" :loading="loading" :disabled="!!pending" aria-label="刷新" title="刷新" @click="refresh"><span class="refresh-label">刷新</span></el-button>
        <el-button tag="a" href="#flow/new" type="primary" :icon="Plus">新建画布</el-button>
      </div>
    </div>
    <el-alert v-if="error" :title="error" type="error" :closable="false"/>
    <TableFrame :max-height="theme.table==='fixed'?560:undefined" v-slot="{tableSize}">
      <el-table v-bind="tableSize" :data="visibleRows" row-key="id" stripe
        :empty-text="loading?'正在读取画布…':error?'画布列表读取失败':flows.length?'没有匹配的画布':'还没有已保存的画布'">
        <el-table-column label="画布名称" min-width="215" show-overflow-tooltip>
          <template #default="{row}"><a :href="'#flow/saved/'+row.id">{{row.name}}</a></template>
        </el-table-column>
        <el-table-column prop="node_count" label="节点数" width="72"/>
        <el-table-column prop="edge_count" label="连线数" width="72"/>
        <el-table-column prop="group_count" label="分组数" width="72"/>
        <el-table-column label="主数据集" min-width="180" show-overflow-tooltip><template #default="{row}">{{datasetLabel(row.source?.id)||row.source?.id||'—'}}</template></el-table-column>
        <el-table-column label="数据版本" width="85"><template #default="{row}">{{row.source?'v'+row.source.revision:'—'}}</template></el-table-column>
        <el-table-column label="画布版本" width="85"><template #default="{row}">v{{row.revision}}</template></el-table-column>
        <el-table-column label="创建时间" min-width="154"><template #default="{row}">{{formatTime(row.created_at)}}</template></el-table-column>
        <el-table-column label="更新时间" min-width="154"><template #default="{row}">{{formatTime(row.updated_at)}}</template></el-table-column>
        <el-table-column label="最近提交时间" min-width="154"><template #default="{row}">{{formatTime(jobsById.get(row.job_id)?.created_at)}}</template></el-table-column>
        <el-table-column label="运行状态" width="90"><template #default="{row}">
          <el-tag v-if="row.job_id" :type="taskStatusType(runStatus(row))" size="small">{{runStatus(row)}}</el-tag>
          <span v-else class="muted">—</span>
        </template></el-table-column>
        <el-table-column label="操作" width="181" :fixed="compact?false:'right'"><template #default="{row}">
          <el-button link type="primary" tag="a" :href="'#flow/saved/'+row.id">编辑</el-button>
          <el-button v-if="row.job_id" link type="primary" tag="a" :href="reportLink(row.job_id)">报告</el-button>
          <el-button v-else link disabled title="尚无关联运行">报告</el-button>
          <el-button link type="primary" :disabled="!!pending||!row.source" :title="!row.source?'请先编辑画布并绑定数据来源':undefined" @click.stop="manage(row,'run')">运行</el-button>
          <el-button link type="danger" :disabled="!!pending" @click.stop="manage(row,'delete')">删除</el-button>
        </template></el-table-column>
      </el-table>
    </TableFrame>
    <el-pagination v-if="filtered.length>pageSizes[0]" v-model:current-page="page" v-model:page-size="pageSize" :total="filtered.length" :page-sizes="pageSizes" :pager-count="5" layout="sizes,prev,pager,next"/>
  </section>
  <TaskDetail v-if="submittedId" :key="submittedId" :id="submittedId" :jobs="jobs" :stopping="stopping" embedded
    @open="openReport" @stop="emit('stop',$event)"/>
</template>

<style scoped>
.library-tools,.library-actions{display:flex;align-items:center;gap:8px}
.canvas-library{container-type:inline-size}
.library-tools{margin:0 0 14px;gap:10px 16px;flex-wrap:wrap}
.library-filter{display:flex;align-items:center;gap:6px;min-width:0}
.library-filter>span{flex:none;font-size:var(--font-body)}
.library-filter :deep(.el-input),.library-filter :deep(.el-select){width:140px;min-width:0}
.filter-name :deep(.el-autocomplete){width:190px;min-width:0}
.filter-name :deep(.el-input){width:100%}
.library-filter :deep(.el-date-editor--datetimerange){width:320px;max-width:100%;min-width:0;box-sizing:border-box}
.filter-actions{display:flex;align-items:center}

.library-actions{margin-inline-start:auto;flex:none}
.library-actions .el-button+.el-button{margin:0}
.canvas-library a:not(.el-button){color:var(--accent-text);text-decoration:none}
.canvas-library a:not(.el-button):hover{text-decoration:underline}
@container (max-width:400px){
  .library-actions{gap:4px}
  .library-tools .el-button{padding-inline:7px}
  .refresh-label{display:none}
  .library-actions :deep(.el-icon+span:has(.refresh-label)){margin-left:0}
}
@container (max-width:320px){
  .library-tools .el-button{padding-inline:4px}
  .library-actions>a :deep(.el-icon){display:none}
  .library-actions>a :deep(.el-icon+span){margin-left:0}
}
@container (max-width:950px){
  .library-tools{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
  .library-actions{grid-column:1/-1}
  .library-filter :deep(.el-input),.library-filter :deep(.el-select),.filter-name :deep(.el-autocomplete),.library-filter :deep(.el-date-editor--datetimerange){width:100%}
  .library-filter:has(.el-date-editor--datetimerange){grid-column:span 2}
}
@container (max-width:640px){
  .library-tools{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
  .library-filter{flex-direction:column;align-items:stretch;gap:4px}
}
</style>
