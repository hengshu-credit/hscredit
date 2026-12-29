<script setup>
import {computed,inject,ref,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {ArrowDown,ArrowRight,Connection,Download,EditPen,FolderOpened,Loading,Refresh,Tools} from '@element-plus/icons-vue'
import {download} from '../api'
import {runningStatuses} from '../exploration'
import {taskName,taskStatusType} from '../task-center'
import {assistantJobUrl} from '../assistant-flow'
import {taskPrompt,workspaceActions} from '../assistant-actions'
import AssistantFlows from './AssistantFlows.vue'
import TaskElapsed from './TaskElapsed.vue'

const props=defineProps({dataset:Object,config:Object,busy:Boolean,ready:Boolean})
const emit=defineEmits(['suggest','open'])
const jobs=inject('platformJobs',ref([]))
const refreshTasks=inject('refreshTaskList')
const tabs=[['tools','技能与工具',Tools],['flows','流程画布',Connection],['jobs','任务与制品',FolderOpened]]
const graph=computed(()=>props.dataset?.kind==='graph')
const active=ref(graph.value?'flows':'tools'),refreshing=ref(false),fileJob=ref(''),downloading=ref('')
const taskLimit=ref(8),fileLimit=ref(10)
const bound=computed(()=>!!props.dataset?.id)
const catalog=computed(()=>workspaceActions(props.config,props.dataset))
const recent=computed(()=>catalog.value.flatMap(([,actions])=>actions).find(item=>item.name==='hscredit_recent_jobs'))
const revision=computed(()=>props.dataset?.revision||1)
const currentJobs=computed(()=>bound.value?jobs.value.filter(job=>
  job.dataset_id===props.dataset.id&&job.dataset_revision===revision.value&&(!graph.value||job.kind==='flow')):[])
const visibleJobs=computed(()=>currentJobs.value.slice(0,taskLimit.value))
const activeJobs=computed(()=>currentJobs.value.filter(job=>runningStatuses.includes(job.status)).length)

// 普通任务与画布采用不同工具核对授权范围。
function queryable(job){
  const config=job.config||{}
  return ['model','strategy','explore','third_party'].includes(job.kind)
    &&!config.test_dataset&&!config.psi_dataset&&!config.evaluation_datasets?.length
}
function suggest({prompt,withData}){
  emit('suggest',prompt,withData)
}
function inspect(job){
  try{emit('suggest',taskPrompt(job),true)}catch(error){ElMessage.warning(error.message)}
}
async function refresh(){
  if(refreshing.value||!bound.value)return
  refreshing.value=true
  try{await refreshTasks()}catch(error){ElMessage.error(error.message)}
  finally{refreshing.value=false}
}
watch([()=>props.dataset?.id,revision],()=>{
  taskLimit.value=8
  fileJob.value=''
  if(active.value==='jobs')refresh()
  else if(graph.value)active.value='flows'
})
watch(active,value=>{if(value==='jobs')refresh()})
function changeTab(event){
  const index=tabs.findIndex(([key])=>key===active.value)
  const next=(index+(event.key==='ArrowLeft'?-1:1)+tabs.length)%tabs.length
  active.value=tabs[next][0]
  event.currentTarget.children[next].focus()
}
function showFiles(id){
  fileJob.value=fileJob.value===id?'':id
  fileLimit.value=10
}
const files=computed(()=>{
  const job=visibleJobs.value.find(item=>item.id===fileJob.value)
  if(job?.status!=='成功')return []
  // 先列报告和模型，图表按需展开。仅呈现平台实际登记的制品。
  const list=job.artifacts||[]
  return [...list.filter(f=>/\.(xlsx|joblib)$/.test(f)),...list.filter(f=>!/\.(xlsx|joblib)$/.test(f))]
})
async function save(job,file){
  if(downloading.value||job.status!=='成功'||!job.artifacts.includes(file))return
  downloading.value=job.id+'/'+file
  try{await download(job.id,file)}catch(error){ElMessage.error(error.message)}
  finally{downloading.value=''}
}
</script>

<template>
  <aside class="assistant-workspace-tools" aria-label="风控工作区">
    <div role="tablist" class="workspace-tabs" aria-label="工作区内容" @keydown.left.prevent="changeTab" @keydown.right.prevent="changeTab">
      <button v-for="[key,label,icon] in tabs" :key="key" type="button" role="tab" :aria-selected="active===key"
        :tabindex="active===key?0:-1" @click="active=key">
        <el-icon><component :is="icon"/></el-icon>{{label}}
      </button>
    </div>
    <slot/>
    <section v-if="active==='tools'" role="tabpanel" aria-label="技能与工具" class="workspace-scroll">
      <p class="muted" v-if="!bound">可直接查数据集和任务。选择下方操作填入草稿，发送前可补充数据集名称或用 @ 指定版本。</p>
      <p class="muted" v-else-if="graph">图数据集可用流程画布工具。数据引用仅本轮有效。</p>
      <p class="muted" v-else>选择操作填入草稿，核对后发送。分析时附上所选数据版本，引用仅本轮有效。</p>
      <template v-for="[title,entries] in catalog" :key="title">
        <h3 v-if="entries?.length">{{title}}<small>{{entries.length}}</small></h3>
        <button v-for="item in entries" :key="item.name" class="entry" type="button" :title="item.description"
          :disabled="busy||!ready" @click="suggest(item)">
          <span><strong>{{item.label}}</strong><code>{{item.name}}</code></span>
          <el-icon v-if="ready"><EditPen/></el-icon>
        </button>
      </template>
    </section>
    <AssistantFlows v-else-if="active==='flows'" role="tabpanel" :dataset="dataset" :busy="busy" :ready="ready"
      @suggest="emit('suggest',$event,true)" @open="emit('open')"/>
    <section v-else :key="dataset?.id+'/'+revision" role="tabpanel" aria-label="任务与制品" class="workspace-scroll">
      <div v-if="bound" class="summary">
        <span>版本 {{revision}} · {{currentJobs.length}} 个任务<span v-if="activeJobs"> · {{activeJobs}} 个进行中</span></span>
        <el-button link :icon="Refresh" :loading="refreshing" @click="refresh">刷新</el-button>
      </div>
      <template v-if="!bound">
        <p class="muted">选择数据集查看此版本的任务和制品，或请助手直接查询平台最近任务。</p>
        <el-button v-if="recent" :icon="EditPen" :disabled="busy||!ready" @click="suggest(recent)">{{recent.label}}（加入草稿）</el-button>
      </template>
      <p v-else-if="!currentJobs.length" class="muted" role="status">{{refreshing?'正在获取任务…':'当前版本还没有任务。'}}</p>
      <article v-for="job in visibleJobs" :key="job.id">
        <div class="task-heading">
          <a :href="assistantJobUrl(job)" :title="'打开任务 '+job.id" @click="emit('open')">
            {{taskName(job)}}<el-icon><ArrowRight/></el-icon>
          </a>
          <el-tag :type="taskStatusType(job.status)" size="small">{{job.status}}</el-tag>
        </div>
        <div class="stamp"><span :title="job.id">#{{job.id.slice(0,8)}}</span><time>{{new Date(job.created_at).toLocaleString()}}</time></div>
        <template v-if="runningStatuses.includes(job.status)">
          <el-progress :percentage="job.progress||0" :stroke-width="4"/>
          <TaskElapsed :job="job"/>
        </template>
        <div class="actions">
          <button v-if="job.status==='成功'&&job.artifacts?.length" type="button" :aria-expanded="fileJob===job.id" @click="showFiles(job.id)">
            <el-icon><ArrowDown v-if="fileJob===job.id"/><ArrowRight v-else/></el-icon>制品 · {{job.artifacts.length}}
          </button>
          <button v-if="queryable(job)||job.kind==='flow'" type="button" :disabled="busy||!ready"
            title="将任务编号和数据引用加入草稿" @click="inspect(job)">
            <el-icon><EditPen/></el-icon>{{job.status==='失败'?'排查失败原因':job.status==='成功'?'解读任务结果':'查询任务进度'}}
          </button>
        </div>
        <div v-if="fileJob===job.id&&files.length" class="files">
          <button v-for="file in files.slice(0,fileLimit)" :key="file" type="button" :title="'下载 '+file" :aria-label="'下载 '+file"
            :disabled="!!downloading" @click="save(job,file)">
            <el-icon v-if="downloading===job.id+'/'+file" class="is-loading"><Loading/></el-icon>
            <el-icon v-else><Download/></el-icon><span>{{file}}</span>
          </button>
          <button v-if="files.length>fileLimit" type="button" @click="fileLimit+=10">显示更多制品</button>
        </div>
      </article>
      <button v-if="currentJobs.length>taskLimit" type="button" class="more" @click="taskLimit+=8">显示更多任务</button>
    </section>
  </aside>
</template>

<style scoped>
.assistant-workspace-tools{display:flex;flex-direction:column;min-width:0;min-height:0;height:100%;overflow:hidden;container-type:inline-size;background:var(--surface);color:var(--text);border-left:1px solid var(--line-soft)}
.workspace-tabs,.workspace-tabs button,.entry,.entry span,.summary,.task-heading,.task-heading a,.stamp,.actions,.actions button,.files button,h3{display:flex;align-items:center;gap:6px;min-width:0}
button{background:transparent;border:0;color:inherit;text-align:left;padding:0}
button:disabled{color:var(--muted);cursor:not-allowed}
button:enabled:hover{color:var(--accent-text);background:var(--accent-soft)}
.workspace-tabs{flex:none;border-bottom:1px solid var(--line-soft);padding:0 10px}
.workspace-tabs button{flex:1;justify-content:center;height:42px;color:var(--muted);border-bottom:2px solid transparent}
.workspace-tabs button[aria-selected=true]{color:var(--accent-text);border-color:var(--accent);font-weight:600}
.workspace-tabs button:focus-visible{outline-offset:-2px}
.workspace-scroll{flex:1;min-height:0;overflow:auto;padding:14px;overscroll-behavior:contain}
h3{font-size:var(--font-body);margin:18px 0 8px}
h3:first-child{margin-top:0}
h3 small,.summary,.stamp,code{font-size:var(--font-caption);color:var(--muted)}
p{margin:10px 0}
.more{background:var(--soft);border:1px solid var(--line-soft);text-align:center;font-size:var(--font-caption);padding:6px 3px}
.entry{width:100%;border-bottom:1px solid var(--line-soft);padding:9px 6px;justify-content:space-between}
.entry span{flex-wrap:wrap;column-gap:10px;row-gap:1px;align-items:baseline}
.entry strong{font-weight:500}
.entry code{font-family:var(--code-font);overflow-wrap:anywhere}
.entry .el-icon{flex:none;color:var(--muted)}
.summary,.task-heading{justify-content:space-between}
.summary{margin-bottom:10px}
.summary span{overflow-wrap:anywhere}
article{padding:10px;background:var(--soft);border:1px solid var(--line-soft);margin-bottom:10px}
.task-heading a,.actions button,.files button{color:var(--accent-text);text-decoration:none}
.task-heading a:hover{text-decoration:underline}
.stamp{flex-wrap:wrap;margin-top:4px;font-variant-numeric:tabular-nums}
.stamp span{font-family:var(--code-font)}
.el-progress{margin-top:8px}
.actions{justify-content:flex-end;flex-wrap:wrap}
.actions:not(:empty){margin-top:8px}
.actions button,.files button{padding:4px 6px;font-size:var(--font-caption)}
.actions button:first-child[aria-expanded]{margin-right:auto}
.files{margin-top:8px;padding-top:6px;border-top:1px solid var(--border)}
.files button{width:100%}
.files .el-icon{flex:none}
.files span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.more{width:100%}
@container (max-width:360px){
  .workspace-scroll{padding:10px}
  .workspace-tabs button{font-size:var(--font-caption)}
  .workspace-tabs .el-icon{display:none}
}
</style>
