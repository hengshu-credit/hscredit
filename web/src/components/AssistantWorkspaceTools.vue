<script setup>
import {computed,inject,ref,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {ArrowDown,ArrowRight,Connection,Download,EditPen,FolderOpened,Loading,Refresh,Tools} from '@element-plus/icons-vue'
import {download} from '../api'
import {runningStatuses} from '../exploration'
import {taskName,taskStatusType} from '../task-center'
import {assistantJobUrl,flowTools} from '../assistant-flow'
import {assistantToolAvailable} from '../assistant-guide'
import AssistantFlows from './AssistantFlows.vue'
import TaskElapsed from './TaskElapsed.vue'

const props=defineProps({dataset:Object,config:Object,busy:Boolean})
const emit=defineEmits(['suggest','quick','query','open'])
const jobs=inject('platformJobs',ref([]))
const refreshTasks=inject('refreshTaskList')
const tabs=[['tools','技能与工具',Tools],['flows','流程画布',Connection],['jobs','任务与制品',FolderOpened]]
const graph=computed(()=>props.dataset?.kind==='graph')
const active=ref(graph.value?'flows':'tools'),refreshing=ref(false),fileJob=ref(''),downloading=ref('')
const taskLimit=ref(8),fileLimit=ref(10)
const bound=computed(()=>!!props.dataset?.id)
const catalog=computed(()=>[
  ['内嵌技能',props.config?.skills?.filter(item=>item.name==='hsguide'||bound.value&&(!graph.value||item.name==='hsflow'))],
  ['MCP 工具',props.config?.tools?.filter(item=>assistantToolAvailable(item.name,props.dataset))],
])
const revision=computed(()=>props.dataset?.revision||1)
const currentJobs=computed(()=>bound.value?jobs.value.filter(job=>
  job.dataset_id===props.dataset.id&&job.dataset_revision===revision.value&&(!graph.value||job.kind==='flow')):[])
const visibleJobs=computed(()=>currentJobs.value.slice(0,taskLimit.value))
const activeJobs=computed(()=>currentJobs.value.filter(job=>runningStatuses.includes(job.status)).length)
const quick=[['fields','查询字段'],['target','标签分布'],['binning','分箱统计'],['select','IV 筛选'],['rule','规则评估'],['model','模型训练']]

// 普通任务与画布采用不同工具核对授权范围。
function queryable(job){
  const config=job.config||{}
  return ['model','strategy','explore','third_party'].includes(job.kind)
    &&!config.test_dataset&&!config.psi_dataset&&!config.evaluation_datasets?.length
}
const examples={
  ...flowTools,
  hsguide:['使用指南','请用 hsguide 说明 HSCredit 和 Web 平台分别适合什么场景，举一个从导入数据到查看结果的例子。只演示，不执行。'],
  hscredit_guide:['查询使用指南','请用 hscredit_guide 查一下分箱，简要说明用途、Web 操作步骤和 Python 示例。只演示，不执行。'],
  hsflow:['流程画布','请使用 hsflow 查看当前数据版本可用的流程算子，先与我确认任务和输入，再搭建可编辑的流程画布。'],
  hsbin:['单变量分箱','用 hsbin 对一个贷前数值字段做 5 箱等频分箱，解释各箱的坏样本率和 IV。请先和我确认分析字段和标签。'],
  hsselect:['特征筛选','用 hsselect 对贷前数值特征做 IV 筛选，阈值设为 0.02。先核对候选字段和目标标签，排除贷后信息。'],
  hsrule:['规则评估','用 hsrule 评估一条阈值规则。先确认字段、比较符、阈值和标签，再说明命中率、坏样本率与 LIFT。'],
  hscredit_fields:['查询字段','帮我检查当前数据集的字段类型、缺失数和唯一值数，并指出需要排查的标签泄漏风险。'],
  hscredit_target:['标签分布','请先核对当前数据集的目标字段和坏样本定义，再给出有效样本数、剔除样本数和坏样本率。'],
  hscredit_binning:['分箱统计','帮我选一个贷前变量做等频分箱，解读坏样本率、WOE 和 IV，检查风险趋势是否单调。'],
  hscredit_submit_job:['提交任务','我要对比逻辑回归和 WOE 评分卡，请先确认标签、特征和留出比例，等我确认后再提交训练。'],
  hscredit_job:['查询任务','请查询当前数据版本的任务进度和制品。如果任务已完成，帮我解读其中的关键指标。'],
  hscredit_skills:['查看技能目录','列出本次可调用的 HSCredit 技能、操作和需要提供的参数。'],
  hscredit_run_skill:['运行技能','帮我选用合适的内嵌技能筛选特征，并解读入选与剔除结果。先向我确认要使用的列和标签。'],
}
function suggest(item){
  const id=item.name==='hscredit_job'&&currentJobs.value.find(queryable)?.id
  const prefix=Object.hasOwn(flowTools,item.name)?'使用 '+item.name+'。':''
  const prompt=prefix+(examples[item.name]?.[1]||'说明 '+item.name+' 的用途和所需参数。')
  const withData=item.name!=='hsguide'&&!assistantToolAvailable(item.name)
  emit('suggest',id?prompt+' 任务编号为 '+id+'。':prompt,withData)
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
      <h3 v-if="bound&&!graph">本地快捷工具</h3>
      <div v-if="bound&&!graph" class="shortcut-row">
        <button v-for="[mode,label] in quick" :key="mode" type="button" :disabled="busy||!config" @click="emit('quick',mode)">{{label}}</button>
      </div>
      <p class="muted" v-if="!bound">可查询使用指南和画布算子。选择数据集后可使用分析工具。</p>
      <p class="muted" v-else-if="graph">图数据集可用流程画布工具。切换到表格数据集可使用本地快捷工具。</p>
      <p class="muted" v-else>{{config?.ready?'点击下方工具可编辑示例。原生对话中的数据引用仅本轮有效。':'快捷工具可直接在平台运行。配置模型后可使用下方对话示例。'}}</p>
      <template v-for="[title,entries] in catalog" :key="title">
        <h3 v-if="entries?.length">{{title}}<small>{{entries.length}}</small></h3>
        <button v-for="item in entries" :key="item.name" class="entry" type="button" :title="item.description"
          :disabled="busy||!config?.ready" @click="suggest(item)">
          <span><strong>{{examples[item.name]?.[0]||item.name}}</strong><code>{{item.name}}</code></span>
          <el-icon v-if="config.ready"><EditPen/></el-icon>
        </button>
      </template>
    </section>
    <AssistantFlows v-else-if="active==='flows'" role="tabpanel" :dataset="dataset" :busy="busy" :ready="config?.ready"
      @suggest="emit('suggest',$event,true)" @open="emit('open')"/>
    <section v-else :key="dataset?.id+'/'+revision" role="tabpanel" aria-label="任务与制品" class="workspace-scroll">
      <div v-if="bound" class="summary">
        <span>版本 {{revision}} · {{currentJobs.length}} 个任务<span v-if="activeJobs"> · {{activeJobs}} 个进行中</span></span>
        <el-button link :icon="Refresh" :loading="refreshing" @click="refresh">刷新</el-button>
      </div>
      <p v-if="!bound" class="muted">请选择数据集查看任务。</p>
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
          <button v-if="queryable(job)" type="button" :disabled="busy||!config" @click="emit('query',job.id)">
            {{job.status==='成功'?'查询结果':'查询进度'}}
          </button>
          <button v-if="job.kind==='flow'" type="button" :disabled="busy||!config?.ready"
            @click="emit('suggest','请使用 hscredit_flow_result 查询流程任务 job_id='+job.id+' 的进度与结果。',true)">引用流程任务</button>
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
.shortcut-row{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}
.shortcut-row button,.more{background:var(--soft);border:1px solid var(--line-soft);text-align:center;font-size:var(--font-caption);padding:6px 3px}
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
@container (max-width:250px){
  .shortcut-row{grid-template-columns:repeat(2,minmax(0,1fr))}
}
</style>
