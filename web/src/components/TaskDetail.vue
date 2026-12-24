<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {computed, defineAsyncComponent, ref, shallowRef, watch} from 'vue'
import {ElMessage} from 'element-plus'
import {api, download} from '../api'
import {runningStatuses} from '../exploration'
import {taskName, taskStatusType} from '../task-center'
import {appendOutput, followOutput} from '../task-output'
import BatchResultPicker from './BatchResultPicker.vue'
import WorkbookReport from './WorkbookReport.vue'
import ReportImage from './ReportImage.vue'
import DataTable from './DataTable.vue'
import {useReportDataset,useTargetLabels} from '../use-field-labels'

const FlowRunCanvas = defineAsyncComponent(()=>import('./FlowRunCanvas.vue'))
const {jobDatasetLabel}=useDatasetLabels()
const props = defineProps({id:String, jobs:Array, stopping:Array, embedded:Boolean, tracking:Boolean, operators:Object})
const emit = defineEmits(['open','edit','stop','select','loaded','close','progress'])
const summary = computed(() => props.jobs.find(job => job.id === props.id))
const detail = ref(null), error = ref(''), retry = ref(0), imageIndex = ref(0)
const outputText = ref(''), outputBox = ref(null), following = ref(true)
const latest = shallowRef(null), preview = shallowRef(null)
const job = computed(() => {
  const base = detail.value || summary.value
  return base && latest.value ? {...base, ...latest.value} : base
})
const active = computed(()=>runningStatuses.includes(job.value?.status))
function scrollOutput() {
  const box = outputBox.value
  if(box && following.value) box.scrollTop = box.scrollHeight
}
watch(outputText, scrollOutput, {flush:'post'})
function onScroll({target}) {
  following.value = target.scrollHeight - target.scrollTop - target.clientHeight < 16
}
watch([() => props.id, retry], async ([id], _, onCleanup) => {
  const controller = new AbortController(), {signal} = controller
  onCleanup(() => controller.abort())
  error.value = outputText.value = ''
  detail.value = latest.value = preview.value = null
  following.value = true
  async function loadDetail(){
    try{
      const record = await api('/jobs/'+id,{signal})
      if(signal.aborted)return
      detail.value=record
      emit('loaded',record)
    }catch(e){if(!signal.aborted)error.value=e.message}
  }
  if(!summary.value || (!active.value && !props.tracking)) await loadDetail()
  if(signal.aborted || error.value || (!active.value && !props.tracking && job.value.status==='成功'))return
  followOutput(id,api,signal,(state,output)=>{
    if(props.tracking && output.workbooks)state.artifacts=output.workbooks
    if((!props.tracking && state.flow_execution) || ['progress','status','message'].some(key=>latest.value?.[key]!==state[key])){
      latest.value=state
      if(props.tracking)emit('progress',state)
    }
    outputText.value=appendOutput(outputText.value,output)
    if(state.status==='成功' && outputText.value)outputText.value=outputText.value.trimEnd()+'\n100%  '+state.message
    if(state.status!=='运行中')preview.value=null
    else if(output.preview)preview.value=output.preview
    // 列表下方只按文件名分页读取工作簿，完整分析数据仅在详情页加载。
    if(!props.tracking && !active.value && detail.value?.status!==state.status)loadDetail()
  },message=>{error.value=message})
}, {immediate:true})
const files = computed(() => job.value?.artifacts || [])
const fieldSource=useReportDataset(()=>job.value)
const {reportLabel}=useTargetLabels(()=>job.value?.config,()=>fieldSource.value,()=>job.value)
const tuningTables=computed(()=>job.value?.kind==='flow'?Object.entries(job.value.result?.tables||{}).filter(([name])=>name.endsWith(' / 最佳参数')||name.endsWith(' / 搜索试验')):[])
const images = computed(() => [...(job.value?.result?.images || []), ...Object.values(job.value?.result?.visuals || {}).flatMap(v => v.images || [])])
async function save(file) {
  try { await download(props.id, file) } catch (e) { ElMessage.error(e.message) }
}
</script>
<template>
  <div v-if="error" class="panel" role="alert">{{error}} <el-button @click="retry++">重新加载</el-button></div>
  <template v-if="job">
    <section class="panel">
      <div class="panel-heading"><div><h2>{{tracking?'任务跟踪 · '+taskName(job):embedded?'本次任务结果':taskName(job)}} <el-tag :type="taskStatusType(job.status)">{{job.status}}</el-tag></h2>
        <p class="muted">{{jobDatasetLabel(job)}} · 版本 {{job.dataset_revision||1}} · {{new Date(job.created_at).toLocaleString()}}</p></div>
        <div class="task-actions"><el-button v-if="active" :loading="job.status==='停止中'||stopping.includes(id)" @click="emit('stop',job)">停止任务</el-button>
          <el-button v-if="embedded" @click="emit('open',job)">{{job.status==='成功'||job.kind==='flow'?'查看报告':'任务详情'}}</el-button>
          <el-button v-else @click="emit('edit',job)">重新配置并执行</el-button>
          <el-button v-if="tracking" @click="emit('close')">收起</el-button></div>
      </div>
      <BatchResultPicker :job="job" @select="emit(embedded?'select':'open',$event)"/>
      <el-progress v-if="active || (tracking && job.status==='成功')" :percentage="job.progress" :status="job.status==='成功'?'success':undefined"/>
      <p v-if="job.status!=='成功'||job.message!=='任务完成'" role="status">{{job.message}}</p>
      <div v-if="outputText || active" class="task-output">
        <div class="output-heading"><strong>运行输出</strong>
          <el-button v-if="!following" link type="primary" @click="following=true;scrollOutput()">回到最新</el-button>
        </div>
        <pre ref="outputBox" tabindex="0" aria-label="运行输出" @scroll="onScroll">{{outputText || (job.status==='排队中'?'任务启动后将在这里显示输出。':'等待工作进程输出…')}}</pre>
      </div>
      <FlowRunCanvas v-if="!tracking&&job.kind==='flow'&&job.config?.flow_graph" :key="id" :graph="job.config.flow_graph"
        :operators="operators" :source-names="job.dataset_paths" :status="job.status" :execution="job.flow_execution"/>
      <template v-if="job.status==='失败'"><div v-for="(rows,name) in job.result?.tables" :key="name"><h3>{{reportLabel(name)}}</h3><DataTable :rows="rows"/></div></template>
    </section>
    <section v-if="preview?.title && preview.rows?.length" class="panel">
      <div class="panel-heading"><h2>阶段结果 · {{reportLabel(preview.title)}}</h2><span class="muted">预览 {{preview.rows.length}} / {{preview.total}} 行，最多 16 列</span></div>
      <DataTable :rows="preview.rows" :show-tools="false" compact/>
    </section>
    <section v-else-if="preview?.rows?.length" class="panel">
      <div class="panel-heading"><h2>变量综合统计预览</h2><span class="muted">已显示 {{preview.rows.length}} / {{job.config.features.length}} 个字段</span></div>
      <p class="muted">报告仍在生成，最多预览 2000 个字段。完成后可下载完整 Excel 报告。</p>
      <DataTable :rows="preview.rows"/>
    </section>
    <section v-if="job.status==='成功'&&tuningTables.length" class="panel"><h2>超参数搜索结果</h2>
      <details v-for="[name,rows] in tuningTables" :key="name" :open="name.endsWith(' / 最佳参数')"><summary>{{reportLabel(name)}}</summary><DataTable :rows="rows"/></details>
    </section>
    <WorkbookReport v-if="job.status==='成功'&&files.some(f=>f.endsWith('.xlsx'))" :key="id" :job="job" :field-source="fieldSource||null"/>
    <section v-if="!embedded" class="panel"><el-collapse>
      <el-collapse-item v-if="images.length" title="报告图表" name="images">
        <el-select v-model="imageIndex" aria-label="选择报告图表"><el-option v-for="(img,i) in images" :key="img.file" :value="i" :label="reportLabel(img.title)"/></el-select>
        <ReportImage v-if="images[imageIndex]" :job="id" :file="images[imageIndex].file" :title="reportLabel(images[imageIndex].title)"/>
      </el-collapse-item>
      <el-collapse-item v-if="files.some(f=>!f.endsWith('.xlsx')&&!f.endsWith('.png'))" title="其他产物"><div class="download-bar">
        <el-button v-for="file in files.filter(f=>!f.endsWith('.xlsx')&&!f.endsWith('.png'))" :key="file" @click="save(file)">{{file}}</el-button></div></el-collapse-item>
      <el-collapse-item title="本次运行配置"><pre>{{JSON.stringify(job.config,null,2)}}</pre></el-collapse-item>
    </el-collapse></section>
  </template>
  <p v-else-if="!error" class="panel muted" role="status">正在读取任务详情…</p>
</template>
<style scoped>
.task-actions{display:flex;flex-wrap:wrap;gap:8px}
.task-actions .el-button{margin:0}
.panel-heading h2{overflow-wrap:anywhere}
.output-heading{display:flex;align-items:center;justify-content:space-between;min-height:26px;margin-bottom:6px}
.task-output pre{margin:0;background:var(--soft);border:1px solid var(--line-soft);border-radius:var(--radius);padding:10px 12px;max-height:180px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font:var(--font-body)/1.7 var(--code-font);color:var(--text)}
</style>
