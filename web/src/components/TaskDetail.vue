<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {computed, defineAsyncComponent, inject, ref, shallowRef, watch} from 'vue'
import {ElMessage} from 'element-plus'
import {api, download} from '../api'
import {runningStatuses} from '../exploration'
import {chartTitle, taskName, taskStatusType} from '../task-center'
import {appendOutput, followOutput} from '../task-output'
import {profileValue} from '../column-profile'
import BatchResultPicker from './BatchResultPicker.vue'
import TaskOutput from './TaskOutput.vue'
import WorkbookReport from './WorkbookReport.vue'
import ModelComparison from './ModelComparison.vue'
import ReportImage from './ReportImage.vue'
import {chartImages} from '../use-image'
import DataTable from './DataTable.vue'
import {useReportDataset,useTargetLabels} from '../use-field-labels'

const FlowRunCanvas = defineAsyncComponent(()=>import('./FlowRunCanvas.vue'))
const {jobDatasetLabel}=useDatasetLabels()
const props = defineProps({id:String, jobs:Array, stopping:Array, embedded:Boolean, tracking:Boolean, liveOnly:Boolean, operators:Object, canvasEditor:Boolean, showCanvas:Boolean})
const emit = defineEmits(['open','edit','stop','select','loaded','close','progress','view-canvas'])
const summary = computed(() => props.jobs.find(job => job.id === props.id))
const refreshTaskList=inject('refreshTaskList',null)
const detail = ref(null), error = ref(''), retry = ref(0), imageIndex = ref(0)
const outputText = ref('')
const latest = shallowRef(null), preview = shallowRef(null)
const job = computed(() => {
  const base = detail.value || summary.value
  return base && latest.value ? {...base, ...latest.value} : base
})
const active = computed(()=>runningStatuses.includes(job.value?.status))
watch([() => props.id, retry], async ([id], _, onCleanup) => {
  const controller = new AbortController(), {signal} = controller
  onCleanup(() => controller.abort())
  error.value = outputText.value = ''
  detail.value = latest.value = preview.value = null
  async function loadDetail(){
    try{
      const record = await api('/jobs/'+id+'?view=report',{signal})
      if(signal.aborted)return
      detail.value=record
      emit('loaded',record)
    }catch(e){if(!signal.aborted)error.value=e.message}
  }
  if(!summary.value || (!active.value && !props.tracking)) await loadDetail()
  if(signal.aborted || error.value || !active.value)return
  followOutput(id,api,signal,(state,output)=>{
    if(props.tracking && output.workbooks)state.artifacts=output.workbooks
    if((!props.tracking && state.flow_execution) || ['progress','status','message'].some(key=>latest.value?.[key]!==state[key])){
      latest.value=state
      if(props.tracking||props.canvasEditor)emit('progress',state)
    }
    outputText.value=appendOutput(outputText.value,output)
    if(state.status!=='运行中')preview.value=null
    else if(output.preview)preview.value=output.preview
    // 任务列表只按文件名分页读取工作簿，进入详情再补齐节点和失败明细。
    if(!active.value){
      if(!props.tracking&&detail.value?.status!==state.status)loadDetail()
      if(runningStatuses.includes(summary.value?.status))refreshTaskList?.()
    }
  },message=>{error.value=message})
}, {immediate:true})
const files = computed(() => job.value?.artifacts || [])
const fieldSource=useReportDataset(()=>job.value)
const {reportLabel}=useTargetLabels(()=>job.value?.config,()=>fieldSource.value,()=>job.value)
const tuningTables=computed(()=>job.value?.kind==='flow'?Object.entries(job.value.result?.tables||{}).filter(([name])=>name.endsWith(' / 最佳参数')||name.endsWith(' / 搜索试验')):[])
const panels=ref([]), images=shallowRef(null), chartError=ref(''), chartRetry=ref(0)
const showCharts=computed(()=>panels.value.includes('images'))
const charts=computed(()=>chartImages(props.id,images.value||[],title=>reportLabel(chartTitle(title))))
const chartOptions=computed(()=>charts.value.map((image,index)=>({value:index,label:(index+1)+' · '+image.title})))
watch([showCharts,chartRetry,()=>props.id],async([show,,id],previous,cleanup)=>{
  if(id!==previous[2]){images.value=null;imageIndex.value=0;chartError.value=''}
  if(!show||images.value)return
  const controller=new AbortController()
  cleanup(()=>controller.abort())
  chartError.value=''
  try{
    const records=await api('/jobs/'+props.id+'/charts',{signal:controller.signal})
    if(!controller.signal.aborted)images.value=records
  }catch(e){if(!controller.signal.aborted)chartError.value=e.message}
})
async function save(file) {
  try { await download(props.id, file) } catch (e) { ElMessage.error(e.message) }
}
</script>
<template>
  <div v-if="error" class="panel" role="alert">{{error}} <el-button @click="retry++">重新加载</el-button></div>
  <template v-if="job">
    <section class="panel task-overview">
      <div class="panel-heading"><div><h2>{{tracking?'任务跟踪 · '+taskName(job):embedded?'本次任务结果':taskName(job)}} <el-tag :type="taskStatusType(job.status)">{{job.status}}</el-tag></h2>
        <p class="muted">{{jobDatasetLabel(job)}} · 版本 {{job.dataset_revision||1}} · {{new Date(job.created_at).toLocaleString()}}</p></div>
        <div class="task-actions"><el-button v-if="active&&!liveOnly" :loading="job.status==='停止中'||stopping.includes(id)" @click="emit('stop',job)">停止任务</el-button>
          <el-button v-if="showCanvas" @click="emit('view-canvas',id)">查看流程画布</el-button>
          <el-button v-if="embedded" @click="emit('open',job)">{{job.status==='成功'||job.kind==='flow'?'查看报告':'任务详情'}}</el-button>
          <el-button v-else @click="emit('edit',job)">重新配置并执行</el-button>
          <el-button v-if="tracking&&!liveOnly" @click="emit('close')">收起</el-button></div>
      </div>
      <BatchResultPicker v-if="!liveOnly" :job="job" @select="emit(embedded?'select':'open',$event)"/>
      <TaskOutput :key="id" :job="job" :text="outputText"/>
      <FlowRunCanvas v-if="!tracking&&!canvasEditor&&job.kind==='flow'&&job.config?.flow_graph" :key="id" :job="job" :graph="job.config.flow_graph"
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
      <DataTable :rows="preview.rows" :format-value="profileValue" live/>
    </section>
    <ModelComparison v-if="!liveOnly&&job.status==='成功'&&job.result?.model_comparison?.performance?.length" :key="'comparison-'+id" class="panel"
      :report="job.result.model_comparison" :downloadable="files.includes('comparison.xlsx')" @download="save"/>
    <section v-if="job.status==='成功'&&tuningTables.length" class="panel"><h2>超参数搜索结果</h2>
      <details v-for="[name,rows] in tuningTables" :key="name" :open="name.endsWith(' / 最佳参数')"><summary>{{reportLabel(name)}}</summary><DataTable :rows="rows"/></details>
    </section>
    <section v-if="!embedded" class="panel"><el-collapse v-model="panels">
      <el-collapse-item v-if="job.status==='成功'&&files.some(f=>f.endsWith('.png'))" title="报告图表" name="images">
        <div v-if="chartError" role="alert">{{chartError}} <el-button link type="primary" @click="chartRetry++">重新加载</el-button></div>
        <p v-else-if="!images" role="status">正在读取图表目录…</p>
        <p v-else-if="!images.length">当前报告没有单独的图表。</p>
        <template v-else-if="showCharts">
          <div class="chart-controls">
            <el-select-v2 v-model="imageIndex" filterable aria-label="选择报告图表" :options="chartOptions"/>
            <el-button :disabled="imageIndex===0" @click="imageIndex--">上一张</el-button>
            <span class="muted">{{imageIndex+1}} / {{images.length}}</span>
            <el-button :disabled="imageIndex===images.length-1" @click="imageIndex++">下一张</el-button>
          </div>
          <ReportImage :images="charts" :index="imageIndex" @select="imageIndex=$event"/>
        </template>
      </el-collapse-item>
      <el-collapse-item v-if="files.some(f=>!f.endsWith('.xlsx')&&!f.endsWith('.png'))" title="其他产物"><div class="download-bar">
        <el-button v-for="file in files.filter(f=>!f.endsWith('.xlsx')&&!f.endsWith('.png'))" :key="file" @click="save(file)">{{file}}</el-button></div></el-collapse-item>
      <el-collapse-item title="本次运行配置" name="config"><pre v-if="panels.includes('config')">{{JSON.stringify(job.config,null,2)}}</pre></el-collapse-item>
    </el-collapse></section>
    <WorkbookReport v-if="!liveOnly&&job.status==='成功'&&files.some(f=>f.endsWith('.xlsx'))" :key="id" :job="job" :field-source="fieldSource||null"
      :preferred-file="files.includes('comparison.xlsx')?'comparison.xlsx':undefined"/>
  </template>
  <p v-else-if="!error" class="panel muted" role="status">正在读取任务详情…</p>
</template>
<style scoped>
.task-actions{display:flex;flex-wrap:wrap;gap:8px}
.task-actions .el-button{margin:0}
.panel-heading h2{overflow-wrap:anywhere}
.task-overview .panel-heading>div{min-width:0;overflow-wrap:anywhere}
.chart-controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px}
.chart-controls :deep(.el-select-v2){flex:1 1 260px;min-width:0}
</style>
