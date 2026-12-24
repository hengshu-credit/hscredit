<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {computed, defineAsyncComponent, ref, watch} from 'vue'
import {ElMessage} from 'element-plus'
import {api, download} from '../api'
import {runningStatuses} from '../exploration'
import {taskName, taskStatusType} from '../task-center'
import BatchResultPicker from './BatchResultPicker.vue'
import WorkbookReport from './WorkbookReport.vue'
import ReportImage from './ReportImage.vue'
import DataTable from './DataTable.vue'
import {useReportDataset,useTargetLabels} from '../use-field-labels'

const FlowRunCanvas = defineAsyncComponent(()=>import('./FlowRunCanvas.vue'))
const {jobDatasetLabel}=useDatasetLabels()
const props = defineProps({id:String, jobs:Array, stopping:Array, embedded:Boolean, operators:Object})
const emit = defineEmits(['open','edit','stop','select','loaded'])
const summary = computed(() => props.jobs.find(job => job.id === props.id))
const detail = ref(null), error = ref(''), retry = ref(0), imageIndex = ref(0)
const preview = computed(()=>detail.value?.id===props.id && summary.value?.status==='运行中' ? detail.value.summary_preview : null)
// 仅在计算中的统计表有机会变化时读取详情，绘图阶段沿用已有预览。
const previewUpdate = computed(()=>summary.value?.kind==='third_party' && summary.value.status==='运行中' ? summary.value.message : '')
// 运行中的画布只轮询轻量状态，缩放位置和节点布局跟随提交时的快照。
watch([() => props.id, () => summary.value?.kind==='flow'?'flow':summary.value?.status, retry, previewUpdate], async ([id], _, onCleanup) => {
  if(preview.value?.complete && !error.value)return
  const controller = new AbortController(), options = {signal:controller.signal}
  let timer
  onCleanup(() => {controller.abort();clearTimeout(timer)})
  error.value = ''
  async function loadDetail(){
    const record = await api('/jobs/'+id,options)
    if(controller.signal.aborted)return
    detail.value=record
    emit('loaded',record)
  }
  async function poll(){
    try{
      const state=await api('/jobs/'+id+'/progress',options)
      if(controller.signal.aborted)return
      if(runningStatuses.includes(state.status)){
        detail.value={...detail.value,...state}
      }else{
        await loadDetail()
      }
      error.value=''
    }catch(e){if(!controller.signal.aborted)error.value=e.message}
    schedule()
  }
  function schedule(){
    if(!controller.signal.aborted && detail.value?.kind==='flow' && runningStatuses.includes(detail.value.status))
      timer=setTimeout(poll,750)
  }
  try{
    await loadDetail()
    schedule()
  }catch(e){if(!controller.signal.aborted)error.value=e.message}
}, {immediate:true})
const job = computed(() => detail.value?.kind==='flow'||detail.value?.result ? detail.value : summary.value || detail.value)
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
      <div class="panel-heading"><div><h2>{{embedded?'本次任务结果':taskName(job)}} <el-tag :type="taskStatusType(job.status)">{{job.status}}</el-tag></h2>
        <p class="muted">{{jobDatasetLabel(job)}} · 版本 {{job.dataset_revision||1}} · {{new Date(job.created_at).toLocaleString()}}</p></div>
        <div><el-button v-if="runningStatuses.includes(job.status)" :loading="job.status==='停止中'||stopping.includes(id)" @click="emit('stop',job)">停止任务</el-button>
          <el-button v-if="embedded" @click="emit('open',job)">{{job.kind==='flow'?'查看报告':'任务详情'}}</el-button>
          <el-button v-else @click="emit('edit',job)">重新配置并执行</el-button></div>
      </div>
      <BatchResultPicker :job="job" @select="emit(embedded?'select':'open',$event)"/>
      <el-progress v-if="runningStatuses.includes(job.status)" :percentage="job.progress"/>
      <p v-if="job.status!=='成功'||job.message!=='任务完成'" role="status">{{job.message}}</p>
      <FlowRunCanvas v-if="job.kind==='flow'&&detail?.config?.flow_graph" :key="id" :graph="detail.config.flow_graph"
        :operators="operators" :source-names="job.dataset_paths" :status="job.status" :execution="job.flow_execution"/>
      <template v-if="job.status==='失败'"><div v-for="(rows,name) in job.result?.tables" :key="name"><h3>{{reportLabel(name)}}</h3><DataTable :rows="rows"/></div></template>
    </section>
    <section v-if="preview?.rows?.length" class="panel">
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
