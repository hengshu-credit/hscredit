<script setup>
import {computed, inject, onScopeDispose, ref, shallowRef, watch} from 'vue'
import {ElMessage} from 'element-plus'
import {ArrowLeft,ArrowRight,ZoomIn,ZoomOut} from '@element-plus/icons-vue'
import {api} from '../api'
import {runningStatuses} from '../exploration'
import {normalizeCanvas, optionLabels} from '../flow-graph'
import {flowNodeStates, nodeName} from '../flow-results'
import {taskName, taskStatusType} from '../task-center'
import {taskFieldKeys, taskFlowCatalog, taskParamLabel} from '../task-flow'
import {followOutput} from '../task-output'
import {useDatasetLabels} from '../dataset-labels'
import {windowMessageBox} from '../window-message-box'
import FlowCanvas from './FlowCanvas.vue'
import FlowNodeResult from './FlowNodeResult.vue'

const props=defineProps({id:String,models:Object})
const emit=defineEmits(['close'])
const {jobDatasetLabel,bindingLabel}=useDatasetLabels()
const refreshTasks=inject('refreshTaskList',null)
const job=shallowRef(null), graph=shallowRef(null), recorded=shallowRef(null), catalog=shallowRef(null), board=ref(null)
const reconstructed=ref(false),error=ref(''),liveError=ref(''),retry=ref(0),saving=ref(false)
const selected=ref(''),section=ref('config'),expanded=ref(false)
const automatic=computed(()=>job.value.kind!=='flow')
const active=computed(()=>runningStatuses.includes(job.value.status))
const outputs=computed(()=>job.value.result?.node_outputs||{})
const states=computed(()=>{
  if(reconstructed.value&&!job.value.flow_execution){
    return Object.fromEntries(graph.value.nodes.map(n=>[n.id,Object.hasOwn(outputs.value,n.id)?'有结果':'无记录']))
  }
  return flowNodeStates(graph.value,job.value.status,job.value.flow_execution)
})
const nodes=computed(()=>graph.value.nodes)
const index=computed(()=>nodes.value.findIndex(n=>n.id===selected.value))
// 旧版手动画布只为渲染适配新算子。参数面板仍展示当时保存的原值。
const current=computed(()=>recorded.value.nodes[index.value])
const output=computed(()=>Object.hasOwn(outputs.value,selected.value)?outputs.value[selected.value]:null)
const missingResult=computed(()=>{
  const state=states.value[selected.value]
  if(reconstructed.value||state==='无记录')return '历史任务未保存此节点的运行结果。'
  if(state==='已完成')return active.value?'节点已完成，正在整理结果。':'此节点没有单独保存的结果。'
  if(state==='未参与'||state==='未运行')return '本次任务未执行此节点。'
  return active.value?'节点尚未完成。':'此节点未生成结果。'
})
const path=computed(()=>'/jobs/'+encodeURIComponent(props.id))
watch([path,retry],async([url],_,cleanup)=>{
  const controller=new AbortController(),{signal}=controller
  cleanup(()=>controller.abort())
  error.value=liveError.value=''
  graph.value=null
  try{
    const response=await api(url+'/canvas',{signal})
    if(signal.aborted)return
    if(!response.graph?.nodes?.length)throw Error('此任务未保存流程画布，也没有可用于恢复的配置。')
    const operators=response.job.kind==='flow'?await api('/flow/operators',{signal}):taskFlowCatalog(response.graph)
    if(signal.aborted)return
    job.value=response.job
    reconstructed.value=!!response.reconstructed
    catalog.value=operators
    recorded.value=response.graph
    graph.value=automatic.value?recorded.value:normalizeCanvas(recorded.value,operators)
    selected.value=nodes.value.find(n=>n.id===job.value.flow_execution?.current)?.id||nodes.value[0].id
    if(!active.value)return
    // 轮询只取节点进度，不重复取日志和整份配置。新步骤完成或进入终态时再更新结果索引。
    followOutput(response.job.id,(_,options)=>api(url+'/progress',options),signal,async state=>{
      const finished=!runningStatuses.includes(state.status)
      if(finished||state.flow_execution?.completed?.length!==job.value.flow_execution?.completed?.length){
        const next=await api(url+'/canvas',{signal})
        if(signal.aborted)return
        job.value=next.job
        if(finished)refreshTasks?.()
      }else job.value={...job.value,...state}
    },message=>{liveError.value=message})
  }catch(e){if(!signal.aborted)error.value=e.message}
},{immediate:true})

function inspect(id,panel='config'){
  selected.value=id
  section.value=panel
  board.value?.reveal(id)
}
watch(board,canvas=>canvas?.reveal(selected.value))
watch(selected,()=>{expanded.value=false})
const parameters=computed(()=>{
  const node=current.value,params=node.params,spec=catalog.value[node.op]
  const keys=automatic.value?taskFieldKeys(node):Object.keys(params)
  return keys.map(key=>({
    key,label:spec?.params?.[key]?.title||taskParamLabel(key),text:format(key,params[key],params)
  }))
})
function format(key,value,params){
  if(value==null||value===''||typeof value==='object'&&!Object.keys(value).length)return '—'
  if(typeof value==='boolean')return value?'是':'否'
  if(key==='dataset_id')return bindingLabel(job.value,{id:value,revision:params.dataset_revision??params.revision},job.value.dataset_id===value?job.value.dataset_name||value:value)
  if(['test_dataset','evaluation_datasets','psi_dataset'].includes(key)){
    return [value].flat().map(d=>bindingLabel(job.value,d,d.id)+' · v'+(d.revision||1)).join('、')
  }
  if(key==='models'&&Array.isArray(value))return value.map(name=>props.models?.[name]?.name||name).join('、')
  if(key==='label_mode')return {overdue:'逾期标签',target:'已有标签',python:'Python 标签字典'}[value]||value
  if(key==='model_mode')return {experiment:'模型实验',compare:'模型对比'}[value]||value
  if(key==='strategy_mode')return {single:'单变量',pair:'双变量'}[value]||optionLabels[value]||value
  if(Array.isArray(value)&&value.every(v=>typeof v!=='object'))return value.join('、')
  if(typeof value==='object')return JSON.stringify(value,null,2)
  if(['method','rule_logic','mode'].includes(key)&&Object.hasOwn(optionLabels,value))return optionLabels[value]
  return String(value)
}

let disposed=false
onScopeDispose(()=>{disposed=true})
async function save(){
  if(saving.value)return
  saving.value=true
  try{
    const {value}=await windowMessageBox.prompt('请输入画布名称','另存为流程画布',{
      inputValue:taskName(job.value)+' · '+job.value.id.slice(0,8),
      inputValidator:v=>!!v?.trim()&&v.trim().length<=80||'请输入 1 至 80 个字符',
      confirmButtonText:'保存并打开',cancelButtonText:'取消',closeOnClickModal:false})
    if(disposed)return
    const saved=await api(path.value+'/save-flow',{method:'POST',body:JSON.stringify({name:value.trim()})})
    if(disposed)return
    ElMessage.success('已保存「'+saved.name+'」')
    emit('close')
    location.hash='#flow/saved/'+encodeURIComponent(saved.id)
  }catch(e){if(!disposed&&e instanceof Error)ElMessage.error(e.message)}
  finally{saving.value=false}
}
</script>

<template>
  <el-dialog class="workspace-dialog job-flow-viewer" :model-value="true" title="任务流程画布" width="min(1360px,96vw)" top="5vh"
    append-to-body destroy-on-close :close-on-click-modal="false" :close-on-press-escape="!saving" :show-close="!saving" @close="emit('close')">
    <el-alert v-if="error" type="error" :title="error" :closable="false"><el-button link @click="retry++">重新读取</el-button></el-alert>
    <div v-else-if="graph" class="viewer">
      <header>
        <strong>{{taskName(job)}}</strong><el-tag :type="taskStatusType(job.status)">{{job.status}}{{active?' · '+job.progress+'%':''}}</el-tag>
        <span class="dataset muted" :title="jobDatasetLabel(job)">{{jobDatasetLabel(job)}} · v{{job.dataset_revision||1}}</span>
        <el-button-group>
          <el-button :icon="ZoomOut" title="缩小" aria-label="缩小" @click="board?.action('zoom',false)"/>
          <el-button @click="board?.fit()">适应画布</el-button>
          <el-button :icon="ZoomIn" title="放大" aria-label="放大" @click="board?.action('zoom',true)"/>
        </el-button-group>
        <el-button type="primary" :loading="saving" @click="save">另存为流程画布</el-button>
      </header>
      <p v-if="reconstructed" class="muted">已按历史任务的配置恢复画布，仅展示当时留存的结果。</p>
      <p v-if="liveError" role="alert">进度更新失败，正在重试。{{liveError}}</p>
      <p v-else-if="job.status==='失败'||job.status==='已停止'" role="status">{{job.message}}</p>
      <div class="canvas">
        <FlowCanvas ref="board" :initial="graph" :catalog="catalog" :models="models" :source-names="job.dataset_paths"
          :node-states="states" :running="active" :outputs="outputs" read-only inspectable @inspect="inspect" @results="id=>inspect(id,'result')"/>
      </div>
      <nav aria-label="选择画布节点">
        <el-button :icon="ArrowLeft" aria-label="上一个节点" :disabled="index===0" @click="inspect(nodes[index-1].id,section)"/>
        <el-select :model-value="selected" aria-label="选择节点" filterable @change="id=>inspect(id,section)">
          <el-option v-for="(node,i) in nodes" :key="node.id" :value="node.id" :label="(i+1)+' · '+nodeName(node,catalog)"/>
        </el-select>
        <el-button :icon="ArrowRight" aria-label="下一个节点" :disabled="index===nodes.length-1" @click="inspect(nodes[index+1].id,section)"/>
        <span class="muted">{{index+1}} / {{nodes.length}}</span>
        <el-tag :type="states[selected]==='已完成'?'success':states[selected]==='失败'?'danger':'info'">{{states[selected]}}</el-tag>
      </nav>
      <div class="switch" role="group" aria-label="节点详情">
        <el-button v-for="(title,key) in {config:'节点配置',result:'运行结果'}" :key="key" :aria-pressed="section===key" :type="section===key?'primary':''" @click="section=key">{{title}}</el-button>
      </div>
      <div :key="selected" class="panels" :data-section="section">
        <section class="config" aria-label="节点配置">
          <h3>节点配置</h3>
          <dl v-if="parameters.length">
            <div v-for="p in parameters" :key="p.key"><dt :title="p.key">{{p.label}}</dt><dd>{{p.text}}</dd></div>
          </dl>
          <p v-else class="muted">此节点无需单独配置。</p>
          <details v-if="Object.keys(current.params).length" @toggle="expanded=$event.target.open">
            <summary>完整参数 JSON</summary><pre v-if="expanded">{{JSON.stringify(current.params,null,2)}}</pre>
          </details>
        </section>
        <section class="result" aria-label="节点运行结果">
          <h3>运行结果</h3>
          <FlowNodeResult v-if="output" :job="job" :node-id="selected" :output="output"/>
          <p v-else class="muted">{{missingResult}}</p>
        </section>
      </div>
    </div>
    <p v-else class="muted" role="status">正在读取任务画布…</p>
    <WindowResizeHandle/>
  </el-dialog>
</template>

<style scoped>
.viewer{display:flex;flex-direction:column;gap:12px;height:100%;min-height:480px;container-type:inline-size;--flow-palette-seed:var(--accent)}
.viewer header,.viewer nav,.switch{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.viewer header>.el-button,.viewer nav>.el-button,.switch .el-button{margin:0}
.dataset{min-width:64px;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.viewer p{margin:0;overflow-wrap:anywhere;max-height:4.5em;overflow:auto}
.viewer p[role]{color:var(--danger)}
.canvas{position:relative;flex:4;min-height:150px;border:1px solid var(--border);overflow:hidden}
.viewer nav .el-select{flex:1;min-width:115px;max-width:360px}
.panels{display:grid;flex:6;min-height:170px;grid-template-columns:minmax(0,42%) minmax(0,1fr);grid-template-rows:minmax(0,1fr)}
.panels>section{overflow:auto;overscroll-behavior:contain;overflow-wrap:anywhere;padding-right:14px}
.result{border-left:1px solid var(--border);padding-left:16px}
.panels h3{margin:0 0 10px}
.config dl{margin:0;font-size:var(--font-caption)}
.config dl div{display:grid;grid-template-columns:minmax(80px,30%) minmax(0,1fr);gap:10px;padding:7px 0;border-bottom:1px solid var(--line-soft)}
.config dt{color:var(--muted)}
.config dd,.config pre{margin:0;white-space:pre-wrap;overflow-wrap:anywhere}
.config summary{cursor:pointer;color:var(--accent-text);padding:10px 0}
.switch{display:none}
@container(max-width:700px){
  .dataset{flex-basis:40%}
  .viewer header>.el-button{margin-left:auto}
  .panels{grid-template-columns:minmax(0,1fr)}
  .switch{display:flex}
  .switch .el-button{flex:1}
  .panels[data-section="config"]>.result,.panels[data-section="result"]>.config,.panels h3{display:none}
  .panels>section{border:0;padding:0}
}
</style>
