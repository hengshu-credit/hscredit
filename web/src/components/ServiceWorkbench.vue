<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {computed, nextTick, onMounted, provide, reactive, ref, watch} from 'vue'
import {ElMessage} from 'element-plus'
import {ArrowRight, Folder} from '@element-plus/icons-vue'
import {rulesSchema} from '../editor-context'
import {rulePublication} from '../job-config'
import CodeEditor from './CodeEditor.vue'
import FilePickerButton from './FilePickerButton.vue'
import ServiceCalls from './ServiceCalls.vue'
import ServiceConsole from './ServiceConsole.vue'
import ServiceResponseCodes from './ServiceResponseCodes.vue'
import {readDraft,rememberForm} from '../form-drafts'
import {api} from '../api'
import {taskModule,taskModules,taskName} from '../task-center'

const {datasetLabel,jobDatasetLabel}=useDatasetLabels()
const props=defineProps({dataset:Object,datasets:Array,fromNode:Object,referenceTab:String})
const fieldSource=ref()
watch(()=>props.dataset?.id,(id,previous)=>{
  if(fieldSource.value===previous || !props.datasets?.some(row=>row.id===fieldSource.value))fieldSource.value=id
},{immediate:true})
const ruleSource=computed(()=>props.datasets?.find(d=>d.id===fieldSource.value))
provide('fieldPickerDataset',ruleSource)
const ruleFields=computed(()=>ruleSource.value?.columns||[])
const publishing=ref(false), callService=ref(null), services=ref([]), jobs=ref([]), activeId=ref('')
const source=ref('job'),name=ref(''),jobId=ref(''),file=ref('model.joblib'),upload=ref(null),trusted=ref(false),logic=ref('or'),rulesText=ref('[{"name":"高风险","expression":"评分 < 500"}]')
const ruleDocument=computed(()=>{
  try{const value=JSON.parse(rulesText.value);return Array.isArray(value?.rules)?value:null}catch{return null}
})
const ruleInputSchema=computed(()=>ruleDocument.value?{type:'object',properties:{name:{type:'string'},logic:{enum:['and','or']},rules:rulesSchema,processing:{type:'object'}}}:rulesSchema)
const error=ref(''),publishError=ref(''),busy=ref(false),loading=ref(false)
const sessions=reactive(new Map()), updating=reactive(new Set())
const active=computed(()=>services.value.find(row=>row.id===activeId.value))
const tab=ref('test')
const codeTableOpen=ref(false)
const artifacts=job=>(job?.artifacts||[]).filter(f=>f.startsWith('model')&&f.endsWith('.joblib'))
const publishableJobs=computed(()=>jobs.value.filter(j=>j.status==='成功'&&artifacts(j).length))
const selected=computed(()=>publishableJobs.value.find(j=>j.id===jobId.value))
const jobsById=computed(()=>new Map(jobs.value.map(job=>[job.id,job])))
const files=computed(()=>artifacts(selected.value))
const jobLabel=job=>[taskName(job),jobDatasetLabel(job),new Date(job.created_at).toLocaleString('zh-CN'),job.id.slice(0,8)].join(' · ')
function fileLabel(f){
  if(f!=='model.joblib')return f
  return selected.value?.kind==='model'?'默认模型 · '+f:'规则集 · '+f
}
function sourceLabel(row){
  if(!row.source)return '手写规则集'
  if(row.source==='手工上传')return row.source
  const job=jobsById.value.get(row.source)
  return job?taskName(job)+' · '+jobDatasetLabel(job):'任务 '+row.source.slice(0,8)
}
const collapsedGroups=reactive(new Set())
function serviceGroup(row){
  if(!row.source)return '手写规则集'
  if(row.source==='手工上传')return row.source
  const job=jobsById.value.get(row.source)
  return (job && taskModules[taskModule(job)]) || '任务产物'
}
const serviceGroups=computed(()=>{
  const groups=new Map()
  for(const row of services.value){
    const label=serviceGroup(row)
    if(!groups.has(label))groups.set(label,[])
    groups.get(label).push(row)
  }
  return groups
})
function toggleGroup(label){
  if(collapsedGroups.has(label))collapsedGroups.delete(label)
  else collapsedGroups.add(label)
}
function selectService(row){
  activeId.value=row.id
  collapsedGroups.delete(serviceGroup(row))
}
rememberForm('publish-service',
  ()=>({source:source.value,name:name.value,jobId:jobId.value,file:file.value,logic:logic.value,rulesText:rulesText.value,fieldSource:fieldSource.value}),
  saved=>{
    source.value=saved.source;name.value=saved.name;jobId.value=saved.jobId
    file.value=saved.file;logic.value=saved.logic;rulesText.value=saved.rulesText
    if(saved.fieldSource!==undefined)fieldSource.value=saved.fieldSource
  })
watch(jobId,()=>{file.value='model.joblib'})
watch(source,()=>{upload.value=null;trusted.value=false})
watch(files,()=>{
  if(selected.value && !files.value.includes(file.value))file.value=files.value[0]||''
})
function session(id){
  if(!sessions.has(id))sessions.set(id,{token:'',issued:false,schema:null,method:'all',text:readDraft('service-request/'+id),result:null,error:'',running:false,request:0})
  return sessions.get(id)
}
let revision=0
async function refresh(){
  const seq=++revision
  loading.value=true;error.value=''
  try{
    const [rows,tasks]=await Promise.all([api('/services'),api('/jobs')])
    if(seq!==revision)return
    services.value=rows;jobs.value=tasks
    if(!active.value && rows.length)selectService(rows[0])
    if(!rows.length)activeId.value=''
  }catch(e){if(seq===revision)error.value=e.message}
  finally{if(seq===revision)loading.value=false}
}
function openPublish(){publishError.value='';upload.value=null;trusted.value=false;publishing.value=true}
async function publish(){
  if(busy.value)return
  busy.value=true;publishError.value=''
  try{
    let row
    if(source.value==='upload'){
      const body=new FormData();body.append('file',upload.value);body.append('name',name.value.trim());body.append('trusted',String(trusted.value))
      row=await api('/services/upload',{method:'POST',body})
    }else{
      const binding=source.value==='job'?{source_job:jobId.value,model_file:file.value}:rulePublication(rulesText.value,logic.value)
      row=await api('/services',{method:'POST',body:JSON.stringify({name:name.value.trim(),...binding})})
    }
    services.value=[row,...services.value];selectService(row)
    publishing.value=false;name.value='';upload.value=null;trusted.value=false
    await refresh()
  }catch(e){publishError.value=e instanceof SyntaxError?'请填写有效的规则 JSON':e.message}
  finally{busy.value=false}
}
async function toggleService(row){
  if(updating.has(row.id))return
  updating.add(row.id)
  try{
    await api('/services/'+row.id,{method:'PATCH',body:JSON.stringify({enabled:!row.enabled})})
    await refresh()
  }catch(e){ElMessage.error(e.message)}
  finally{updating.delete(row.id)}
}
onMounted(async()=>{
  await refresh()
  const binding=props.fromNode
  if(binding&&artifacts(publishableJobs.value.find(j=>j.id===binding.job)).includes(binding.file)){
    source.value='job';jobId.value=binding.job
    await nextTick()
    file.value=binding.file;openPublish()
  }
})
</script>
<template>
  <el-alert v-if="error" :title="error" type="error" closable @close="error=''"/>
  <div class="service-workbench">
    <section class="panel service-list" aria-label="已发布服务">
      <header class="panel-heading"><h2>已发布服务 <small>{{services.length}}</small></h2><div><el-button link @click="codeTableOpen=true">响应码表</el-button><el-button link :loading="loading" @click="refresh">刷新</el-button></div></header>
      <el-button type="primary" class="publish-service" @click="openPublish">发布服务</el-button>
      <nav aria-label="选择服务">
        <section v-for="[label,rows] in serviceGroups" :key="label" class="service-group" :class="{'contains-current':active && serviceGroup(active)===label}">
          <h3><button type="button" class="group-toggle" :aria-expanded="!collapsedGroups.has(label)" :aria-controls="'service-group-'+label" @click="toggleGroup(label)">
            <el-icon class="group-arrow" aria-hidden="true"><ArrowRight/></el-icon><el-icon aria-hidden="true"><Folder/></el-icon>
            <span>{{label}}</span><small>{{rows.length}}</small>
          </button></h3>
          <div v-show="!collapsedGroups.has(label)" :id="'service-group-'+label" class="group-services">
            <button v-for="row in rows" :key="row.id" class="service-item" type="button"
              :aria-current="row.id===activeId?'true':undefined" @click="selectService(row)">
              <span class="service-name"><strong>{{row.name}}</strong><el-tag size="small" :type="row.enabled?'success':'info'">{{row.credentials_required?'待设置账密':row.enabled?'已上线':'已下线'}}</el-tag></span>
              <small v-if="row.source && row.source!=='手工上传'">{{sourceLabel(row)}}<template v-if="row.model_file"> · {{row.model_file}}</template></small>
              <small v-else-if="row.model_file">{{row.model_file}}</small>
            </button>
          </div>
        </section>
      </nav>
    </section>
    <ServiceConsole v-if="active" :key="active.id" :tab="referenceTab||tab" @update:tab="tab=$event" :service="active" :session="session(active.id)" :source-label="sourceLabel(active)"
      @calls="callService=active" @toggle="toggleService(active)" @saved="row=>{services=services.map(item=>item.id===row.id?row:item)}"/>
    <section v-else class="panel" :class="{'no-service':!loading}"><p class="muted" role="status">{{loading?'正在读取服务…':'还没有已发布的服务。'}}</p></section>
  </div>
  <el-dialog v-model="publishing" destroy-on-close :show-close="!busy" :close-on-press-escape="!busy" title="发布推理服务" width="min(760px, 95vw)" :close-on-click-modal="!busy"><el-alert v-if="publishError" :title="publishError" type="error" :closable="false"/>
    <el-form @submit.prevent label-position="top"><div class="form-grid"><el-form-item label="服务名称"><el-input aria-label="服务名称" v-model="name" maxlength="100"/></el-form-item><el-form-item label="发布来源"><el-select aria-label="发布来源" v-model="source"><el-option label="策略／模型任务产物" value="job"/><el-option label="手工上传 hscredit 模型" value="upload"/><el-option label="手写 RuleSet" value="rules"/></el-select></el-form-item>
      <template v-if="source==='job'"><el-form-item label="成功任务"><el-select aria-label="成功任务" v-model="jobId" filterable><el-option v-for="j in publishableJobs" :key="j.id" :value="j.id" :label="jobLabel(j)"/></el-select></el-form-item><el-form-item label="模型文件"><el-select aria-label="模型文件" v-model="file"><el-option v-for="f in files" :key="f" :value="f" :label="fileLabel(f)"/></el-select></el-form-item></template>
      <template v-if="source==='upload'">
        <el-form-item label="模型文件">
          <FilePickerButton v-model="upload" label="选择模型文件" accept=".joblib,.pkl,.pickle" :disabled="busy"/>
          <span class="form-help model-file-help">（joblib / pickle，100 MB 以内）</span>
        </el-form-item>
        <el-form-item label="文件来源"><el-checkbox v-model="trusted">我确认文件来自可信来源</el-checkbox><span class="form-help">pickle/joblib 反序列化可以执行代码，请仅导入您信任的模型。</span></el-form-item>
      </template>
      <template v-if="source==='rules'"><el-form-item label="字段提示来源"><el-select v-model="fieldSource" clearable filterable placeholder="选择参考数据集"><el-option v-for="d in datasets" :key="d.id" :value="d.id" :label="datasetLabel(d)"/></el-select></el-form-item><el-form-item label="组合逻辑"><el-select v-if="!ruleDocument" v-model="logic"><el-option label="任一命中" value="or"/><el-option label="全部命中" value="and"/></el-select><span v-else>使用文件中的逻辑 · {{ruleDocument.logic==='and'?'全部命中':ruleDocument.logic==='or'?'任一命中':'请填写 logic'}}</span></el-form-item><el-form-item class="full-width" label="RuleSet 规则（完整规则集或规则数组）"><CodeEditor v-model="rulesText" :schema="ruleInputSchema" :expression-context="{fields:ruleFields, embedded:true}" label="RuleSet 规则" :rows="5"/></el-form-item></template>
    </div><div class="submit-bar"><p class="muted">共享部署请在「服务管理」中设置独立账密后上线。</p><el-button type="primary" :loading="busy" :disabled="!name.trim()||(source==='job'&&!files.includes(file))||(source==='upload'&&(!upload||!trusted))" @click="publish">发布服务</el-button></div></el-form>
    <WindowResizeHandle/>
  </el-dialog>
  <ServiceCalls v-if="callService" :key="callService.id" :service="callService" @close="callService=null"/>
  <el-dialog v-model="codeTableOpen" title="响应码表" width="min(860px,95vw)" destroy-on-close append-to-body>
    <ServiceResponseCodes/>
  </el-dialog>
</template>
<style scoped>
.model-file-help{flex-basis:100%}
.service-workbench{display:grid;flex:1;min-height:0;grid-template-columns:clamp(230px,19%,300px) minmax(0,1fr);grid-template-rows:minmax(0,1fr);align-items:stretch;gap:14px}
.service-workbench>.panel{min-width:0;min-height:0;margin:0}
.service-list{display:flex;flex-direction:column}.service-list h2{margin:0;font-size:var(--font-title)}.service-list h2 small{margin-left:3px;font-size:12px;color:var(--muted)}
.publish-service{flex:none;width:100%;margin-bottom:12px}
.service-list nav{display:grid;align-content:start;grid-template-columns:minmax(0,1fr);gap:10px;flex:1;min-height:0;overflow:auto;overscroll-behavior:contain}
.service-group{--guide:color-mix(in srgb,var(--accent-text) 26%,var(--surface));border-inline-start:2px solid var(--guide)}
.service-group.contains-current{border-inline-start-color:var(--accent-text)}
.service-group h3{margin:0}
.group-toggle,.service-item{width:100%;text-align:left;font:inherit;font-size:13px;color:var(--text);cursor:pointer}
.group-toggle{display:flex;align-items:center;gap:7px;min-height:32px;border:0;padding:4px 8px;background:var(--soft)}
.group-toggle small{margin-inline-start:auto;color:var(--muted)}
.group-arrow{font-size:10px}.group-toggle[aria-expanded=true] .group-arrow{transform:rotate(90deg)}
.contains-current .group-toggle,.group-toggle:hover{background:var(--accent-soft);color:var(--accent-text)}
.group-services{display:grid;grid-template-columns:minmax(0,1fr);gap:4px;padding:4px 0 0 12px}
.service-item{display:grid;gap:4px;padding:7px 8px;border:1px solid var(--line-soft);border-inline-start:2px solid var(--guide);background:var(--surface)}
.service-item:hover{background:var(--hover);border-inline-start-color:var(--accent-text)}
.service-item[aria-current]{background:var(--accent-soft);border-color:var(--accent-text);color:var(--accent-text)}
.group-toggle:focus-visible,.service-item:focus-visible{outline:2px solid var(--accent-text);outline-offset:-2px}
.service-name{display:flex;align-items:baseline;justify-content:space-between;gap:6px}.service-name .el-tag{flex:none}.service-name strong,.service-item small{min-width:0;overflow-wrap:anywhere}.service-item small{color:var(--muted);font-size:12px;line-height:1.5}
@media(max-width:900px){
  .service-workbench{grid-template-columns:minmax(0,1fr);grid-template-rows:auto 1fr}
  .service-list nav{max-height:180px;flex:auto}
}
</style>
