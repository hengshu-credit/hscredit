<script setup>
import {computed, onMounted, reactive, ref, watch} from 'vue'
import {ElMessage} from 'element-plus'
import {rulesSchema} from '../editor-context'
import CodeEditor from './CodeEditor.vue'
import FilePickerButton from './FilePickerButton.vue'
import ServiceCalls from './ServiceCalls.vue'
import ServiceConsole from './ServiceConsole.vue'
import {readDraft,rememberForm} from '../form-drafts'
import {api} from '../api'
import {taskName} from '../task-center'
import {windowMessageBox} from '../window-message-box'

const props=defineProps({dataset:Object,datasets:Array})
const fieldSource=ref()
watch(()=>props.dataset?.id,(id,previous)=>{
  if(fieldSource.value===previous || !props.datasets?.some(row=>row.id===fieldSource.value))fieldSource.value=id
},{immediate:true})
const ruleFields=computed(()=>props.datasets?.find(d=>d.id===fieldSource.value)?.columns||[])
const publishing=ref(false), callService=ref(null), services=ref([]), jobs=ref([]), activeId=ref('')
const source=ref('job'),name=ref(''),jobId=ref(''),file=ref('model.joblib'),upload=ref(null),trusted=ref(false),logic=ref('or'),rulesText=ref('[{"name":"高风险","expression":"评分 < 500"}]')
const error=ref(''),publishError=ref(''),busy=ref(false),loading=ref(false)
const sessions=reactive(new Map()), updating=reactive(new Set())
const active=computed(()=>services.value.find(row=>row.id===activeId.value))
const tab=ref('test')
const selected=computed(()=>jobs.value.find(j=>j.id===jobId.value))
const artifacts=job=>(job?.artifacts||[]).filter(f=>f.startsWith('model')&&f.endsWith('.joblib'))
const files=computed(()=>artifacts(selected.value))
const jobLabel=job=>[taskName(job),job.dataset_name,new Date(job.created_at).toLocaleString('zh-CN'),job.id.slice(0,8)].join(' · ')
function fileLabel(f){
  if(f!=='model.joblib')return f
  return selected.value?.kind==='model'?'默认模型 · '+f:'规则集 · '+f
}
function sourceLabel(row){
  if(!row.source)return '手写规则集'
  if(row.source==='手工上传')return row.source
  const job=jobs.value.find(j=>j.id===row.source)
  return job?taskName(job)+' · '+job.dataset_name:'任务 '+row.source.slice(0,8)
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
function receiveToken(id,token){
  const state=session(id)
  Object.assign(state,{token,issued:true,result:null,error:'',running:false,request:state.request+1})
}
let revision=0
async function refresh(){
  const seq=++revision
  loading.value=true;error.value=''
  try{
    const [rows,tasks]=await Promise.all([api('/services'),api('/jobs')])
    if(seq!==revision)return
    services.value=rows;jobs.value=tasks.filter(j=>j.status==='成功'&&artifacts(j).length)
    if(!active.value)activeId.value=rows[0]?.id||''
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
      const binding=source.value==='job'?{source_job:jobId.value,model_file:file.value}:{rules:JSON.parse(rulesText.value),logic:logic.value}
      row=await api('/services',{method:'POST',body:JSON.stringify({name:name.value.trim(),...binding})})
    }
    const {token,...service}=row
    receiveToken(service.id,token)
    services.value=[service,...services.value];activeId.value=service.id
    publishing.value=false;name.value='';upload.value=null;trusted.value=false
    await refresh()
  }catch(e){publishError.value=e instanceof SyntaxError?'请填写有效的规则 JSON':e.message}
  finally{busy.value=false}
}
async function manage(row,action){
  if(updating.has(row.id))return
  updating.add(row.id)
  try{
    if(action==='rotate'){
      try{await windowMessageBox.confirm('重新生成后，调用「'+row.name+'」的客户端需要更新令牌。','重新生成令牌',{confirmButtonText:'重新生成',cancelButtonText:'取消'})}catch{return}
      const result=await api('/services/'+row.id+'/rotate-token',{method:'POST'})
      receiveToken(row.id,result.token)
      ElMessage.success(row.name+' 的令牌已更新')
    }else{
      await api('/services/'+row.id,{method:'PATCH',body:JSON.stringify({enabled:!row.enabled})})
      await refresh()
    }
  }catch(e){ElMessage.error(e.message)}
  finally{updating.delete(row.id)}
}
onMounted(refresh)
</script>
<template>
  <el-alert v-if="error" :title="error" type="error" closable @close="error=''"/>
  <div class="service-workbench">
    <section class="panel service-list" aria-label="已发布服务">
      <header class="panel-heading"><h2>已发布服务 <small>{{services.length}}</small></h2><el-button link :loading="loading" @click="refresh">刷新</el-button></header>
      <el-button type="primary" class="publish-service" @click="openPublish">发布服务</el-button>
      <nav aria-label="选择服务"><button v-for="row in services" :key="row.id" class="service-item" type="button"
        :aria-current="row.id===activeId?'true':undefined" @click="activeId=row.id">
        <span class="service-name"><strong>{{row.name}}</strong><el-tag size="small" :type="row.enabled?'success':'info'">{{row.enabled?'已上线':'已下线'}}</el-tag></span>
        <small>{{sourceLabel(row)}}<template v-if="row.model_file"> · {{row.model_file}}</template></small>
      </button></nav>
    </section>
    <ServiceConsole v-if="active" :key="active.id" v-model:tab="tab" :service="active" :session="session(active.id)" :source-label="sourceLabel(active)"
      @calls="callService=active" @toggle="manage(active,'toggle')" @rotate="manage(active,'rotate')"/>
    <section v-else class="panel"><p class="muted" role="status">{{loading?'正在读取服务…':'还没有已发布的服务。'}}</p></section>
  </div>
  <el-dialog v-model="publishing" destroy-on-close :show-close="!busy" :close-on-press-escape="!busy" title="发布推理服务" width="min(760px, 95vw)" :close-on-click-modal="!busy"><el-alert v-if="publishError" :title="publishError" type="error" :closable="false"/>
    <el-form @submit.prevent label-position="top"><div class="form-grid"><el-form-item label="服务名称"><el-input aria-label="服务名称" v-model="name" maxlength="100"/></el-form-item><el-form-item label="发布来源"><el-select aria-label="发布来源" v-model="source"><el-option label="策略／模型任务产物" value="job"/><el-option label="手工上传 hscredit 模型" value="upload"/><el-option label="手写 RuleSet" value="rules"/></el-select></el-form-item>
      <template v-if="source==='job'"><el-form-item label="成功任务"><el-select aria-label="成功任务" v-model="jobId" filterable><el-option v-for="j in jobs" :key="j.id" :value="j.id" :label="jobLabel(j)"/></el-select></el-form-item><el-form-item label="模型文件"><el-select aria-label="模型文件" v-model="file"><el-option v-for="f in files" :key="f" :value="f" :label="fileLabel(f)"/></el-select></el-form-item></template>
      <template v-if="source==='upload'"><el-form-item label="模型文件（joblib / pickle，100 MB以内）"><FilePickerButton v-model="upload" label="选择模型文件" accept=".joblib,.pkl,.pickle" :disabled="busy"/></el-form-item><el-form-item label="文件来源"><el-checkbox v-model="trusted">我确认文件来自可信来源</el-checkbox><span class="form-help">pickle/joblib 反序列化可以执行代码，请仅导入您信任的模型。</span></el-form-item></template>
      <template v-if="source==='rules'"><el-form-item label="字段提示来源"><el-select v-model="fieldSource" clearable filterable placeholder="选择参考数据集"><el-option v-for="d in datasets" :key="d.id" :value="d.id" :label="d.name"/></el-select></el-form-item><el-form-item label="组合逻辑"><el-select v-model="logic"><el-option label="任一命中" value="or"/><el-option label="全部命中" value="and"/></el-select></el-form-item><el-form-item class="full-width" label="RuleSet 规则（JSON数组，包含 name 和 expression）"><CodeEditor v-model="rulesText" :schema="rulesSchema" :expression-context="{fields:ruleFields, embedded:true}" label="RuleSet 规则" :rows="5"/></el-form-item></template>
    </div><div class="submit-bar"><p class="muted">发布到当前 FastAPI 实例，使用相同地址和端口；每个服务独立生成令牌。</p><el-button type="primary" :loading="busy" :disabled="!name.trim()||(source==='job'&&!files.includes(file))||(source==='upload'&&(!upload||!trusted))" @click="publish">上线服务</el-button></div></el-form>
    <WindowResizeHandle/>
  </el-dialog>
  <ServiceCalls v-if="callService" :key="callService.id" :service="callService" @close="callService=null"/>
</template>
<style scoped>
.service-workbench{display:grid;flex:1;min-height:0;grid-template-columns:clamp(230px,19%,300px) minmax(0,1fr);grid-template-rows:minmax(0,1fr);align-items:stretch;gap:14px}
.service-workbench>.panel{min-width:0;min-height:0;margin:0}
.service-list{display:flex;flex-direction:column}.service-list h2{margin:0;font-size:var(--font-title)}.service-list h2 small{margin-left:3px;font-size:12px;color:var(--muted)}
.publish-service{flex:none;width:100%;margin-bottom:12px}
.service-list nav{display:grid;align-content:start;gap:3px;flex:1;min-height:0;overflow:auto;overscroll-behavior:contain}
.service-item{display:grid;gap:5px;text-align:left;width:100%;padding:10px;border:0;border-left:3px solid transparent;font:inherit;font-size:13px;color:var(--text);background:transparent;cursor:pointer}
.service-item:hover{background:var(--hover)}.service-item[aria-current]{background:var(--accent-soft);border-color:var(--accent-text)}
.service-name{display:flex;align-items:center;justify-content:space-between;gap:6px}.service-name strong,.service-item small{overflow-wrap:anywhere}.service-item small{color:var(--muted);font-size:12px;line-height:1.5}
@media(max-width:900px){
  .service-workbench{grid-template-columns:minmax(0,1fr);grid-template-rows:auto 1fr}
  .service-list nav{max-height:180px;flex:auto}
}
</style>
