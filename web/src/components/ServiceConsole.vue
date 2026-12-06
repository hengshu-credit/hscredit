<script setup>
import {computed, onMounted, ref, watch} from 'vue'
import {ElMessage} from 'element-plus'
import {api} from '../api'
import {writeDraft} from '../form-drafts'
import {formatServiceJson} from '../service-json'
import CodeEditor from './CodeEditor.vue'
import ServiceApiDocs from './ServiceApiDocs.vue'
import ServiceCredentialsDialog from './ServiceCredentialsDialog.vue'

const props=defineProps({service:{type:Object,required:true},session:{type:Object,required:true},sourceLabel:String})
const emit=defineEmits(['calls','toggle','saved'])
const credentialMode=ref('')
const state=props.session, id=props.service.id
const tab=defineModel('tab',{type:String,default:'test'})
const schemaError=ref('')
const labels={all:'全部输出',predict:'预测结果',predict_proba:'类别概率',predict_score:'评分'}
const operation=computed(()=>state.schema?.paths?.[props.service.endpoint]?.post)
const methods=computed(()=>operation.value?.parameters?.find(p=>p.name==='method')?.schema.enum || ['all'])
const requestBody=computed(()=>operation.value?.requestBody.content['application/json'])
const endpoint=computed(()=>props.service.endpoint+(state.method==='all'?'':'?method='+state.method))
const modelType=computed(()=>props.service.model_type || state.schema?.['x-model-type'])
const expiryHint=ref('')
const localTime=new Intl.DateTimeFormat('zh-CN',{year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23'})
watch(()=>state.token.trim(),(token,_,onCleanup)=>{
  expiryHint.value=''
  if(!token)return
  const controller=new AbortController()
  const timer=setTimeout(async()=>{
    try{
      const response=await fetch('/services/'+id+'/token/expiry',{headers:{Authorization:'Bearer '+token},signal:controller.signal,cache:'no-store'})
      if(!response.ok){
        if(!controller.signal.aborted)expiryHint.value=response.status===401?'令牌已过期或无效':'暂时无法获取有效期'
        return
      }
      const {data}=await response.json()
      const expires=localTime.format(new Date(data.expires_at)),last=localTime.format(new Date(data.valid_until))
      if(!controller.signal.aborted)expiryHint.value='有效期截止 '+expires+'，最晚到 '+last
    }catch{
      if(!controller.signal.aborted)expiryHint.value='暂时无法获取有效期'
    }
  },250)
  onCleanup(()=>{clearTimeout(timer);controller.abort()})
},{immediate:true,flush:'sync'})

watch(()=>state.text,text=>{if(text!=null)writeDraft('service-request/'+id,text)},{flush:'sync'})
async function load(){
  schemaError.value=''
  try{
    const schema=await api('/services/'+id+'/schema')
    state.schema=schema
    if(state.text==null)state.text=JSON.stringify(requestBody.value.example,null,2)
  }catch(e){schemaError.value=e.message}
}
onMounted(()=>{if(!state.schema)load()})
function selectMethod(value){
  if(state.method===value)return
  state.method=value;state.request++;state.running=false;state.result=null;state.error=''
}
async function test(){
  const current=++state.request
  state.running=true;state.error='';state.result=null
  try{
    const body=state.text
    JSON.parse(body)
    const res=await fetch(endpoint.value,{method:'POST',headers:{'Content-Type':'application/json',Authorization:'Bearer '+state.token.trim()},body})
    const raw=await res.text()
    if(current!==state.request)return
    const text=formatServiceJson(raw)??raw
    state.result={status:res.status,ok:res.ok,id:res.headers.get('X-Request-ID'),text}
  }catch(e){if(current===state.request)state.error=e instanceof SyntaxError?'请求体需要有效的 JSON':e.message}
  finally{if(current===state.request)state.running=false}
}
function exportSchema(){
  const url=URL.createObjectURL(new Blob([JSON.stringify(state.schema,null,2)],{type:'application/json'}))
  const a=document.createElement('a');a.href=url;a.download=id+'-openapi.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
}
function setToken(token){
  Object.assign(state,{token,issued:!!token,result:null,error:'',running:false,request:state.request+1})
}
function credentialsSaved(row){
  setToken('')
  state.schema=null
  emit('saved',row)
  load()
  ElMessage.success('服务账密已更新')
}
async function copyToken(){
  try{await navigator.clipboard.writeText(state.token);ElMessage.success('已复制当前服务令牌')}catch{ElMessage.error('请在令牌输入框中复制')}
}
</script>
<template>
  <section class="panel service-console" :aria-label="service.name+'服务详情'">
    <header class="panel-heading"><div><h2>{{service.name}} <el-tag :type="service.enabled?'success':'info'">{{service.credentials_required?'待设置账密':service.enabled?'已上线':'已下线'}}</el-tag></h2>
      <p class="muted">{{sourceLabel}}<template v-if="modelType"> · {{modelType}}</template><template v-if="service.model_file"> · {{service.model_file}}</template><template v-if="service.model_key && service.model_file==='model.joblib'">（{{service.model_key}}）</template></p></div>
      <div class="service-actions"><el-button @click="emit('calls')">调用记录</el-button>
        <el-dropdown trigger="click" @command="action=>action==='settings'?credentialMode='settings':emit('toggle')"><el-button>服务管理 ▾</el-button><template #dropdown><el-dropdown-menu>
          <el-dropdown-item command="toggle" :disabled="service.credentials_required">{{service.enabled?'下线服务':'上线服务'}}</el-dropdown-item>
          <el-dropdown-item command="settings">设置服务账密</el-dropdown-item>
        </el-dropdown-menu></template></el-dropdown>
      </div>
    </header>
    <el-tabs v-model="tab"><el-tab-pane label="预测调试" name="test"/><el-tab-pane label="接口文档" name="docs"/></el-tabs>
    <div :key="tab" class="console-body" :class="{'test-body':tab==='test'}">
    <div class="endpoint"><strong>POST</strong><code>{{endpoint}}</code>
      <el-button v-if="tab==='test'" type="primary" :disabled="!state.schema||!!schemaError||!service.enabled||!state.token.trim()||!state.text?.trim()" :loading="state.running" @click="test">发送测试请求</el-button>
      <el-button v-if="tab==='docs' && state.schema" size="small" @click="exportSchema">下载 OpenAPI 文档</el-button>
    </div>
    <el-alert v-if="schemaError" type="error" :closable="false"><template #title>{{schemaError}} <el-button link @click="load">重试</el-button></template></el-alert>
    <p v-else-if="!state.schema" role="status" class="muted">正在读取服务文档…</p>
    <template v-else>
      <template v-if="tab==='test'">
        <div class="test-controls"><label>预测方法<el-select :model-value="state.method" aria-label="预测方法" @update:model-value="selectMethod">
          <el-option v-for="m in methods" :key="m" :value="m" :label="m==='all'?labels[m]:labels[m]+' · '+m"/>
        </el-select></label>
        <div class="token-field"><div class="token-label"><label :for="'service-token-'+id">服务令牌</label>
          <small :id="'service-token-expiry-'+id" aria-live="polite">{{expiryHint}}</small></div><div class="token-controls">
          <el-input :id="'service-token-'+id" v-model="state.token" type="password" show-password autocomplete="off" placeholder="输入当前服务的 Bearer 令牌" aria-label="当前服务令牌" :aria-describedby="'service-token-expiry-'+id" @input="state.issued=false"/>
          <el-button :disabled="!service.enabled" @click="credentialMode='issue'">获取令牌</el-button><el-button :disabled="!state.token" @click="copyToken">复制</el-button>
        </div></div></div>
        <p v-if="state.issued" class="muted" role="status">新令牌已填入，可直接发送测试请求。</p>
        <div class="test-panes"><section><div class="pane-title"><h3>请求体</h3><el-button link @click="state.text=JSON.stringify(requestBody.example,null,2)">使用示例</el-button></div>
          <CodeEditor v-model="state.text" :schema="requestBody.schema" label="预测请求体" fill resize="none"/>
        </section><section><div class="pane-title"><h3>响应</h3><small v-if="state.result?.id" class="call-id muted">调用编号 {{state.result.id}}</small><el-tag v-if="state.result" :type="state.result.ok?'success':'danger'">HTTP {{state.result.status}}</el-tag></div>
          <pre v-if="state.result" class="result-body">{{state.result.text}}</pre>
          <el-alert v-else-if="state.error" type="error" :title="state.error" :closable="false"/>
          <div v-else class="response-empty" role="status">{{state.running?'正在请求…':'等待发送请求'}}</div>
        </section></div>
      </template>
      <ServiceApiDocs v-else :service="service" :schema="state.schema" :endpoint="endpoint" :method="state.method" :methods="methods" :labels="labels" @method="selectMethod"/>
    </template>
    </div>
  </section>
  <ServiceCredentialsDialog v-if="credentialMode" :key="credentialMode" :service="service" :mode="credentialMode"
    @close="credentialMode=''" @saved="credentialsSaved" @issued="data=>setToken(data.access_token)"/>
</template>
<style scoped>
.token-label{display:flex;align-items:baseline;flex-wrap:wrap;gap:2px 8px}.token-label small{font-size:var(--font-caption);font-weight:normal;color:var(--muted)}
.service-console{--service-mono:ui-monospace,"Cascadia Code",Consolas,"Liberation Mono","Microsoft YaHei",monospace;display:flex;flex-direction:column;min-width:0;min-height:0;padding:0;container-type:inline-size}
.service-console>.panel-heading{padding:16px 20px 8px;margin:0;justify-content:space-between;flex:none}
.service-console .panel-heading,.service-actions,.pane-title,.endpoint{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.service-console h2,.service-console h3{margin:0}.service-console h2{font-size:16px;overflow-wrap:anywhere}.service-console h2 .el-tag{vertical-align:middle}.service-console .panel-heading p{margin:4px 0 0;font-size:12px;overflow-wrap:anywhere}
.service-console>.el-tabs{flex:none;padding:0 20px}.service-console :deep(.el-tabs__header){margin-bottom:0}.service-console :deep(.el-tabs__item){height:36px;font-size:13px}
.console-body{flex:1;min-height:0;min-width:0;overflow:auto;scrollbar-gutter:stable;overscroll-behavior:contain;padding:16px 16px 20px 20px;font-size:13px}
.test-body{display:flex;flex-direction:column}
.test-body>.endpoint{flex-wrap:nowrap}.test-body>.endpoint code{flex:1}.test-body>.endpoint .el-button{flex:none}
.endpoint{gap:8px 12px;padding:9px 12px;background:var(--soft);border:1px solid var(--line-soft);margin-bottom:20px}
.endpoint strong{color:var(--accent-text);font-size:12px}.endpoint code,.result-body{font-family:var(--service-mono);font-variation-settings:normal;font-size:12px;line-height:1.6}
.endpoint code{min-width:0;overflow-wrap:anywhere}.endpoint .el-button{margin-left:auto}
.token-field{display:grid;gap:5px;min-width:0}.token-controls{display:flex;align-items:center;gap:4px}.token-controls .el-input{flex:1;min-width:0}.token-controls .el-button{margin:0}
.test-controls,.test-panes{display:grid;gap:12px}.test-controls{grid-template-columns:minmax(0,2fr) minmax(0,3fr)}.test-controls label{display:grid;gap:5px;font-size:13px}
.test-panes{flex:1;min-height:240px;grid-template-columns:repeat(2,minmax(0,1fr));grid-auto-rows:minmax(240px,1fr);margin-top:16px}
.test-panes>section{display:flex;flex-direction:column;min-height:0;min-width:0}
.pane-title{flex:none;justify-content:space-between;min-height:32px;margin-bottom:5px}.pane-title h3{font-size:14px}.call-id{margin-left:auto;overflow-wrap:anywhere}
.test-panes .code-editor,.result-body,.response-empty{flex:1;min-height:0}
.result-body,.response-empty{border:1px solid var(--border);background:var(--soft);margin:0;padding:12px}.result-body{overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}.response-empty{color:var(--muted);font-size:13px}
@container(max-width:620px){.test-controls,.test-panes{grid-template-columns:1fr}.test-panes{min-height:492px}.service-console>.panel-heading,.service-console>.el-tabs{padding-inline:12px}.console-body{padding:12px}.endpoint .el-button{margin-left:0}}
@media(max-width:900px){.console-body{overflow:visible;scrollbar-gutter:auto}.test-panes{grid-auto-rows:clamp(240px,45dvh,480px)}}
</style>
