<script setup>
import {computed,inject,ref} from 'vue'
import {useReportDataset} from '../use-field-labels'
import {ElMessage} from 'element-plus'
import ServicePayloadDoc from './ServicePayloadDoc.vue'
import ServiceResponseCodes from './ServiceResponseCodes.vue'

const props=defineProps({service:Object,schema:Object,endpoint:String,method:String,methods:Array,labels:Object})
const jobs=inject('platformJobs',ref([]))
useReportDataset(()=>jobs.value.find(job=>job.id===props.service.source))
const shell=ref(/win/i.test(navigator.platform)?'PowerShell':'Bash')
const emit=defineEmits(['method'])
const operation=computed(()=>props.schema.paths[props.service.endpoint].post)
const tokenPath=computed(()=>'/services/'+props.service.id+'/token')
const request=computed(()=>operation.value.requestBody.content['application/json'])
const status=ref('200')
const response=computed(()=>operation.value.responses[status.value])
const media=computed(()=>response.value?.content?.['application/json'])
const selectedCode=ref('')
const errorExamples=computed(()=>status.value==='200'?{}:media.value?.examples||{})
const errorCode=computed(()=>selectedCode.value in errorExamples.value?selectedCode.value:Object.keys(errorExamples.value)[0])
const example=computed(()=>media.value?.examples?.[status.value==='200'?props.method:errorCode.value]?.value||media.value?.example)
const methodParam=computed(()=>operation.value.parameters.find(p=>p.name==='method'))
const classes=computed(()=>props.schema['x-classes'])
const command=computed(()=>{
  const windows=shell.value==='PowerShell'
  const token=windows?'$env:RISK_SERVICE_TOKEN':'$RISK_SERVICE_TOKEN'
  return [
    (windows?'curl.exe':'curl')+' -X POST',
    '-H "Authorization: Bearer '+token+'"',
    '-H "Content-Type: application/json"',
    '--data-binary "@request.json"',
    '"'+location.origin+props.endpoint+'"',
  ].join(' '+(windows?String.fromCharCode(96):'\\')+'\n  ')
})
async function copy(){
  try{await navigator.clipboard.writeText(command.value);ElMessage.success('已复制调用命令')}
  catch{ElMessage.error('请在示例中选择并复制命令')}
}
</script>
<template>
  <article class="service-docs" aria-label="接口文档内容">
    <section>
      <h3>获取服务令牌</h3>
      <p><strong>POST</strong> <code>{{tokenPath}}</code></p>
      <p>以 <code>application/json</code> 提交服务账号和密码。{{service.credentials_required?'请先在「服务管理」中设置独立账密并上线。':service.default_credentials?'当前使用本机默认账号 hscredit，密码 hscreditlab。':'当前使用「服务管理」中设置的独立账密。'}}</p>
      <pre><code>{{JSON.stringify({username:service.username,password:service.default_credentials?'hscreditlab':'填写服务密码'},null,2)}}</code></pre>
      <p>成功后将 <code>data.access_token</code> 填入预测请求头。签发满 30 分钟后重新获取，旧令牌在第 33 分钟失效。</p>
    </section>
    <section>
      <h3>请求参数</h3>
      <dl class="contract">
        <dt>鉴权 · 必填</dt><dd><code>Authorization: Bearer &lt;SERVICE_TOKEN&gt;</code></dd>
        <dt>内容类型</dt><dd><code>application/json</code></dd>
        <dt>Query · 可选</dt><dd><code>method</code> · string · 默认 <code>{{methodParam.schema.default}}</code>。{{methodParam.description}}</dd>
      </dl>
      <label class="method-choice">预测方法 <el-select class="compact-choice" :model-value="method" aria-label="文档预测方法" @change="emit('method',$event)">
        <el-option v-for="m in methods" :key="m" :value="m" :label="m+' · '+labels[m]"/></el-select></label>
      <h4>Body 参数 · 必填</h4>
      <ServicePayloadDoc :media="request" :example="request.example" caption="请求示例 · request.json"/>
    </section>
    <section>
      <h3>返回响应</h3>
      <details><summary>响应码表</summary><ServiceResponseCodes :rows="operation['x-response-codes']"/></details>
      <el-radio-group v-model="status" size="small" aria-label="响应状态码">
        <el-radio-button v-for="(_,code) in operation.responses" :key="code" :value="code">{{code}}</el-radio-button>
      </el-radio-group>
      <p class="response-caption">HTTP {{status}} · {{response.description}}</p>
      <label v-if="Object.keys(errorExamples).length>1" class="method-choice">标准响应码 <el-select :model-value="errorCode" aria-label="标准响应码" @update:model-value="selectedCode=$event">
        <el-option v-for="(item,code) in errorExamples" :key="code" :label="code+' · '+item.summary" :value="code"/></el-select></label>
      <ServicePayloadDoc v-if="media" :media="media" :example="example" :method="method" :caption="status==='200'?'成功示例 · '+method:'错误示例'"/>
      <p v-for="(header,name) in response.headers" :key="name" class="example-note">响应头 <code>{{name}}</code> · {{header.description}}</p>
      <p v-if="status==='200' && classes?.length" class="example-note">类别顺序 <code>{{JSON.stringify(classes)}}</code></p>
      <p v-if="status==='200' && service.threshold!=null && methods.includes('predict_proba') && methods.includes('predict')" class="example-note">正类 1 的概率 ≥ <code>{{service.threshold}}</code> 时预测为 1。</p>
    </section>
    <section>
        <h3>请求示例代码</h3>
        <div class="code-box">
          <header><label>cURL <el-select class="compact-choice" v-model="shell" aria-label="命令环境" size="small" :empty-values="[null, undefined]"><el-option value="PowerShell" label="PowerShell"/><el-option value="Bash" label="Bash"/></el-select></label>
            <el-button link @click="copy">复制命令</el-button></header>
          <pre><code>{{command}}</code></pre>
        </div>
        <p class="example-note">将当前服务令牌设为环境变量 <code>RISK_SERVICE_TOKEN</code>，将请求体保存为 <code>request.json</code>。</p>
    </section>
    <details><summary>OpenAPI Schema</summary>
      <p class="schema-path"><strong>GET</strong> <code>/services/{{service.id}}/openapi.json</code><span>使用当前服务令牌鉴权</span></p>
      <pre><code>{{JSON.stringify(schema,null,2)}}</code></pre>
    </details>
  </article>
</template>
<style scoped>
.service-docs{font-size:13px;line-height:1.65;color:var(--text);font-variation-settings:"wght" 500,"BEVL" 80}
.service-docs>section{margin:0 0 22px}
.service-docs h4{margin:12px 0 7px;font-size:var(--font-body)}
.method-choice{display:flex;gap:10px;align-items:center}.method-choice .el-select{width:220px}
.response-caption{margin:10px 0 6px}
.service-docs h3{margin:0 0 10px;font-size:14px;line-height:1.45;font-variation-settings:"wght" 650,"BEVL" 80}
.service-docs code,.service-docs pre{font-family:var(--service-mono);font-variation-settings:normal;font-weight:400;font-size:12px}
.contract{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:7px 16px;margin:0 0 20px}.contract dt,.example-note,.schema-path span{color:var(--muted)}
.contract dd{margin:0;overflow-wrap:anywhere}.contract dd code{background:var(--soft);padding:1px 3px}
.code-box{border:1px solid var(--border);min-width:0;background:var(--soft)}.code-box header{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:5px 12px;background:var(--surface);border-bottom:1px solid var(--line-soft)}
.code-box label{display:inline-flex;align-items:center;gap:10px;font-size:12px;font-weight:600}.code-box select{color:var(--text);background:var(--surface);border:1px solid var(--border);padding:3px 4px;font:inherit}
.service-docs pre{margin:0;padding:12px 14px;line-height:1.65;background:var(--soft);white-space:pre-wrap;overflow-wrap:anywhere;tab-size:2}
.example-note{font-size:12px;line-height:1.6;margin:8px 0 14px;overflow-wrap:anywhere}
.service-docs details{border-top:1px solid var(--line-soft);padding:0 2px}
.service-docs summary{cursor:pointer;padding:10px 0;font-size:13px;font-weight:600}.service-docs summary::marker{color:var(--muted);font-size:10px}
.service-docs summary code{margin-left:6px;color:var(--muted)}.service-docs details[open]{padding-bottom:10px}
.schema-path{margin:0 0 8px;display:flex;align-items:baseline;flex-wrap:wrap;gap:6px 10px;font-size:12px;overflow-wrap:anywhere}.schema-path strong{color:var(--accent-text)}

</style>
