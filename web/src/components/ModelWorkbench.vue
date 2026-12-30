<script setup>
import {useDatasetLabels} from '../dataset-labels'
import TargetConfig from './TargetConfig.vue'
import {useTargetConfig} from '../target-config'
import {datasetDraftKey,rememberForm} from '../form-drafts'
import {modelResultSelection,followModelResult} from '../model-result'
import {computed,ref,reactive,watch} from 'vue'
import {api} from '../api'
import OptionalParameters from './OptionalParameters.vue'
import {modelParametersSchema} from '../editor-context'
import {scopeOptions} from '../parameter-overrides'
import {modelParameterSpecs,selectedModelParameters,modelParameterGroups} from '../model-options'
import ModelSelection from './ModelSelection.vue'
import {workflowDefaults,workflowSpecs,running,useWorkflowOutput} from '../workflow-parameters'
import {matchesJob,featureConsent} from '../job-config'
import TaskRunBar from './TaskRunBar.vue'
import WorkflowResults from './WorkflowResults.vue'
import BatchResultPicker from './BatchResultPicker.vue'
import {submitDatasetRuns} from '../dataset-runs'
const {datasetLabel}=useDatasetLabels()
const props=defineProps({dataset:Object,datasets:Array,runDatasets:{type:Array,required:true},samplePlan:{type:Object,required:true},catalog:Object,compare:Boolean})
const emit=defineEmits(['created','settled'])
const job=ref(null),error=ref(''),busy=ref(false),searchText=ref('{}'),explainJob=ref(null),sampleText=ref('1'),sampleDataset=ref(''),modelFile=ref('model.joblib')
const sampleOverrides=ref({})
const parametersPending=ref(false),explainPending=ref(false)
const targetConfig=useTargetConfig(()=>props.dataset,'training',{page:true})
const form=reactive({...workflowDefaults(props.catalog.parameters,'model'),library_params:{},features:[],models:props.catalog.parameters.defaults.models.slice(0,1),model_params:{},model_fit_params:{}})
const columns=computed(()=>props.dataset?.columns||[]),models=computed(()=>props.catalog.models||{})
sampleDataset.value=props.dataset.id
const selection=modelResultSelection(props.dataset,props.compare)
const onError=message=>{error.value=message}
const onSettled=record=>emit('settled',record)
followModelResult(()=>selection.selected.value.jobId,job,api,onError)
followModelResult(()=>selection.selected.value.explainId,explainJob,api,onError)
const {output,stop,stopping}=useWorkflowOutput(job,api,onError,onSettled)
const {output:explainOutput,stop:stopExplain,stopping:stoppingExplain}=useWorkflowOutput(explainJob,api,onError,onSettled)
const explaining=ref(false)
rememberForm(datasetDraftKey(props.dataset,props.compare?'compare':'experiment'),
  () => ({form,cvEnabled:form.cv!=null,target:targetConfig.saved,searchText:searchText.value,sampleText:sampleText.value,sampleDataset:sampleDataset.value,sampleOverrides:sampleOverrides.value,modelFile:modelFile.value}),
  saved => {
    Object.assign(form,saved.form)
    // 旧版草稿总会写入默认三折；新版显式选择的三折可原样恢复。
    if(saved.cvEnabled===undefined && form.cv===3)form.cv=null
    targetConfig.restore(saved.target)
    searchText.value=saved.searchText ?? '{}'
    sampleText.value=saved.sampleText ?? '1'
    sampleDataset.value=saved.sampleDataset ?? props.dataset.id
    sampleOverrides.value=saved.sampleOverrides || {}
    modelFile.value=saved.modelFile || 'model.joblib'
  })
watch(()=>targetConfig.sources.slice(),(names,old)=>{form.features=form.features.filter(c=>!names.includes(c)||old.includes(c))},{flush:'sync'})
const searchSchema = computed(() => modelParametersSchema(form.models, models.value))
const specs=computed(()=>workflowSpecs(props.catalog.parameters,'model',columns.value,searchSchema.value))
const selectedKey=computed(()=>form.models[0])
const selectedModel=computed(()=>models.value[selectedKey.value])
const constructorSpecs=computed(()=>props.compare?[]:modelParameterSpecs(selectedModel.value).map(s=>({...s,key:'model:'+s.key,apiName:s.key})))
const allSpecs=computed(()=>[...specs.value,...constructorSpecs.value])
const settings=computed(()=>({...form,search_spaces:searchText.value,...Object.fromEntries(constructorSpecs.value.map(s=>[s.key,Object.hasOwn(form.model_params[selectedKey.value]||{},s.apiName)?form.model_params[selectedKey.value][s.apiName]:s.default]))}))
const groups=computed(()=>{
  const groups=scopeOptions(props.catalog.parameters,'model',{workflow:true,model_mode:props.compare?'compare':'experiment'})
  if(!props.compare&&selectedModel.value)Object.assign(groups,modelParameterGroups(selectedKey.value,selectedModel.value))
  return groups
})
const overrides=computed({
  get(){
    const result={...form.library_params}
    if(!props.compare&&selectedModel.value){
      result.model=Object.fromEntries(Object.entries(form.model_params[selectedKey.value]||{}).filter(([key])=>!Object.hasOwn(selectedModel.value.params,key)))
      result.fit=form.model_fit_params[selectedKey.value]||{}
    }
    return result
  },
  set(values){
    const {model,fit,...library}=values
    form.library_params=library
    if(!props.compare&&selectedModel.value){
      const basic=Object.fromEntries(Object.entries(form.model_params[selectedKey.value]||{}).filter(([key])=>Object.hasOwn(selectedModel.value.params,key)))
      form.model_params[selectedKey.value]={...basic,...model}
      if(Object.keys(fit||{}).length)form.model_fit_params[selectedKey.value]=fit
      else delete form.model_fit_params[selectedKey.value]
    }
  },
})
function setOption(key,value){if(key==='search_spaces')searchText.value=value;else if(key.startsWith('model:'))form.model_params[selectedKey.value]={...form.model_params[selectedKey.value],[key.slice(6)]:value};else form[key]=value}
function configuration(){
  return {
    ...form,...targetConfig.payload,...props.samplePlan.payload,kind:'model',workflow:true,
    include_target_features:featureConsent({...form,...targetConfig.payload}),
    sample_key:form.sample_key||null,
    model_mode:props.compare?'compare':'experiment',
    model_params:props.compare ? selectedModelParameters(form.models,models.value,form.model_params) : Object.fromEntries(form.models.map(k=>[k,form.model_params[k]||{}])),
    model_fit_params:Object.fromEntries(form.models.filter(k=>form.model_fit_params[k]).map(k=>[k,form.model_fit_params[k]])),
    search_spaces:form.search?JSON.parse(searchText.value):{},
  }
}

const current=computed(()=>{
  if(targetConfig.error||props.samplePlan.error)return false
  try{return matchesJob(job.value,configuration(),props.runDatasets)}catch{return false}
})
const currentExplanation=computed(()=>{
  const record=explainJob.value
  if(!current.value||!record||record.config.source_job!==job.value.id)return null
  const source=props.datasets.find(d=>d.id===sampleDataset.value)
  const rows=sampleText.value.split(',').map(v=>Number(v.trim())-1)
  return source&&matchesJob(record,{model_file:modelFile.value,sample_rows:rows,library_params:sampleOverrides.value},[source])?record:null
})
// 解释任务运行时把进度放在按钮下方，成功后将新报告追加到已有模型报告末尾。
const panels=computed(()=>{
  const model={job:job.value,...output}
  const explanation={job:currentExplanation.value,...explainOutput}
  if(!current.value)return []
  if(!explanation.job)return [model]
  return explanation.job.status==='成功'?[model,explanation]:[explanation,model]
})
let resultRequest=0
async function run(){
  if(parametersPending.value||props.samplePlan.error)return
  busy.value=true
  error.value=''
  const token=++resultRequest
  const sequence=selection.begin()
  try{
    const jobs=await submitDatasetRuns(api,configuration(),props.runDatasets)
    for(const job of jobs)emit('created',job)
    const [created]=jobs
    if(token===resultRequest && selection.select(sequence,created.id)){
      job.value=created
      sampleDataset.value=created.dataset_id
      explainJob.value=null
      modelFile.value='model.joblib'
    }
  }catch(e){if(token===resultRequest)error.value=e.message}finally{busy.value=false}
}
async function open(row){
  const token=++resultRequest
  const sequence=selection.begin()
  error.value=''
  try{
    const record=running(row)&&row.config?{...row}:await api('/jobs/'+row.id)
    if(token!==resultRequest || !selection.select(sequence,record.id))return
    job.value=record
    sampleDataset.value=row.dataset_id
    explainJob.value=null
    modelFile.value='model.joblib'
  }catch(e){if(token===resultRequest)error.value=e.message}
}
async function explain(){
  if(explainPending.value||explaining.value||busy.value||running(currentExplanation.value))return
  explaining.value=true
  error.value=''
  const source=job.value.id
  const sequence=selection.begin()
  try{
    const rows=sampleText.value.split(',').map(v=>Number(v.trim())-1)
    if(rows.some(n=>!Number.isInteger(n)||n<0))throw Error('请输入从 1 开始的行号，多个行号用逗号分隔')
    const created=await api('/jobs',{method:'POST',body:JSON.stringify({kind:'explain',workflow:true,dataset_id:sampleDataset.value,dataset_revision:props.datasets.find(d=>d.id===sampleDataset.value)?.revision||1,source_job:source,model_file:modelFile.value,sample_rows:rows,library_params:sampleOverrides.value})})
    emit('created',created)
    if(job.value?.id===source && selection.selected.value.jobId===source && selection.select(sequence,source,created.id))explainJob.value=created
  }catch(e){if(job.value?.id===source)error.value=e.message}finally{explaining.value=false}
}
</script>
<template>
  <section class="panel config-panel"><el-alert v-if="error" :title="error" type="error" :closable="false"/>
    <el-form @submit.prevent label-position="top"><TargetConfig :config="targetConfig" :dataset="dataset"/>
      <ModelSelection shared-editor v-model:models="form.models" v-model:parameters="form.model_params" v-model:fit-parameters="form.model_fit_params" :catalog="models" :compare="compare"/>
      <OptionalParameters context="model" @pending="parametersPending=$event" :specs="allSpecs" :values="settings" :extensions="groups" v-model:overrides="overrides" @change="setOption"/>

    <p v-if="form.selector==='iv_batch'" class="muted">在训练样本上分批读取原始字段，按分箱 IV 筛选后再编码训练。预筛明细随模型报告一并导出。</p>
    <p v-else-if="(form.features.length||dataset.default_features?.length||columns.length)>200" class="muted">当前选择将整表取数并训练。字段较多时，单模型直接训练可在「特征选择」中启用分批 IV 预筛以降低内存占用。</p>
    <p v-if="form.sample_key" class="muted">按 {{form.sample_key}} 隔离样本，内部留出和验证按组划分。</p>
    <p v-if="form.features.some(c=>targetConfig.sources.includes(c))" class="muted" role="status">已手动勾选标签来源字段，请确认预测时可取得这些字段。</p>
    </el-form>
  </section>
  <section v-if="current&&job?.status==='成功'" class="panel">
    <h2>样本预测解释</h2>
    <div class="form-grid">
      <label>模型文件<el-select v-model="modelFile"><el-option v-for="file in job.artifacts.filter(f=>f.startsWith('model')&&f.endsWith('.joblib'))" :key="file" :value="file"/></el-select></label>
      <label>样本数据集<el-select v-model="sampleDataset"><el-option v-for="d in datasets" :key="d.id" :value="d.id" :label="datasetLabel(d)"/></el-select></label>
      <label>样本行号（从1开始，最多10个）<el-input v-model="sampleText" placeholder="1,2,3"/></label>
      <OptionalParameters context="explain" @pending="explainPending=$event" title="解释参数" :specs="[]" :values="{}" :extensions="scopeOptions(catalog.parameters,'explain')" v-model:overrides="sampleOverrides"/>
    </div>
  </section>
  <TaskRunBar>
    <template #summary>{{runDatasets.length>1?runDatasets.length+' 份训练样本':datasetLabel(dataset)}} · {{form.models.length}} 个模型</template>
    <el-button v-if="running(explainJob)" :loading="stoppingExplain" @click="stopExplain">{{currentExplanation?'停止解释':'停止上次解释'}}</el-button>
    <el-button v-if="current&&job?.status==='成功'" :loading="explaining" :disabled="explainPending||busy||running(currentExplanation)" @click="explain">分析样本 SHAP</el-button>
    <el-button v-if="running(job)" :loading="stopping" @click="stop">{{current?'停止任务':'停止上次任务'}}</el-button>
    <el-button type="primary" :disabled="parametersPending||!!targetConfig.error||!!samplePlan.error||!form.models.length" :loading="busy" @click="run">{{compare?'运行模型对比':'运行模型实验'}}</el-button>
  </TaskRunBar>
  <el-alert v-if="job&&!current" type="info" :closable="false" title="配置已变更，原结果可在任务管理查看。请重新运行以生成当前结果。"/>
  <BatchResultPicker :job="job" @select="open"/>
  <WorkflowResults v-for="panel in panels" :key="panel.job.id" v-bind="panel"/>
</template>

