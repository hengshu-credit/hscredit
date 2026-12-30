<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {computed, onScopeDispose, provide, ref, watch} from 'vue'
import {api} from '../api'
import {featureConsent} from '../job-config'
import {taskName} from '../task-center'
import CodeEditor from './CodeEditor.vue'
import {modelParametersSchema,taskConfigSchema} from '../editor-context'
import FieldSelect from './FieldSelect.vue'
import ExploreGroupTime from './ExploreGroupTime.vue'
import {canGroup,defaultGroupTime} from '../explore-fields'
import SavedTaskTargets from './SavedTaskTargets.vue'
import {parseParameterJson,scopeOptions} from '../parameter-overrides'
import {featuresAfterTargetChange,reconfiguredTask,taskParameterContext,taskParameterSpecs} from '../workflow-parameters'
import OptionalParameters from './OptionalParameters.vue'
import ModelSelection from './ModelSelection.vue'
import {selectedModelParameters} from '../model-options'
import {readDraft,writeDraft} from '../form-drafts'

const {datasetLabel,jobDatasetLabel}=useDatasetLabels()
const props = defineProps({job:Object, datasets:Array, parameterCatalog:Object, catalog:{type:Object,default:()=>({})}})
const emit = defineEmits(['close','created'])
let visible=true
onScopeDispose(()=>{visible=false})
const draft = ref({...JSON.parse(JSON.stringify(props.job.config)),
  dataset_revision:props.job.dataset_revision || props.job.config.dataset_revision || 1})
const parametersPending=ref(false),modelPending=ref(false)
const advanced = ref(false), json = ref(''), error = ref(''), busy = ref(false)
const draftKey='reconfigure/'+props.job.id
const saved=readDraft(draftKey)
if(saved){draft.value=saved.config;advanced.value=saved.advanced;json.value=saved.json}
watch([draft,advanced,json],()=>writeDraft(draftKey,{config:draft.value,advanced:advanced.value,json:json.value}),{deep:true})
function cancel(){
  writeDraft(draftKey,null)
  emit('close')
}
const columns = ref([]), datasetError = ref('')
const dateGroup=computed(()=>columns.value.find(c=>c.name===draft.value.group)?.kind==='date')
const source = ref(null)
provide('fieldPickerDataset',source)
// 编辑完整配置时沿用最近一次可解析的绑定；输入普通参数时不重新加载数据版本或模型目录。
const jsonBinding = ref(null)
watch([advanced, json], ([opened, text]) => {
  if (!opened) { jsonBinding.value = null; return }
  let config
  try { config = parseParameterJson(text) } catch { return }
  if (!config || typeof config !== 'object') return
  const binding = {dataset_id: config.dataset_id, dataset_revision: config.dataset_revision, models: Array.isArray(config.models) ? config.models : []}
  if (JSON.stringify(binding) !== JSON.stringify(jsonBinding.value)) jsonBinding.value = binding
}, {immediate:true})
const binding = computed(() => jsonBinding.value || draft.value)
const configSchema = computed(() => taskConfigSchema(draft.value, columns.value, props.datasets, props.catalog, binding.value.models || []))
function replaceLabels(payload){
  if(['strategy','model','third_party'].includes(draft.value.kind))draft.value.features=featuresAfterTargetChange(draft.value,payload)
  for(const key of ['target','targets','target_order','overdue','dpds','overdue_operator','del_grey','label_mode','positive_label','positive_labels','evaluation_targets','primary_index','handle_missing_target'])delete draft.value[key]
  Object.assign(draft.value,JSON.parse(JSON.stringify(payload)))
}
const parameterContext=computed(()=>taskParameterContext(draft.value))
const compare=computed(()=>draft.value.model_mode==='compare'||!draft.value.workflow)
const retainedSettings=computed(()=>{
  const config=draft.value, items=[]
  if(config.test_dataset)items.push('独立测试样本')
  if(config.evaluation_datasets?.length)items.push(config.evaluation_datasets.length+' 份评估样本')
  if(config.psi_dataset)items.push('PSI 对照样本')
  if(config.tree_edits?.length)items.push(config.tree_edits.length+' 项手工节点调整')
  if(config.selected_rules?.length)items.push(config.selected_rules.length+' 条规则')
  const axes=config.features?.filter(name=>Object.values(config.axis_options?.[name]||{}).some(value=>value!=null))
  if(axes?.length)items.push(axes.length+' 个字段的单独分布设置（优先于默认设置）')
  return items.join('、')
})
const featureLimit=computed(()=>{
  const context=parameterContext.value
  if(context==='third_party')return undefined
  if(context==='single')return 1
  if(context==='pair')return 2
  if(context==='interaction')return 3
  const field=props.parameterCatalog.fields.features
  return draft.value.workflow?field.workflow_limit:field.limit
})
const groups=computed(()=>scopeOptions(props.parameterCatalog,parameterContext.value,draft.value))
const searchSchema=computed(()=>draft.value.kind==='model'?modelParametersSchema(draft.value.models||[],props.catalog):null)
const specs=computed(()=>taskParameterSpecs(props.parameterCatalog,draft.value,columns.value,searchSchema.value))
const settings=computed(()=>({...draft.value,search_spaces:JSON.stringify(draft.value.search_spaces??{})}))
function setOption(key,value){
  draft.value[key]=key==='search_spaces'?JSON.parse(value):value
}
const current = computed(() => props.datasets.find(d => d.id === draft.value.dataset_id))
watch([() => binding.value.dataset_id, () => binding.value.dataset_revision], async ([id,revision], _, onCleanup) => {
  let stale = false
  onCleanup(() => { stale = true })
  columns.value = []
  source.value = null
  datasetError.value = ''
  if (!id || (advanced.value && id !== props.job.dataset_id && !props.datasets.some(d => d.id === id))) return
  try {
    const data = await api('/datasets/' + encodeURIComponent(id) + (revision == null ? '' : '?revision=' + encodeURIComponent(revision)))
    if (!stale) {
      source.value=data;columns.value=data.columns
      if(!advanced.value&&draft.value.kind==='explore'&&!dateGroup.value)draft.value.group_time=null
    }
  } catch (e) { if (!stale) datasetError.value = e.message }
}, {immediate:true})
function selectDataset(id) {
  draft.value.dataset_id = id
  draft.value.dataset_revision = current.value?.revision || 1
}
function readConfig() {
  let value
  try { value = parseParameterJson(json.value) } catch (e) {
    if(e instanceof SyntaxError)throw Error('请检查 JSON 配置格式')
    throw e
  }
  if (value?.kind !== props.job.kind) throw Error('请保留原任务类型')
  for(const [key,label] of [['features','分析特征'],['models','模型'],['sample_rows','样本行号']]){
    if(key in value&&!Array.isArray(value[key]))throw Error(label+'需要使用数组')
  }
  return value
}
function formConfig(){
  const config=reconfiguredTask(draft.value)
  if(config.kind==='model'&&compare.value)config.model_params=selectedModelParameters(config.models||[],props.catalog,config.model_params)
  return config
}
function switchMode() {
  try {
    if (advanced.value) {
      const next=readConfig()
      if(next.kind==='model'&&!next.models)next.models=[...props.parameterCatalog.defaults.models]
      draft.value=next
    }else json.value = JSON.stringify(formConfig(), null, 2)
    advanced.value = !advanced.value
    error.value = ''
  } catch (e) { error.value = e.message }
}
async function submit() {
  if (busy.value||parametersPending.value||modelPending.value) return
  busy.value = true
  error.value = ''
  try {
    const config = advanced.value ? readConfig() : formConfig()
    if(!advanced.value&&config.kind==='model'&&!config.models?.length)throw Error(compare.value?'请选择对比模型':'请选择训练模型')
    if(!advanced.value&&config.kind==='third_party'&&!config.features?.length)throw Error('请选择分析特征')
    if(config.kind==='explore'&&config.workflow&&props.job.config.features?.length){
      if(!config.features?.length)throw Error('请选择探索字段')
      config.feature=config.features[0]
      config.other=null
    }
    const job = await api('/jobs', {method:'POST', body:JSON.stringify(config)})
    writeDraft(draftKey,null)
    if(visible)emit('created', job)
  } catch (e) { error.value = e.message } finally { busy.value = false }
}
</script>
<template>
  <el-dialog class="workspace-dialog" :model-value="true" title="重新配置并执行" width="min(720px, 94vw)" :show-close="!busy" :close-on-click-modal="false" :close-on-press-escape="!busy" @close="emit('close')">
    <div class="panel-heading"><span>{{taskName(job)}} · {{jobDatasetLabel(job)}}</span><el-button link type="primary" @click="switchMode">{{advanced?'返回常用参数':'编辑完整配置'}}</el-button></div>
    <CodeEditor v-if="advanced" v-model="json" label="完整任务配置" :schema="configSchema" binning-input
      :expression-context="job.kind==='ruleset' ? {fields:columns, embedded:true, ruleProperty:'selected_rules'} : undefined" :rows="8"/>
    <el-form @submit.prevent v-else label-position="top" class="form-grid reconfigure-form">
      <el-form-item label="主样本" required><el-select :model-value="draft.dataset_id" filterable @change="selectDataset">
        <el-option v-if="!current" :value="draft.dataset_id" :label="jobDatasetLabel(job)+'（原数据集）'"/>
        <el-option v-for="d in datasets" :key="d.id" :value="d.id" :label="datasetLabel(d)"/>
      </el-select></el-form-item>
      <el-form-item label="数据版本" required><el-input-number v-model="draft.dataset_revision" :min="1" :max="current?.revision" :step="1" step-strictly/></el-form-item>
      <small v-if="retainedSettings" class="full-width muted">已保留{{retainedSettings}}。可在「编辑完整配置」中修改。</small>
      <div v-if="source&&!['interaction','explain'].includes(job.kind)" class="full-width">
        <SavedTaskTargets :config="draft" :dataset="source" @apply="replaceLabels"/>
      </div>
      <div v-if="job.kind==='model'" class="full-width">
        <ModelSelection @pending="modelPending=$event" v-model:models="draft.models" v-model:parameters="draft.model_params" v-model:fit-parameters="draft.model_fit_params" :catalog="catalog" :compare="compare"/>
      </div>
      <template v-if="job.kind==='explore'&&draft.workflow&&job.config.features?.length">
        <el-form-item label="探索字段（按 X、Y、Z 顺序）" class="full-width"><FieldSelect v-model="draft.features" :fields="columns.filter(c=>c.name!==draft.group)" label="探索字段" multiple :limit="3"/></el-form-item>
        <el-form-item label="分组标签"><FieldSelect v-model="draft.group" :fields="columns.filter(c=>!draft.features?.includes(c.name)&&canGroup(c))" label="分组标签" clearable @change="draft.group_time=defaultGroupTime(columns,$event)"/></el-form-item>
        <el-form-item v-if="dateGroup" label="时间分组频率或格式"><ExploreGroupTime v-model="draft.group_time"/></el-form-item>
      </template>
      <template v-else-if="job.kind==='explore'">
        <el-form-item v-for="(label,key) in {feature:'探索字段',other:'散点对照字段'}" :key="key" :label="label"><FieldSelect v-model="draft[key]" :fields="columns" :label="label" clearable/></el-form-item>
      </template>
      <el-form-item v-else-if="!['ruleset','explain'].includes(job.kind)" label="分析特征" class="full-width"><FieldSelect v-model="draft.features" :fields="parameterContext==='binary'?columns.filter(c=>c.kind==='numeric'):columns" label="分析特征" multiple :limit="featureLimit"/></el-form-item>
      <small v-if="['strategy','model','third_party'].includes(job.kind)&&featureConsent(draft)" class="full-width muted" role="status">已手动勾选标签来源字段，请确认预测时可取得这些字段。</small>
      <el-form-item v-if="['explore','interaction'].includes(job.kind)&&!specs.length" label="分布格数"><el-input-number v-model="draft.bins" :min="2" :max="100" step-strictly/></el-form-item>
      <div v-if="specs.length||Object.keys(groups).length" class="full-width">
        <OptionalParameters @pending="parametersPending=$event" :context="parameterContext" title="分析参数" :specs="specs" :values="settings" :extensions="groups" v-model:overrides="draft.library_params" @change="setOption"/>
      </div>
      <el-form-item v-if="job.kind==='ruleset'" label="规则集名称"><el-input v-model="draft.rule_name" aria-label="规则集名称" maxlength="100"/></el-form-item>
      <el-form-item v-if="job.kind==='ruleset'" label="组合逻辑"><el-radio-group v-model="draft.rule_logic"><el-radio-button value="or">任一命中</el-radio-button><el-radio-button value="and">全部命中</el-radio-button></el-radio-group></el-form-item>
      <el-form-item v-if="job.kind==='explain'" label="样本行号（从 1 开始，最多 10 个）"><el-select :model-value="(draft.sample_rows||[]).map(n=>n+1)" multiple :multiple-limit="10" filterable allow-create default-first-option @update:model-value="v=>draft.sample_rows=v.map(n=>Number(n)-1)"/></el-form-item>
    </el-form>
    <el-alert v-if="error||(!advanced&&datasetError)" :title="error||datasetError" type="error" :closable="false"/>
    <template #footer><el-button :disabled="busy" @click="cancel">取消</el-button><el-button type="primary" :loading="busy" :disabled="parametersPending||modelPending" @click="submit">提交新任务</el-button></template>
    <WindowResizeHandle/>
  </el-dialog>
</template>
<style scoped>
.reconfigure-form{grid-template-columns:repeat(auto-fit,minmax(min(100%,270px),1fr))}
.reconfigure-form :deep(.form-grid:has(.training-model-picker)){grid-template-columns:minmax(0,1fr)}
</style>
