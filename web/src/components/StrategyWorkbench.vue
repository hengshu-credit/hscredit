<script setup>
import TreeEditList from './TreeEditList.vue'
import {beginTreeEdit,nodeEditDraft,restoreTreeRows,treeEditPayload,treeEditRow,treeRowNumbers} from '../tree-edits'
import CodeEditor from './CodeEditor.vue'
import FieldSelect from "./FieldSelect.vue"
import TargetConfig from './TargetConfig.vue'
import {useTargetConfig} from '../target-config'
import {datasetDraftKey,rememberForm,readDraft,treeFormForMode,writeDraft} from '../form-drafts'
import {computed,inject,ref,reactive,watch,onBeforeUnmount} from 'vue'
import {ElMessage,ElMessageBox} from 'element-plus'
import {api} from '../api'
import OptionalParameters from './OptionalParameters.vue'
import {workflowDefaults,workflowSpecs,running,useWorkflowOutput} from '../workflow-parameters'
import {scopeOptions} from '../parameter-overrides'
import TaskRunBar from './TaskRunBar.vue'
import WorkflowResults from './WorkflowResults.vue'
import StrategyPreview from './StrategyPreview.vue'
import {matchesStrategyJob} from '../strategy-preview'
import BatchResultPicker from './BatchResultPicker.vue'
import {submitDatasetRuns} from '../dataset-runs'
const props=defineProps({catalog:Object,dataset:Object,datasets:Array,runDatasets:{type:Array,required:true},samplePlan:{type:Object,required:true},referenceTab:String})
const loading=ref(false),error=ref(''),job=ref(null),selectedRules=ref([]),dragIndex=ref(null)
const emit=defineEmits(['sample-context','created','settled'])
const {output,stop,stopping}=useWorkflowOutput(job,api,message=>{error.value=message},record=>emit('settled',record))
const jobs=inject('platformJobs',ref([]))
const ruleKeys = new WeakMap()
function ruleKey(rule) {
  if (!ruleKeys.has(rule)) ruleKeys.set(rule, Symbol())
  return ruleKeys.get(rule)
}
const basketKey=datasetDraftKey(props.dataset,'selected-rules')
const savedRules=readDraft(basketKey)
if(savedRules)selectedRules.value=savedRules
else if((props.dataset.revision||1)===1){
  try{selectedRules.value=JSON.parse(localStorage.getItem('hscredit-selected-rules:'+props.dataset.id)||'[]')}catch{}
}
const savedMode = ref('single'), treeMode = ref('binary')
// 引用页签时临时渲染所选内容，保留用户上次编辑的策略模式。
const mode = computed({
  get:()=>props.referenceTab==='tree'?treeMode.value:props.referenceTab||savedMode.value,
  set:value=>{savedMode.value=value},
})
const section = computed({
  get: () => ['binary','multiway'].includes(mode.value) ? 'tree' : mode.value,
  set: value => { mode.value = value === 'tree' ? treeMode.value : value },
})
const parametersPending=ref(false)
const targetConfig=useTargetConfig(()=>props.dataset,()=>mode.value==='ruleset'?'report':'training',{page:true})
const drafts = reactive(Object.fromEntries(['single','pair','binary','multiway','ruleset'].map(key => [key, {
  form:{...workflowDefaults(props.catalog,key),features:[],library_params:{},rule_logic:props.catalog.defaults.rule_logic,rule_name:props.catalog.defaults.rule_name},
  rows:[], appliedRows:[], jobId:'',
}])))
const copyRows=rows=>rows.map(row=>({...row}))
const treeNodeOrder=props.catalog.tree_node_order||'native'
function parseEdits(rows,key,fields){
  return rows.map(row=>{
    try { return {payload:treeEditPayload(row,key,fields)} }
    catch(error){ return {error:error.message} }
  })
}
rememberForm(datasetDraftKey(props.dataset,'strategy'),
  () => ({mode:savedMode.value, treeMode:treeMode.value, treeNodeOrder, drafts, target:targetConfig.saved}),
  saved => {
    for (const key of Object.keys(drafts)) {
      const data = saved.drafts?.[key]
      if (!data) continue
      Object.assign(drafts[key].form, data.form)
      const legacy=key==='multiway'&&treeNodeOrder==='level'&&saved.treeNodeOrder!=='level'
      drafts[key].rows = restoreTreeRows(data.rows||[],legacy)
      if(data.appliedRows)drafts[key].appliedRows=restoreTreeRows(data.appliedRows,legacy)
      else if(data.rows?.length){
        // 旧版完整操作会自动应用，只有未填完的草稿需要留在编辑区。
        const fields=props.dataset.columns.filter(field=>drafts[key].form.features.includes(field.name))
        if(parseEdits(drafts[key].rows,key,fields).every(item=>!item.error))drafts[key].appliedRows=copyRows(drafts[key].rows)
      }
      drafts[key].jobId = data.jobId || ''
    }
    if (Object.hasOwn(drafts,saved.mode)) mode.value = saved.mode
    if (saved.treeMode === 'multiway') treeMode.value = 'multiway'
    targetConfig.restore(saved.target)
  })
const form = computed(() => drafts[mode.value].form)
const treeRows = computed(() => drafts[mode.value].rows)
const columns=computed(()=>props.dataset?.columns||[]),features=columns
const numericFields=computed(()=>new Set(columns.value.filter(c=>c.kind==='numeric').map(c=>c.name)))
const skippedFields=computed(()=>mode.value==='binary'?drafts.multiway.form.features.filter(name=>!numericFields.value.has(name)):[])
function changeTreeMode(value){
  if(value===mode.value)return
  drafts[value].form=treeFormForMode(drafts,props.catalog,value,numericFields.value)
  mode.value=value
}
const splitFields = computed(() => features.value.filter(field => form.value.features.includes(field.name)))
const draftEdits=computed(()=>parseEdits(treeRows.value,mode.value,splitFields.value))
const checkedEdits=computed(()=>parseEdits(drafts[mode.value].appliedRows,mode.value,splitFields.value))
const pendingEdits=computed(()=>JSON.stringify(treeRows.value)!==JSON.stringify(drafts[mode.value].appliedRows))
const previewPanel=ref(null)
const rowNumbers=computed(()=>treeRowNumbers(treeRows.value,drafts[mode.value].appliedRows,previewPanel.value?.editNodes))
const proposed=computed(()=>pendingEdits.value&&!draftEdits.value.some(item=>item.error)
  ?draftEdits.value.map(item=>item.payload):null)
const rowErrors=computed(()=>{
  const failure=pendingEdits.value&&!proposed.value?.length?null:previewPanel.value?.editFailure
  return draftEdits.value.map((item,index)=>item.error||(failure?.index===index?failure.message:''))
})
const treeEditor=computed(()=>({
  mode:mode.value,fields:splitFields.value,begin:beginNodeEdit,pending:pendingEdits.value,
  snapshotRows:()=>copyRows(drafts[mode.value].appliedRows),restore:restoreEdits,proposed:proposed.value,
}))
function restoreEdits(edits,rows){
  const draft=drafts[mode.value]
  draft.rows=rows?copyRows(rows):edits.map(treeEditRow)
  draft.appliedRows=copyRows(draft.rows)
}
function beginNodeEdit(edit){
  const draft=drafts[mode.value]
  const original=JSON.stringify(draft.rows)
  const rows=copyRows(draft.rows)
  if(beginTreeEdit(rows,draft.appliedRows,edit,previewPanel.value?.editNodes)===null)throw Error('已有未应用的手工调整。请先应用或放弃这些调整，以免节点编号变化。')
  rows[rows.length-1]=nodeEditDraft(rows.at(-1),mode.value)
  return {row:rows.at(-1),commit(){
    if(draft!==drafts[mode.value]||JSON.stringify(draft.rows)!==original)throw Error('调整列表已变化，请重新选择节点。')
    draft.rows=rows
    draft.appliedRows=copyRows(rows)
  }}
}
async function applyEdits(){
  if(rowErrors.value.some(Boolean))return
  const draft=drafts[mode.value],rows=copyRows(draft.rows)
  try{
    await ElMessageBox.confirm(rows.length?'确认按列表顺序应用分裂和剪枝操作？':'确认清空手工调整并恢复自动拟合的树？',
      '确认手工调整',{confirmButtonText:'确认应用',cancelButtonText:'返回修改'})
    if(draft!==drafts[mode.value])return
    const commit=()=>{
      if(draft!==drafts[mode.value]||JSON.stringify(draft.rows)!==JSON.stringify(rows))throw Error('调整列表已变化，请重新确认。')
      draft.appliedRows=rows
    }
    if(previewPanel.value)await previewPanel.value.applyList(draftEdits.value.map(item=>item.payload),commit)
    else commit()
  }catch(e){
    if(e!=='cancel'&&e!=='close'&&e.name!=='AbortError')ElMessage.error(e.message)
  }
}
function discardEdits(){
  drafts[mode.value].rows=copyRows(drafts[mode.value].appliedRows)
}
let request=0
watch(mode, value => {
  request++
  job.value=null
  loading.value=false
  error.value=''
  if (value === 'binary' || value === 'multiway') treeMode.value=value
  emit('sample-context',value==='ruleset'?'ruleset':'strategy')
  if (drafts[value].jobId) open({id:drafts[value].jobId},true)
}, {immediate:true})
watch(()=>targetConfig.sources.slice(),(names,old)=>{
  for (const draft of Object.values(drafts)) draft.form.features=draft.form.features.filter(c=>!names.includes(c)||old.includes(c))
},{flush:'sync'})
const specs=computed(()=>workflowSpecs(props.catalog,mode.value,columns.value))

watch(selectedRules,()=>writeDraft(basketKey,selectedRules.value),{deep:true})
const ready=computed(()=>props.dataset&&!targetConfig.error&&checkedEdits.value.every(row=>!row.error)&&(mode.value==='ruleset'?selectedRules.value.length:mode.value==='single'?form.value.features.length===1:mode.value==='pair'?form.value.features.length===2:form.value.features.length>0))
function config(){
  const ruleset=mode.value==='ruleset'
  return {
    ...form.value,...targetConfig.payload,...props.samplePlan.payload,workflow:true,
    kind:ruleset?'ruleset':'strategy',strategy_mode:ruleset?'single':mode.value,
    dataset_id:props.dataset.id,dataset_revision:props.dataset.revision||1,
    features:ruleset?[]:form.value.features,sample_key:form.value.sample_key||null,
    include_target_features:ruleset||form.value.features.some(c=>targetConfig.sources.includes(c)),
    tree_edits:checkedEdits.value.map(row=>row.payload),
    ...(mode.value==='multiway'&&treeNodeOrder==='level'?{tree_node_order:'level'}:{}),
    selected_rules:(ruleset?selectedRules.value:[]).map(({name,expression})=>({name,expression})),
  }
}
const analysis=computed(()=>mode.value!=='ruleset'&&ready.value?config():null)
const report=computed(()=>ready.value&&!props.samplePlan.error&&matchesStrategyJob(job.value,config(),props.runDatasets)?job.value:null)
const preview=computed(()=>{
  if(!analysis.value)return null
  // 评估样本的统计只在正式运行时计算。
  const {evaluation_datasets,...training}=analysis.value
  return training
})
async function run(){
  if(parametersPending.value||!ready.value||pendingEdits.value||props.samplePlan.error)return
  const current=++request
  const draft=drafts[mode.value]
  loading.value=true;error.value=''
  try{
    const submitted=await submitDatasetRuns(api,config(),props.runDatasets)
    for(const job of submitted)emit('created',job)
    const [created]=submitted
    if(current===request){job.value=created;draft.jobId=created.id}
    else if(draft!==drafts[mode.value])draft.jobId=created.id
  }catch(e){if(current===request)error.value=e.message}finally{if(current===request)loading.value=false}
}
async function open(row,restore=false){
  const token=++request
  loading.value=false
  error.value=''
  try{
    let record=running(row)&&row.config?{...row}:await api('/jobs/'+row.id)
    // 旧草稿可能指向没有网格明细的报告，只在同配置、同版本已有完整结果时恢复新版。
    if(restore&&token===request&&record.status==='成功'&&record.result?.strategy_mode==='pair'&&!record.batch_id&&!Object.keys(record.result.tables||{}).some(k=>k.endsWith(' / 2D分箱明细表'))){
      const newer=jobs.value.find(j=>j.kind==='strategy'&&j.status==='成功'&&!j.batch_id&&j.created_at>record.created_at
        &&j.dataset_id===record.dataset_id&&matchesStrategyJob(j,record.config,[props.dataset]))
      if(newer){
        const latest=await api('/jobs/'+newer.id)
        if(Object.keys(latest.result?.tables||{}).some(k=>k.endsWith(' / 2D分箱明细表')))record=latest
      }
    }
    if(token===request){job.value=record;drafts[mode.value].jobId=record.id}
  }catch(e){if(token===request)error.value=e.message}
}
function addRules(rules){for(const item of rules){let name=item.name,index=2;while(selectedRules.value.some(r=>r.name===name))name=`${item.name} ${index++}`;selectedRules.value.push({name,expression:item.expression})}ElMessage.success('已加入规则集，可在规则集评估页命名、排序与评估')}
function move(from,to){if(from===null||from===to||to<0||to>=selectedRules.value.length)return;const list=[...selectedRules.value];list.splice(to,0,list.splice(from,1)[0]);selectedRules.value=list;dragIndex.value=null}
onBeforeUnmount(()=>{request++})
</script>
<template>
  <section class="panel config-panel"><el-tabs v-model="section"><el-tab-pane label="单变量规则挖掘" name="single"/><el-tab-pane label="双变量规则挖掘" name="pair"/><el-tab-pane label="多变量规则挖掘" name="tree"/><el-tab-pane :label="`规则集评估（${selectedRules.length}）`" name="ruleset"/></el-tabs>
    <el-alert v-if="error" :title="error" type="error" :closable="false"/>
    <el-form @submit.prevent label-position="top"><TargetConfig :config="targetConfig" :dataset="dataset" :training="mode!=='ruleset'"/><div class="form-grid">
      <el-form-item v-if="section==='tree'" label="树类型" required><el-select :model-value="mode" :disabled="parametersPending" @update:model-value="changeTreeMode"><el-option value="binary" label="手工二叉树"/><el-option value="multiway" label="手工多叉树"/></el-select></el-form-item>
      <el-form-item v-if="mode!=='ruleset'" label="分析字段" required>
        <FieldSelect v-model="form.features" :fields="features.filter(c=>mode!=='binary'||numericFields.has(c.name))" multiple :limit="mode==='single'?1:mode==='pair'?2:undefined" label="分析字段" :placeholder="mode==='single'?'选择 1 个字段':mode==='pair'?'选择 2 个字段':'选择一个或多个字段'"/>
        <small v-if="skippedFields.length" class="muted" role="status" :title="skippedFields.join('、')">二叉树仅使用数值字段。切回多叉树将恢复 {{skippedFields.length}} 个非数值字段。</small>
      </el-form-item>
    </div><OptionalParameters :context="mode" @pending="parametersPending=$event" :key="mode" :specs="specs" :values="form" :extensions="scopeOptions(catalog,mode)" v-model:overrides="form.library_params" @change="(key,value)=>form[key]=value"/>
</el-form>
    <TreeEditList v-if="section==='tree'" :model-value="treeRows" :mode="mode" :fields="splitFields" :errors="rowErrors" :checking="previewPanel?.checking"
      :pending="pendingEdits" :numbers="rowNumbers" @apply="applyEdits" @discard="discardEdits"/>
    <section v-if="mode==='ruleset'"><div class="form-grid"><label>规则集名称<el-input v-model="form.rule_name"/></label><label>组合逻辑<el-select v-model="form.rule_logic"><el-option label="任一命中（或）" value="or"/><el-option label="全部命中（且）" value="and"/></el-select></label></div><p class="muted">拖拽行调整顺序，也可使用上移／下移。调整后重新评估累积命中与增量效果。</p><div v-for="(rule,i) in selectedRules" :key="ruleKey(rule)" class="rule-row" draggable="true" @dragstart="dragIndex=i" @dragover.prevent @drop.prevent="move(dragIndex,i)"><span>{{i+1}}</span><el-input v-model="rule.name" aria-label="规则命名"/><CodeEditor v-model="rule.expression" :expression-context="{fields:features}" label="规则表达式" language="expression" :rows="1"/><el-button :disabled="i===0" @click="move(i,i-1)">上移</el-button><el-button :disabled="i===selectedRules.length-1" @click="move(i,i+1)">下移</el-button><el-button @click="selectedRules.splice(i,1)">移除</el-button></div><el-button @click="selectedRules.push({name:'手写规则 '+(selectedRules.length+1),expression:''})">添加手写规则</el-button></section>
  </section>
  <StrategyPreview v-if="preview" ref="previewPanel" :config="preview" :primary="targetConfig.primary" :legacy="!catalog?.strategy_preview" :tree-editor="treeEditor"/>
  <TaskRunBar>
    <template #summary>
      <span v-if="mode==='ruleset'">已选 {{selectedRules.length}} 条规则</span>
      <span v-else-if="pendingEdits">请先应用或放弃树节点调整。</span>
      <span v-else>{{mode==='pair'&&form.features.length===1?'再选择一个字段即可预览二维分箱。':'选好字段后自动预览拟合样本，点击「生成分析」获取完整报告和候选规则。'}}</span>
    </template>
    <el-button v-if="running(job)" :loading="stopping" @click="stop">{{report?'停止任务':'停止上次任务'}}</el-button>
    <el-button :disabled="parametersPending||!ready||pendingEdits||!!samplePlan.error" :loading="loading" type="primary" @click="run">{{mode==='ruleset'?'评估规则集并生成置换报告':'生成分析'}}</el-button>
  </TaskRunBar>
  <el-alert v-if="job&&!report" title="配置已变更，原结果可在任务管理查看。请重新运行以生成当前结果。" type="info" :closable="false"/>
  <BatchResultPicker :job="job" @select="open"/>
  <WorkflowResults :job="report" v-bind="output" :selectable="mode!=='ruleset'" @select="addRules"/>
</template>
<style scoped>
.rule-row{display:grid;grid-template-columns:auto minmax(120px,18%) minmax(0,1fr) repeat(3,auto);gap:8px;align-items:start;margin:10px 0;padding:10px;border:1px solid var(--border);background:var(--surface)}
.rule-row>span{line-height:var(--control-height);color:var(--muted)}.rule-row>.el-button{margin:0}
.form-grid label{display:grid;gap:8px}.workflow-results{margin-top:16px}
@media(max-width:900px){.rule-row{grid-template-columns:auto auto auto minmax(0,1fr)}.rule-row .el-input{grid-column:2/-1}.rule-row .code-editor{grid-column:1/-1}}
</style>
