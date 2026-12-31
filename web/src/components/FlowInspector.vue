<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {useFieldLabels} from '../use-field-labels'
import {computed,provide,ref,watch} from 'vue'
import {ArrowDown,RefreshLeft,Search} from '@element-plus/icons-vue'
import FlowTreeEdits from './FlowTreeEdits.vue'
import FieldSelect from './FieldSelect.vue'
import FlowFieldSelect from './FlowFieldSelect.vue'
import FieldSelectFrame from './FieldSelectFrame.vue'
import CodeEditor from './CodeEditor.vue'
import OptionalParameters from './OptionalParameters.vue'
import FlowSelectorOptions from './FlowSelectorOptions.vue'
import FlowSearchSpace from './FlowSearchSpace.vue'
import FlowObjectEditor from './FlowObjectEditor.vue'
import FlowLabelDefinition from './FlowLabelDefinition.vue'
import {modelParameterSpecs} from '../model-options'
import {parseParameterJson} from '../parameter-overrides'
import {optionLabels,inputPorts,outputPorts,selectorInputType,labelTask} from '../flow-graph'
import {inspectorSchema,inspectorSections,requiredField,emptyField,parameterHint,quickSettings} from '../flow-inspector'
import {windowMessageBox} from '../window-message-box'
import SplitCondition from './SplitCondition.vue'
import {emptyCondition} from '../split-tree'
const {datasetLabel}=useDatasetLabels()
const props=defineProps({node:Object,catalog:Object,graph:Object,dataset:Object,models:Object,snapshots:Map,datasets:Array,preview:Boolean})
const {fieldLabel:columnLabel}=useFieldLabels(undefined,()=>props.dataset)
provide('fieldPickerDataset',computed(()=>props.dataset))
const emit=defineEmits(['update','inputs','rule-inputs','save-custom'])
const pythonTypes={frame:'pandas.DataFrame',samples:'Samples',pipeline:'Samples',rules:'Rules',artifact:'Artifact（分类）',regression_artifact:'Artifact（回归）',report:'dict[str, list[dict]]',tuning:'dict'}
const spec=computed(()=>props.catalog[props.node.op])
const params=computed(()=>['configure_search','graph_search'].includes(props.node.op)?{...spec.value.defaults,...props.node.params}:props.node.params)
const schema=computed(()=>inspectorSchema(spec.value,props.catalog))
const inputs=computed(()=>inputPorts(props.node,props.catalog,props.graph))
const connections=computed(()=>props.graph.edges.filter(edge=>edge.target===props.node.id).length)
const family=computed(()=>spec.value.family||props.node.op)
const splitMethod=computed(()=>spec.value.fixed?.method||params.value.method)
const joinMode=ref(params.value.left_on?.length||params.value.right_on?.length?'separate':'shared')
watch(params,p=>{
  if(p.on?.length)joinMode.value='shared'
  else if(p.left_on?.length||p.right_on?.length)joinMode.value='separate'
})
const joinFields=computed(()=>{
  const {left=[],right=[]}=props.dataset.joinInputs||{}
  const names=new Set(right.map(c=>c.name))
  return {on:left.filter(c=>names.has(c.name)),left_on:left,right_on:right}
})
const joinLabels={inner:'inner · 匹配行',left:'left · 保留左表',right:'right · 保留右表',outer:'outer · 保留两表'}
const graphSplitLabels={auto:'按任务选择',inductive:'归纳 · 独立图',transductive:'直推 · 同图留出'}
function parent(id){
  const edge=props.graph.edges.find(item=>item.target===id && (item.target_port||'in')==='in')
  return props.graph.nodes.find(item=>item.id===edge?.source)
}
const graphLearner=computed(()=>props.node.op==='graph_report'?parent(props.node.id):props.node)
const graphSource=computed(()=>{
  if(props.node.op==='split_graph')return parent(props.node.id)
  if(props.catalog[graphLearner.value?.op]?.output==='graph_model')return parent(parent(graphLearner.value.id)?.id)
  return null
})
const temporal=computed(()=>graphSource.value?.op==='temporal_graph'?graphSource.value.params:null)
const temporalRegression=computed(()=>temporal.value&&(labelTask(graphSource.value,props.graph)||temporal.value.objective)==='regression')
const graphAsset=computed(()=>{
  const binding=graphSource.value?.params
  if(!binding?.dataset_id)return null
  return props.snapshots?.get(binding.dataset_id+'/'+binding.revision)
    || props.datasets?.find(item=>item.id===binding.dataset_id && item.revision===binding.revision)
})
const graphMismatch=computed(()=>{
  const input=spec.value.graph_input,meta=graphAsset.value?.graph
  if(temporal.value&&input)return props.node.op!=='GCN'
  return input && meta && (input.graph_type!==meta.graph_type || !input.tasks.includes(meta.task))
})
const graphTargetFields=computed(()=>{
  const p=temporal.value
  const names=p?['目标时间',...(p.cutoff_col?['回溯时间']:[]),...(p.user_col?['用户标识']:[]),...(p.report_fields||[])]
    :graphAsset.value?.graph?.target_fields||[]
  return names.map(name=>({name}))
})
function fieldChoices(key,field){
  if(temporal.value&&key==='learner')return ['GCN']
  if(temporal.value&&key==='mode')return ['auto','transductive']
  if(temporalRegression.value&&key==='method')return ['quantile']
  if(key!=='learner' || !field.compatible)return field.enum
  const meta=graphAsset.value?.graph
  return field.compatible[meta?.graph_type]?.[meta?.task] || field.enum
}
function enumLabel(key,value){
  if(key==='objective')return value==='regression'?'回归':'分类'
  if(props.node.op==='graph_search'&&key==='metric'&&value==='auto')return '自动（分类对数损失 / 回归 RMSE）'
  if(temporal.value&&key==='mode')return value==='auto'?'自动 · 按时间留出':value==='transductive'?'直推 · 按时间留出':graphSplitLabels[value]
  if(props.node?.op==='split_graph' && key==='mode')return graphSplitLabels[value] || value
  if(props.node?.op==='graph_report' && key==='feature_view')return {auto:'按任务选择',embedding:'预测头输入表示'}[value] || value
  if(key==='metric_direction')return {maximize:'最大化',minimize:'最小化'}[value] || value
  if(key==='freq')return {D:'按日',W:'按周',M:'按月',Q:'按季'}[value] || value
  if(key==='method'&&methodLabels[value])return methodLabels[value]
  return (key==='how'?joinLabels[value]:optionLabels[value]) || value
}
const methodLabels={chi:'卡方合并',best_ks:'最佳 KS',best_iv:'最佳 IV',mdlp:'最小描述长度（MDLP）',or_tools:'运筹优化（OR-Tools）',
  cp_sat:'约束求解（CP-SAT）',cart:'CART 决策树',kmeans:'K 均值聚类',monotonic:'单调分箱',genetic:'遗传算法',
  smooth:'平滑分箱',kernel_density:'核密度估计',best_lift:'最佳 LIFT',target_bad_rate:'目标坏样本率',
  platt:'Platt 校准',isotonic:'保序回归',beta:'Beta 校准',histogram:'直方图校准'}

const suffixes=computed(()=>params.value.suffixes||['_x','_y'])
function setJoinMode(mode){
  joinMode.value=mode
  emit('update',{...params.value,on:[],left_on:[],right_on:[]})
}
const upstream=slot=>props.graph.edges.filter(e=>e.target===props.node.id&&(e.target_port||'in')===slot).sort((a,b)=>(a.input_order||0)-(b.input_order||0)).map(e=>JSON.stringify([e.source,e.source_port||'out']))
const candidates=computed(()=>props.graph.nodes.filter(n=>n.id!==props.node.id).flatMap(n=>{
  const name=n.title||datasetLabel(props.snapshots?.get(n.params.dataset_id+'/'+n.params.revision))||props.catalog[n.op].label
  return outputPorts(n,props.catalog,props.graph).filter(p=>spec.value.inputs.includes(p.type)).map(p=>({
    type:p.type,key:JSON.stringify([n.id,p.id]),label:[name,p.label,n.id.slice(0,8)].filter(Boolean).join(' · ')}))
}))
const pairedSelector=computed(()=>!!spec.value.selector_options&&['pipeline','samples'].includes(selectorInputType(props.node,props.catalog,props.graph)))
const columns=computed(()=>props.dataset.columns||[])
const primaryLabel=computed(()=>columns.value.find(c=>c.primaryLabel)?.name||columns.value.find(c=>c.labelField)?.name)
const featureFields=computed(()=>{
  const p=params.value
  if(props.node.op==='graph_report'&&temporal.value){
    if(!temporal.value.user_col&&p.feature_view!=='embedding')return (temporal.value.features||[]).map(name=>({name}))
    // 隐藏层宽度可能由搜索选定，预测头变量可直接输入，留空时自动分析全部。
    return []
  }
  const excluded=props.node.op==='temporal_graph'?[p.target,p.time_col,p.user_col,p.cutoff_col]:[p.target]
  return columns.value.filter(c=>!excluded.includes(c.name)&&!c.labelField&&!c.labelSource&&!c.reportOnly)
})
function bindCustomSnapshot(id){
  const d=props.datasets.find(item=>item.id===id)
  emit('update',{...params.value,dataset_id:d?.id||'',revision:d?.revision||1})
}
const json=ref(typeof props.node.params.params==='string'?props.node.params.params:JSON.stringify(props.node.params.params||{},null,2))
watch(()=>props.node.params.params,v=>{
  try{if(JSON.stringify(parseParameterJson(json.value))===JSON.stringify(v))return}catch{}
  json.value=typeof v==='string'?v:JSON.stringify(v||{},null,2)
})
const modelInfo=computed(()=>spec.value.model_info||props.models?.[spec.value.fixed?.model||params.value.model])
const fitSpecs=computed(()=>Object.fromEntries(Object.entries(modelInfo.value?.fit_params||{}).map(([k,s])=>[
  k,['sample_weight','base_margin','init_score','baseline'].includes(k)?{...s,description:'有效训练分区中的数值字段名，或与有效训练行数等长的数组。搜索时按折同步切分。'}:s
])))
const searchTargets=computed(()=>props.graph.edges.filter(e=>e.source===props.node.id&&e.target_port==='tuning').map(e=>{
  const n=props.graph.nodes.find(n=>n.id===e.target),s=props.catalog[n?.op]
  return s?.model_info||props.models?.[s?.fixed?.model||n?.params.model]
}).filter(Boolean))
const modelSpecs=computed(()=>modelParameterSpecs(modelInfo.value))
const modelValues=computed(()=>typeof params.value.params==='object'?params.value.params:{})
const modelExtras=computed(()=>({model:Object.fromEntries(Object.entries(modelValues.value).filter(([k])=>!Object.hasOwn(modelInfo.value?.params||{},k)))}))
const commonFields=computed(()=>quickSettings(spec.value,modelSpecs.value))
const invalidJson=computed(()=>typeof params.value.params==='string')
function changeSetting(group,field,value){
  if(group==='params'&&invalidJson.value)return
  const next={...params.value[group]}
  if((value==null&&!field.jsonValue) || value===field.default){
    const defaults=spec.value.defaults[group]||{}
    if(Object.hasOwn(defaults,field.key))next[field.key]=defaults[field.key]
    else delete next[field.key]
  }
  else next[field.key]=value
  if(group==='params')json.value=JSON.stringify(next,null,2)
  change(group,next)
}
function settingValue(group,field){
  const values=params.value[group]
  return values&&Object.hasOwn(values,field.key)?values[field.key]:field.default
}
function applyModel(values,extra){
  const overrides=Object.fromEntries(Object.entries(values).filter(([k,v])=>JSON.stringify(modelInfo.value.params[k])!==JSON.stringify(v)))
  Object.assign(overrides,extra.model)
  json.value=JSON.stringify(overrides,null,2)
  change('params',overrides)
}
function change(key,value){
  const next={...params.value,[key]:value}
  if(props.node.op==='temporal_graph'&&['time_col','target','user_col','cutoff_col'].includes(key)){
    next.features=(next.features||[]).filter(name=>name!==value)
  }
  if(props.node.op==='graph_report'&&key==='feature_view')next.features=null
  if(props.node.op==='graph_search'&&key==='search_method'&&value==='grid')next.n_trials=null
  if(props.node.op==='field_set'&&['date','group','amount','report_fields'].includes(key)){
    const roles=[next.date,...[next.group||[]].flat(),next.amount]
    next.train_roles=(next.train_roles||[]).filter(c=>roles.includes(c)&&!next.report_fields?.includes(c))
  }
  if(props.node.op==='configure_search'&&key==='metric'&&value!==params.value.metric)next.metric_params={}
  if(key==='sampler'&&value!==params.value.sampler)next.sampler_kwargs={}
  if(key==='model'){next.params={};json.value='{}'}
  emit('update',next)
}
function changeJson(text){
  json.value=text
  try{const obj=parseParameterJson(text);change('params',obj&&typeof obj==='object'&&!Array.isArray(obj)?obj:text)}
  catch{change('params',text)}
}
function show(key){
  if(key==='train_roles')return false
  if(props.node.op==='temporal_graph'){
    if(primaryLabel.value&&!params.value.target&&['objective','target'].includes(key))return false
    return true
  }
  if(temporalRegression.value&&key==='report_class'&&params.value.report_class==null)return false
  if(['target','positive_label'].includes(key))return false
  if(props.node.op==='label_definition')return false
  if(props.node.op==='define_labels')return false
  if(props.node.op==='graph_search'&&key==='n_trials')return params.value.search_method==='optuna'
  if(props.node.op==='configure_search'){
    if(key==='validation_fraction')return params.value.cv===null
    if(key==='metric_code'||key==='metric_direction')return params.value.metric==='custom'
    if(key==='metric_params')return !!spec.value.search_choices?.metric_parameters[params.value.metric]
    if(key==='hub_package'||key==='hub_class')return params.value.sampler==='hub'
  }
  if(key==='fit_params')return Object.keys(modelInfo.value?.fit_params||{}).length>0
  if(key==='pretrain_params')return Object.keys(spec.value.pretrain_options||{}).length>0
  if(key==='features'&&params.value.all_features)return false
  if(pairedSelector.value&&['target','features'].includes(key))return false
  if(props.node.op==='merge_frames'){
    if(key==='on')return joinMode.value==='shared'
    if(key==='left_on'||key==='right_on')return joinMode.value==='separate'
  }
  if((spec.value.family||props.node.op)==='split_dataset'){
    const method=splitMethod.value
    if(key==='seed')return ['random','stratified','group'].includes(method)
    if(key==='stratify')return ['random','stratified'].includes(method)
    if(key==='time_col'||key==='gap')return ['time','oot'].includes(method)
    if(key==='group_col')return method==='group'
    if(key==='time_mode')return method==='time'
    if(key==='cutoffs')return method==='time'&&params.value.time_mode==='cutoff'
    if(key.startsWith('oot_'))return method==='oot'
  }
  if(['time_col','cutoff'].includes(key))return params.value.method==='oot'
  if(props.node.op==='split_samples'&&['test_ratio','seed'].includes(key))return params.value.method==='random'
  return true
}
const query=ref(''),expanded=ref(false)
const filter=computed(()=>query.value.trim().toLowerCase())
const fieldKeys=computed(()=>spec.value.custom?[]:Object.keys(schema.value).filter(show))
const noFields=computed(()=>!fieldKeys.value.length&&!spec.value.custom&&!['label_definition','define_labels'].includes(props.node.op))
const sections=computed(()=>inspectorSections(family.value,fieldKeys.value).map(section=>{
  const fields=section.keys.map(key=>{
    const field=schema.value[key],value=params.value[key],initial=spec.value.defaults[key]
    const required=requiredField(key,props.node.op,field,params.value,splitMethod.value)
    const changed=value!==undefined&&JSON.stringify(value)!==JSON.stringify(initial)
    const hint=parameterHint(key,family.value,params.value,splitMethod.value)||field.description
    const settings=['params','options'].includes(key)?commonFields.value.flatMap(item=>[item.key,item.label]):[]
    const visible=[section.title,key,field.title,...settings].join(' ').toLowerCase().includes(filter.value)
    return {key,field,required,missing:required&&emptyField(value),changed,hint,visible}
  })
  return {...section,fields,visible:fields.some(f=>f.visible),changes:fields.filter(f=>f.changed).length}
}))
const searchable=computed(()=>fieldKeys.value.length>=6||!!query.value)
const noResults=computed(()=>filter.value&&!sections.value.some(s=>s.visible))
function summary(key){
  const value=params.value[key]
  if(Array.isArray(value))return value.length?(key==='parts'?value.length+' 个分区':'已选 '+value.length+' 项'):''
  if(typeof value==='boolean')return value?'已开启':'已关闭'
  if(['params','options','fit_params','pretrain_params'].includes(key)&&value&&typeof value==='object'){
    const initial=spec.value.defaults[key]||{}
    const count=Object.keys(value).filter(name=>JSON.stringify(value[name])!==JSON.stringify(initial[name])).length
    return count?'已调整 '+count+' 项':'使用默认值'
  }
  return ''
}
function defaultLabel(key){
  const value=spec.value.defaults[key]
  if(typeof value==='boolean')return value?'开启':'关闭'
  if(value===null||value==='')return '留空'
  return enumLabel(key,value)
}
function canReset(key){
  const initial=spec.value.defaults[key]
  return (initial===null||['boolean','number','string'].includes(typeof initial))&&
    !['model','metric','sampler','expression','metric_code','method','mode','time_mode','search_method','feature_view','learner','cv'].includes(key)
}
function partChange(index,key,value){
  change('parts',params.value.parts.map((p,i)=>i===index?{...p,[key]:value}:p))
}
function repartition(parts){
  const share=Math.floor(100/parts.length)
  const next={...params.value,parts:parts.map((p,i)=>({...p,ratio:(share+(i===0?100-share*parts.length:0))/100}))}
  if(params.value.cutoffs)next.cutoffs=parts.slice(1).map(p=>{
    const prior=params.value.parts.findIndex(old=>old.id===p.id)
    return params.value.cutoffs[prior-1]||''
  })
  emit('update',next)
}
function addPart(){
  const parts=params.value.parts
  let number=parts.length+1
  while(parts.some(p=>p.name==='数据集 '+number))number++
  repartition([...parts,{id:'p_'+crypto.randomUUID(),name:'数据集 '+number}])
}
async function removePart(i){
  const part=params.value.parts[i]
  if(props.graph.edges.some(e=>e.source===props.node.id&&e.source_port===part.id)){
    try{await windowMessageBox.confirm('移除「'+part.name+'」及其输出连线？','移除分区',{confirmButtonText:'移除',cancelButtonText:'取消'})}catch{return}
  }
  repartition(params.value.parts.filter(p=>p.id!==part.id))
}
function setBoundary(i,v){
  const values=params.value.parts.slice(1).map((_,j)=>j===i?v:(params.value.cutoffs[j]||''))
  change('cutoffs',values)
}
const conditionDraft=ref(null), conditionId=ref('')
function editCondition(part){
  conditionId.value=part.id
  conditionDraft.value=JSON.parse(JSON.stringify(part.condition||emptyCondition()))
}
function applyCondition(){
  const i=params.value.parts.findIndex(p=>p.id===conditionId.value)
  if(i>=0)partChange(i,'condition',JSON.parse(JSON.stringify(conditionDraft.value)))
  conditionDraft.value=null
}
</script>
<template>
  <div class="flow-inspector">
    <details v-if="!preview&&inputs.length" :key="node.id" class="flow-inputs" :open="noFields">
    <summary>输入连线 <span>{{connections?'已连接 '+connections+' 条':'选择上游节点'}}</span></summary>
    <div v-for="slot in inputs" :key="slot.id" class="flow-param"><label :title="slot.binding">{{slot.label}}{{slot.multiple?'（可多接）':''}}</label>
      <el-select :model-value="slot.multiple?upstream(slot.id):upstream(slot.id)[0]" :multiple="!!slot.multiple" :placeholder="slot.multiple?'可连接多个上游输出':'选择上游输出'" clearable filterable :aria-label="slot.label"
        no-data-text="画布中暂无匹配的上游输出"
        @update:model-value="v=>emit('inputs',Array.isArray(v)?v:v?[v]:[],slot.id)">
        <el-option v-for="choice in candidates.filter(c=>!slot.types||slot.types.includes(c.type))" :key="choice.key" :value="choice.key" :label="choice.label"/>
      </el-select>
    </div>
    </details>
    <p v-if="noFields" class="muted">{{spec.guide?.usage||'此节点沿用上游配置，无需填写参数。'}}</p>
    <div v-if="node.op==='combine_rules'&&!spec.input_ports?.some(p=>p.multiple)" class="rule-input-controls">
      <el-button size="small" :disabled="node.rule_inputs>=160" @click="emit('rule-inputs',(node.rule_inputs||1)+1)">添加规则输入</el-button>
      <el-button size="small" :disabled="!(node.rule_inputs>1)||upstream('group_'+node.rule_inputs).length>0" @click="emit('rule-inputs',node.rule_inputs-1)">移除末项</el-button>
    </div>
    <p v-if="pairedSelector" class="muted">沿用上游目标和候选字段，仅在训练集拟合，对评估集复用筛选结果。</p>
    <el-alert v-if="graphMismatch" type="warning" :closable="false" :title="spec.label+' 与上游图任务不匹配'" :description="temporal?'请连接 GCN 以使用时间边权。':spec.guide.usage"/>
    <p v-if="node.op==='temporal_graph'&&primaryLabel&&!params.target" class="muted">沿用上游{{labelTask(node,graph)==='regression'?'回归':'分类'}}目标 · {{columnLabel(primaryLabel)}}</p>
    <p v-if="node.op==='split_graph'&&temporal" class="muted">按目标放款时间依次划分训练、验证和测试集。同一时点整体划入同一分区。</p>
    <p v-if="node.op==='graph_report'&&temporal" class="muted">附带报告字段可在「表格转时序图」中选择。开启样本记录会保存逐目标预测明细。</p>
    <section v-if="spec.custom" class="custom-function">
      <div v-if="node.op==='custom_source'" class="flow-param"><label>输入快照</label>
        <el-select :model-value="params.dataset_id" filterable aria-label="自定义取数输入快照" @change="bindCustomSnapshot">
          <el-option v-for="d in datasets" :key="d.id" :label="datasetLabel(d)+' · v'+(d.revision||1)" :value="d.id"/>
        </el-select></div>
      <p>{{spec.wiring}}</p>
      <details><summary>函数输入与返回值</summary>
      <dl>
        <dt>输入</dt><dd v-if="node.op==='custom_tuning'">无需输入</dd><dd v-else-if="!spec.input_ports.length"><code>frame</code> · pandas.DataFrame（当前数据集快照）</dd>
        <dd v-for="p in spec.input_ports" :key="p.id"><code>{{p.binding}}</code> · {{[...new Set(p.types.map(t=>pythonTypes[t]))].join(' 或 ')}}</dd>
        <dt>返回值</dt><dd v-for="p in spec.output_ports" :key="p.id"><template v-if="p.binding!=='返回值'"><code>{{p.binding}}</code> · </template>{{pythonTypes[p.type]}}</dd>
      </dl></details>
      <div v-if="schema.output_columns" class="flow-param"><label>输出字段（留空沿用输入字段）</label>
        <FieldSelectFrame label="自定义输出字段" multiple>
          <FlowFieldSelect :columns="columns" :model-value="params.output_columns" multiple aria-label="自定义输出字段"
            placeholder="字段有变化时，填入全部输出字段" @update:model-value="v=>change('output_columns',v)"/>
        </FieldSelectFrame></div>
    </section>
    <p v-if="['label_definition','define_labels'].includes(node.op)" class="muted">分类可选二元标签、字典或逾期口径。回归请选择连续目标列。</p>
    <FlowLabelDefinition :columns="columns" v-if="node.op==='label_definition'" :model-value="params" @update:model-value="v=>emit('update',v)"/>
    <p v-if="(spec.selector_options||['train_model','train_regression','calibrate_model'].includes(spec.family))&&primaryLabel" class="muted">上游主标签 · {{columnLabel(primaryLabel)}}</p>
    <FlowLabelDefinition v-if="node.op==='define_labels'" :columns="columns" :model-value="params"
      @update:model-value="v=>emit('update',{...v,label_mode:v.label_mode==='dict'?'target':v.label_mode})"/>
    <p v-if="node.op==='field_set'" class="muted">标签来源默认不入模。报告字段可用于时间、分组和金额分析。</p>
    <div v-if="node.op==='merge_frames'" class="flow-param">
      <label>关联键配置</label>
      <el-radio-group :model-value="joinMode" size="small" aria-label="关联键配置" @change="setJoinMode">
        <el-radio-button value="shared">同名键</el-radio-button><el-radio-button value="separate">左右分别选键</el-radio-button>
      </el-radio-group>
    </div>
    <el-input v-if="searchable" v-model="query" class="parameter-search" :prefix-icon="Search" clearable
      aria-label="查找节点参数" placeholder="查找设置或参数名" @keydown.esc.stop="query=''"/>
    <p v-if="noResults" class="muted" role="status">没有匹配的设置。<el-button link type="primary" @click="query=''">显示全部</el-button></p>
    <section v-for="section in sections" v-show="section.visible" :key="section.title" class="parameter-section">
      <button v-if="section.advanced&&!filter" class="advanced-toggle" type="button" :aria-expanded="expanded" @click="expanded=!expanded">
        {{section.title}}<span>{{section.changes?'已调整 '+section.changes+' 项':section.fields.length+' 项'}}</span>
        <el-icon><ArrowDown/></el-icon>
      </button>
      <h4 v-else-if="sections.length>1||section.title!=='常用设置'">{{section.title}}</h4>
      <div v-show="!section.advanced||expanded||filter" class="parameter-list">
    <div v-for="{field,key,required,missing,changed,hint,visible} in section.fields" v-show="visible" :key="key"
      class="flow-param" :class="{'switch-param':field.type==='boolean'}">
      <div class="field-heading">
        <label :title="[key,field.description].filter(Boolean).join(' · ')">{{field.title}}<small v-if="required" :class="{'required-empty':missing}">{{missing?'待填写':'必填'}}</small></label>
        <el-button v-if="changed&&canReset(key)" type="primary" link :icon="RefreshLeft" :aria-label="'恢复'+field.title+'默认值'"
          :title="'默认值 · '+defaultLabel(key)" @click="change(key,spec.defaults[key])">恢复默认</el-button>
        <small v-else-if="changed||summary(key)" :class="{'is-changed':changed}">{{summary(key)||'已调整'}}</small>
      </div>
      <template v-if="key==='options'||(key==='params'&&!invalidJson)">
        <div v-for="setting in commonFields" :key="setting.key" class="constructor-setting">
          <span :title="[setting.key,setting.description].filter(Boolean).join(' · ')">{{setting.label}}
            <el-button v-if="settingValue(key,setting)!==setting.default" type="primary" link :icon="RefreshLeft"
              :aria-label="'恢复'+setting.label+'默认值'" title="恢复默认值" @click="changeSetting(key,setting,setting.default)"/>
          </span>
          <span v-if="typeof settingValue(key,setting)!==typeof setting.default" class="muted">使用自定义值</span>
          <el-select v-else-if="setting.choices" :model-value="settingValue(key,setting)" :aria-label="setting.label" @change="v=>changeSetting(key,setting,v)">
            <el-option v-for="choice in setting.choices" :key="choice.value" :label="choice.label" :value="choice.value"/>
          </el-select>
          <el-switch v-else-if="typeof setting.default==='boolean'" :model-value="settingValue(key,setting)" :aria-label="setting.label" @change="v=>changeSetting(key,setting,v)"/>
          <el-input-number v-else-if="typeof setting.default==='number'" :model-value="settingValue(key,setting)"
            :step="Number.isInteger(setting.default)?1:.01" controls-position="right" :aria-label="setting.label" @change="v=>changeSetting(key,setting,v??null)"/>
          <el-input v-else :model-value="settingValue(key,setting)" :aria-label="setting.label"
            @change="v=>changeSetting(key,setting,v)"/>
        </div>
      </template>
      <FlowTreeEdits v-if="key==='tree_edits'" :model-value="params[key]" :mode="params.mode" :fields="columns.filter(c=>!c.labelField&&!c.labelSource&&!c.reportOnly)" @update:model-value="v=>change(key,v)"/>
      <el-select v-else-if="key==='pictures'" multiple :model-value="params[key]" :aria-label="field.title" @update:model-value="v=>change(key,v)">
        <el-option v-for="(title,id) in {bin:'分箱图',ks:'KS 曲线',hist:'分布图'}" :key="id" :label="title" :value="id"/>
      </el-select>
      <template v-else-if="node.op==='graph_search'&&key==='candidates'">
        <small class="muted" v-if="params.search_method==='optuna'">每个参数填写候选列表，或填写含 type（int 或 float）、low、high 的区间，可选 log 或 step。</small>
        <small class="muted" v-else>每个参数填写一个非空候选列表，所有列表的组合数最多为 64。</small>
        <FlowObjectEditor :model-value="params[key]??spec.default_spaces[params.search_method]" :label="field.title" @update:model-value="v=>change(key,v)"/>
      </template>
      <el-input-number v-else-if="node.op==='graph_search'&&key==='n_trials'" :model-value="params[key]??20" :min="1" :max="64"
        step-strictly controls-position="right" :aria-label="field.title" @update:model-value="v=>change(key,v??null)"/>
      <FlowSearchSpace v-else-if="key==='search_space'" :model-value="params[key]" :targets="searchTargets" @update:model-value="v=>change(key,v)"/>
      <el-select v-else-if="spec.search_choices&&['metric','sampler'].includes(key)" filterable :model-value="params[key]" :aria-label="field.title" @change="v=>change(key,v)">
        <el-option-group v-for="(items,group) in spec.search_choices[key==='metric'?'metrics':'samplers']" :key="group" :label="group">
          <el-option v-for="item in items" :key="item.value" :value="item.value" :label="item.label"/>
        </el-option-group>
      </el-select>
      <template v-else-if="key==='cv'">
        <el-radio-group size="small" aria-label="验证方式" :model-value="params.cv===null?'holdout':'folds'" @change="v=>change('cv',v==='holdout'?null:3)">
          <el-radio-button value="holdout">单次留出</el-radio-button><el-radio-button value="folds">多折交叉验证</el-radio-button>
        </el-radio-group>
        <el-input-number v-if="params.cv!==null" :min="2" :model-value="params.cv??3" aria-label="交叉验证折数" @change="v=>change('cv',v??3)"/>
      </template>
      <template v-else-if="key==='sampler_kwargs'||key==='metric_params'">
        <small v-if="key==='metric_params'" class="muted metric-signature">{{spec.search_choices.metric_parameters[params.metric]}}</small>
        <FlowObjectEditor :model-value="params[key]" :label="field.title" @update:model-value="v=>change(key,v)"/>
      </template>
      <template v-else-if="key==='metric_code'">
        <CodeEditor language="python" :model-value="params[key]??field.default" :label="field.title" @update:model-value="v=>change(key,v)"/>
        <small class="muted">y_pred 为分类正类概率或回归预测值。函数在本机任务中执行，须返回单个有限数值。</small>
      </template>
      <OptionalParameters v-else-if="key==='fit_params'||key==='pretrain_params'" row-editor context="estimator" :title="field.title"
        :specs="[]" :values="{}" :extensions="{method:{label:field.title,params:key==='fit_params'?fitSpecs:spec.pretrain_options}}"
        :overrides="{method:params[key]||{}}" @apply="(_,extra)=>change(key,extra.method||{})"/>
      <template v-else-if="key==='parts'"><div v-for="(part,i) in params.parts" :key="part.id" class="partition-row">
        <el-input :model-value="part.name" :aria-label="'分区名称 '+(i+1)" @update:model-value="v=>partChange(i,'name',v)"/>
        <el-button v-if="splitMethod==='condition'&&i<params.parts.length-1" link @click="editCondition(part)">设置条件</el-button>
        <small v-else-if="splitMethod==='condition'">其余样本</small>
        <label v-else-if="splitMethod!=='oot'&&!(splitMethod==='time'&&params.time_mode==='cutoff')"><el-input-number :model-value="Number((part.ratio*100).toFixed(6))" :controls="false" :aria-label="part.name+'比例'" :min="0" :max="100" @update:model-value="v=>partChange(i,'ratio',(v||0)/100)"/>%</label>
        <el-button link :disabled="params.parts.length<=2" :aria-label="'移除分区 '+part.name" @click="removePart(i)">×</el-button></div>
        <el-button v-if="params.parts.length<10&&splitMethod!=='oot'" size="small" @click="addPart">添加分区</el-button>
      </template>
      <template v-else-if="key==='cutoffs'"><el-input v-for="(part,i) in params.parts.slice(1)" :key="part.id" :model-value="params.cutoffs[i]||''" :placeholder="part.name+'起始日期 YYYY-MM-DD'" @update:model-value="v=>setBoundary(i,v)"/></template>
      <FieldSelect allow-manual v-else-if="['on','left_on','right_on'].includes(key)" :model-value="params[key]" :fields="joinFields[key]" multiple :label="field.title" placeholder="按关联顺序选择字段" @update:model-value="v=>change(key,v)"/>
      <template v-else-if="node.op==='field_set'&&['fields','report_fields','date','group','amount'].includes(key)">
        <FieldSelectFrame v-if="!columns.length" :label="field.title" :multiple="['fields','report_fields','group'].includes(key)">
          <el-select :model-value="key==='group'?[params.group||[]].flat():params[key]" filterable allow-create default-first-option clearable
            :multiple="['fields','report_fields','group'].includes(key)" placeholder="输入字段名，按回车确认" :aria-label="field.title" @change="v=>change(key,v)"/>
        </FieldSelectFrame>
        <FieldSelect v-else :model-value="params[key]" :fields="columns" :multiple="['fields','report_fields','group'].includes(key)"
          clearable :label="field.title" @update:model-value="v=>change(key,v||'')"/>
        <template v-if="['date','group','amount'].includes(key)">
          <el-checkbox v-for="name in [params[key]||[]].flat()" :key="name" :model-value="params.train_roles?.includes(name)||false"
            :disabled="params.report_fields?.includes(name)||columns.some(c=>c.name===name&&(c.labelField||c.labelSource))"
            @change="v=>change('train_roles',v?[...new Set([...(params.train_roles||[]),name])]:(params.train_roles||[]).filter(c=>c!==name))">
            {{columnLabel(name)}} 参与模型训练
          </el-checkbox>
        </template>
      </template>
      <template v-else-if="key==='suffixes'"><el-input v-for="(side,i) in ['左表后缀','右表后缀']" :key="side" :aria-label="side" :model-value="suffixes[i]" @update:model-value="v=>change(key,suffixes.map((s,j)=>i===j?v:s))"/></template>
      <FieldSelect allow-manual v-else-if="node.op==='temporal_graph'&&['target','user_col','cutoff_col','report_fields'].includes(key)"
        :model-value="params[key]" :fields="key==='target'&&primaryLabel?columns.filter(c=>c.labelField):columns"
        :multiple="key==='report_fields'" :clearable="key!=='target'||!!primaryLabel" :label="field.title"
        :placeholder="key==='user_col'?'留空按订单预测':key==='cutoff_col'?'默认按放款时间':'选择字段'"
        @update:model-value="v=>change(key,v||(key==='target'?'':null))"/>
      <FieldSelect allow-manual v-else-if="key==='features'" :model-value="params[key]" :fields="featureFields" multiple :limit="field.maxItems" :label="field.title" @update:model-value="v=>change(key,v)"/>
      <FieldSelect allow-manual v-else-if="['time_col','group_col','stratify'].includes(key)" :model-value="params[key]" :fields="columns" :label="field.title" :clearable="key==='stratify'||['feature_batch_report','exploration_report'].includes(node.op)||!!spec.selector_options" @update:model-value="v=>change(key,v||'')"/>
      <FieldSelect v-else-if="node.op==='graph_report'&&['amount','date','group','weight_col'].includes(key)" allow-manual clearable
        :model-value="params[key]" :fields="graphTargetFields" :label="field.title" @update:model-value="v=>change(key,v||null)"/>
      <FlowSelectorOptions v-else-if="key==='options'&&spec.selector_options" :method="node.op" :options="params.options" :catalog="catalog" @change="v=>change(key,v)"/>
      <OptionalParameters v-else-if="key==='options'&&spec.class_options" row-editor context="estimator" :title="spec.label+'参数'"
        :specs="[]" :values="{}" :extensions="{algorithm:{label:spec.class_name,params:spec.class_options}}"
        :overrides="{algorithm:params.options}" @apply="(_,extra)=>change(key,extra.algorithm||{})"/>
      <el-select v-else-if="key==='model'" :model-value="params[key]" filterable :aria-label="field.title" @update:model-value="v=>change(key,v)">
        <el-option v-for="[id,m] in Object.entries(models||{}).filter(([id])=>!field.enum||field.enum.includes(id))" :key="id" :value="id" :disabled="!m.available" :label="m.name"/>
      </el-select>
      <el-select v-else-if="field.type==='array'&&field.items?.enum" multiple :model-value="params[key]??field.default" :aria-label="field.title" @change="v=>change(key,v)">
        <el-option v-for="v in field.items.enum" :key="v" :value="v" :label="v"/>
      </el-select>
      <el-select v-else-if="field.enum" :model-value="params[key]" :aria-label="field.title" :filterable="field.enum.length>7" @update:model-value="v=>change(key,v)">
        <el-option v-for="v in fieldChoices(key,field)" :key="v" :value="v" :label="enumLabel(key,v)"/>
      </el-select>
      <el-input-number v-else-if="['integer','number'].includes(field.type)" :model-value="params[key]" :min="field.minimum" :max="field.maximum"
        :step="field.type==='integer'?1:0.01" :step-strictly="field.type==='integer'" :aria-label="field.title" controls-position="right" @update:model-value="v=>change(key,v??field.default)"/>
      <el-switch v-else-if="field.type==='boolean'" :model-value="params[key]" :aria-label="field.title" @change="v=>change(key,v)"/>
      <template v-else-if="key==='params'">
        <OptionalParameters v-if="modelInfo&&!invalidJson" :key="params.model" row-editor context="estimator" :title="modelInfo.name+'参数'" :specs="modelSpecs" :values="modelValues"
          :extensions="{model:{label:'模型构造参数',params:modelInfo.extra_params}}" :overrides="modelExtras" @apply="applyModel"/>
        <small v-if="invalidJson" role="alert" class="required-empty">参数须为有效的 JSON 对象。请在下方修正后再编辑。</small>
        <details><summary>参数 JSON</summary><CodeEditor :model-value="json" :label="field.title" binning-input @update:model-value="changeJson"/></details>
      </template>
      <CodeEditor v-else-if="key==='expression'" :model-value="params[key]" language="expression" :expression-context="{fields:columns}"
        :label="field.title" :rows="3" @update:model-value="v=>change(key,v)"/>
      <el-input v-else :model-value="params[key]" :aria-label="field.title" :placeholder="['cutoff','oot_start','oot_end'].includes(key)?'YYYY-MM-DD':''" @update:model-value="v=>change(key,v)"/>
      <small v-if="hint" class="field-hint">{{hint}}</small>
    </div>
      </div>
    </section>
    <section v-if="spec.custom" class="custom-function">
      <p>保留入口签名 <code>{{spec.signature}}</code>，修改函数体。运行流程时，Python 在本机任务进程中以当前用户权限执行。</p>
      <CodeEditor :model-value="params.code" language="python" label="自定义 Python 函数" :rows="9" :python-context="{fields:columns}" @update:model-value="v=>change('code',v)"/>
      <el-button v-if="!preview" @click="emit('save-custom')">保存为可复用算子</el-button>
    </section>
    <el-dialog :model-value="!!conditionDraft" title="分区条件" width="min(680px,95vw)" append-to-body @close="conditionDraft=null">
      <SplitCondition allow-manual v-if="conditionDraft" :node="conditionDraft" :columns="columns"/>
      <template #footer><el-button @click="conditionDraft=null">取消</el-button><el-button type="primary" @click="applyCondition">应用条件</el-button></template>
      <WindowResizeHandle/>
    </el-dialog>
  </div>
</template>
<style scoped>
.metric-signature{overflow-wrap:anywhere}
.custom-function{margin:12px 0;overflow-wrap:anywhere}
.custom-function dl{display:grid;grid-template-columns:auto minmax(0,1fr);align-items:baseline;gap:4px 12px;margin:10px 0}
.custom-function dt{grid-column:1;color:var(--muted)}.custom-function dd{grid-column:2;margin:0;overflow-wrap:anywhere}
.custom-function code{font-family:var(--code-font);font-variation-settings:normal}.custom-function .code-editor{margin-bottom:10px}
.rule-input-controls{margin-bottom:12px;display:flex;flex-wrap:wrap;gap:6px}
.rule-input-controls .el-button{margin:0}
.partition-row{display:grid;grid-template-columns:minmax(0,1fr) auto 18px;gap:6px;align-items:center}
.partition-row .el-button{margin-left:0}
.partition-row label{display:flex;align-items:center;font-size:var(--font-caption);gap:3px}
.partition-row .el-input-number{width:72px}
.flow-inspector{container:inspector / inline-size;font-size:var(--font-body);line-height:1.55;color:var(--text)}
.flow-inspector p{margin:6px 0 12px}
.flow-inspector summary{cursor:pointer;color:var(--accent-text);font-weight:500}
.flow-inspector summary span{margin-left:6px;font-weight:400;color:var(--muted);font-size:var(--font-caption)}
.flow-inspector details{margin-bottom:12px}
.flow-inspector details[open]>summary{margin-bottom:10px}
.flow-inputs{border-bottom:1px solid var(--line-soft);padding-bottom:10px}
.flow-inputs .flow-param+.flow-param{margin-top:12px}
.flow-param{display:grid;grid-template-columns:minmax(0,1fr);gap:6px;min-width:0}
.flow-param>.el-input-number,.constructor-setting .el-input-number{width:100%}
.flow-param>details{margin:0}
.flow-param>.el-button,.flow-param>:deep(.el-button[aria-label^="配置"]){justify-self:start;margin-left:0}
.parameter-search{margin-bottom:14px}
.parameter-section+.parameter-section{border-top:1px solid var(--line-soft);margin-top:15px;padding-top:13px}
.parameter-section h4{margin:0 0 12px;font-size:var(--font-body);font-weight:600;color:var(--accent-text)}
.parameter-list{display:grid;grid-template-columns:minmax(0,1fr);gap:14px}
.advanced-toggle{display:flex;align-items:center;gap:8px;width:100%;padding:0;background:transparent;border:0;color:var(--text);font-weight:600}
.advanced-toggle:hover{color:var(--accent-text)}
.advanced-toggle span{margin-left:auto;font-size:var(--font-caption);color:var(--muted);font-weight:400}
.advanced-toggle[aria-expanded=true]{margin-bottom:12px}
.advanced-toggle[aria-expanded=true] .el-icon{transform:rotate(180deg)}
.field-heading{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap}
.field-heading label,.flow-param>label{font-weight:500;overflow-wrap:anywhere}
.field-heading small,.field-hint{color:var(--muted);font-size:var(--font-caption);font-weight:400;overflow-wrap:anywhere}
.field-heading label small{margin-left:6px}
.field-heading .is-changed{color:var(--accent-text)}
.field-heading .required-empty,.required-empty{color:var(--warning)}
.switch-param,.constructor-setting{display:grid;align-items:center;gap:8px}
.switch-param{grid-template-columns:minmax(0,1fr) auto}
.switch-param .field-hint{grid-column:1/-1}
.constructor-setting{grid-template-columns:minmax(0,1fr) minmax(0,1.35fr);overflow-wrap:anywhere}
.constructor-setting .el-switch{justify-self:end}
.flow-inspector :deep(.label-definition){grid-template-columns:minmax(0,1fr)}
.flow-inspector :deep(.label-definition>label){color:var(--text);font-weight:500}
.flow-inspector :deep(.el-checkbox){height:auto;white-space:normal;overflow-wrap:anywhere}
@container inspector (max-width:300px){
  .constructor-setting{grid-template-columns:minmax(0,1fr);gap:4px}
  .constructor-setting .el-switch{justify-self:start}
  .partition-row .el-input-number{width:52px}
}
</style>
