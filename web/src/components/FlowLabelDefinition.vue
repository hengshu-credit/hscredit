<script setup>
import {useFieldLabels} from '../use-field-labels'
import {computed,inject,ref,watch} from 'vue'
import {ElMessage} from 'element-plus'
import CodeEditor from './CodeEditor.vue'
import FieldSelect from './FieldSelect.vue'
import FlowFieldSelect from './FlowFieldSelect.vue'
import FieldSelectFrame from './FieldSelectFrame.vue'
import {dictionaryCode} from '../flow-target-code'
import {parseThresholds} from '../target-config'
import {flowOverdueLabels} from '../flow-graph'
const {fieldLabel,conditionLabel}=useFieldLabels()
const props=defineProps({modelValue:Object,columns:Array})
const emit=defineEmits(['update:modelValue'])
const config=computed(()=>props.modelValue)
const mode=ref('column')
const drafts=new Map()
const thresholdText=ref(''),positiveText=ref('')
function syncMode(p){
  if(p.label_mode==='overdue')mode.value='overdue'
  else if(['dict','python'].includes(p.label_mode)||(typeof p.target==='object'&&p.target!==null))mode.value='dictionary'
  else mode.value='column'
}
watch(config,syncMode,{immediate:true})
const code=computed(()=>mode.value==='dictionary'?dictionaryCode(config.value):'')
const inspections=inject('flowDictionaryInfo')
const info=computed(()=>inspections.value.get(code.value))
const regression=computed(()=>config.value.task_type==='regression')
const names=computed(()=>{
  const p=config.value
  if(mode.value==='overdue')return flowOverdueLabels(p).map(item=>item.title)
  if(p.label_mode==='python')return p.target_order||[]
  return mode.value==='dictionary'&&p.target&&typeof p.target==='object'?(p.target_order?.length?p.target_order:Object.keys(p.target)):[]
})
function changeTarget(target){
  if(target===config.value.target)return
  // 手动另选标签时不再携带数据集原有的评估字段和正类映射。
  if(config.value.evaluation_targets?.length){
    update({target,positive_label:config.value.positive_labels?.[target]??1,evaluation_targets:[],positive_labels:{},primary_index:0})
  }else update({target})
}
function update(values){emit('update:modelValue',{...config.value,...values})}
function switchMode(next,task=config.value.task_type||'classification'){
  drafts.set((config.value.task_type||'classification')+':'+mode.value,{...config.value})
  mode.value=next
  const saved=drafts.get(task+':'+next)
  emit('update:modelValue',saved||{task_type:task,label_mode:next==='overdue'?'overdue':next==='dictionary'?'python':'target',target:null,
    ...(next==='dictionary'?{target_code:typeof config.value.target==='string'&&config.value.target?
      dictionaryCode({target:{[config.value.target]:{field:config.value.target}}}):'{\n    \n}',source_fields:[]}:{}),
    overdue:[],dpds:next==='overdue'?[7]:[],overdue_operator:'>',primary_index:0,target_order:[],
    positive_label:1,handle_missing_target:'drop',drop_missing:config.value.drop_missing??true})
}
function editCode(value){
  update({label_mode:'python',target:null,target_code:value,source_fields:config.value.source_fields||[]})
}
async function copyDictionary(){
  try{await navigator.clipboard.writeText(code.value);ElMessage.success('已复制 Python 标签字典')}
  catch{ElMessage.error('请从编辑器中选择并复制标签代码')}
}
watch(()=>config.value.dpds,v=>{
  if(JSON.stringify(parseThresholds(thresholdText.value).dpds)!==JSON.stringify(v))thresholdText.value=Array.isArray(v)?v.join(', '):(v??'')
},{immediate:true})
function parseValue(text){try{return JSON.parse(text)}catch{return text}}
watch(()=>config.value.positive_label,v=>{
  if(parseValue(positiveText.value)!==v)positiveText.value=typeof v==='string'?v:JSON.stringify(v??1)
},{immediate:true})
function thresholds(value){
  thresholdText.value=value
  const parsed=parseThresholds(value)
  update({dpds:parsed.dpds||value,primary_index:0})
}
function positiveSuggestions(query,done){
  const col=props.columns?.find(c=>c.name===config.value.target)
  done((col?.values||[]).filter(v=>v.value!=null).map(v=>({value:JSON.stringify(v.value)})).filter(v=>v.value.includes(query)||query===positiveText.value))
}
function positive(value){positiveText.value=value;update({positive_label:parseValue(value)})}
</script>
<template>
  <div class="label-definition">
    <label>标签类型</label>
    <el-radio-group size="small" aria-label="标签类型" :model-value="config.task_type||'classification'" @change="v=>switchMode('column',v)">
      <el-radio-button value="classification">分类</el-radio-button><el-radio-button value="regression">回归</el-radio-button>
    </el-radio-group>
    <template v-if="!regression">
      <label>定义方式</label><el-radio-group size="small" aria-label="标签定义方式" :model-value="mode" @change="switchMode($event)">
        <el-radio-button value="column">标签列</el-radio-button><el-radio-button value="dictionary">标签字典</el-radio-button><el-radio-button value="overdue">逾期口径</el-radio-button>
      </el-radio-group>
    </template>
    <template v-if="regression||mode==='column'">
      <label>{{regression?'连续目标列名':'分类标签列名'}} · target</label>
      <FlowFieldSelect v-if="columns?.length" :columns="columns" :model-value="config.target" aria-label="目标列名" @update:model-value="changeTarget"/>
      <el-input v-else :model-value="config.target" aria-label="目标列名" @update:model-value="changeTarget"/>
      <template v-if="!regression"><label>坏样本取值</label><el-autocomplete :model-value="positiveText" :fetch-suggestions="positiveSuggestions" aria-label="坏样本取值" @update:model-value="positive"/></template>
      <small v-if="!regression&&config.evaluation_targets?.length" class="muted">评估标签 · {{config.evaluation_targets.map(fieldLabel).join('、')}}。更换目标列后仅保留新标签。</small>
    </template>
    <template v-else-if="mode==='dictionary'">
      <div class="dictionary-heading"><label>Python 标签字典 · target</label><el-button link :disabled="!code.trim()" @click="copyDictionary">复制代码</el-button></div>
      <CodeEditor language="python" :model-value="code" label="Python 标签字典" :rows="7" :python-context="{fields:columns}" @update:model-value="editCode"/>
      <small class="muted">可粘贴字典或 target = {...}。df 和 data 指向当前输入表，已提供 pd、np。可在字典前定义函数或导入方法。</small>
      <small class="muted"><code>{"逾期30天": lambda df: df["MOB6"].gt(30)}</code></small>
      <small v-if="info?.error" class="label-error" role="status">{{info.error}}</small>
      <small v-else-if="!info" class="muted" role="status">正在检查字典语法…</small>
      <small v-else-if="info?.sources.length" class="muted">识别的标签来源 · {{info.sources.map(fieldLabel).join('、')}}</small>
      <template v-if="config.label_mode==='python'&&(info?.opaque||config.source_fields?.length)">
        <label>方法读取的输入字段</label>
        <FieldSelect :model-value="config.source_fields||[]" :fields="columns||[]" multiple allow-manual clearable label="方法读取的输入字段"
          @update:model-value="v=>update({source_fields:v||[]})"/>
        <small class="muted">整表调用或动态列名可在此指定输入范围。留空时，全部输入列都作为标签来源排除出训练。</small>
      </template>
    </template>
    <template v-else>
      <label>逾期字段 · overdue</label>
      <FieldSelectFrame label="逾期字段" multiple>
        <FlowFieldSelect :columns="columns" :model-value="config.overdue||[]" multiple aria-label="逾期字段" placeholder="输入列名，按回车添加" @update:model-value="v=>update({overdue:v,primary_index:0})"/>
      </FieldSelectFrame>
      <label>逾期阈值 · dpds</label><el-input :model-value="thresholdText" aria-label="逾期阈值" placeholder="例如 7, 30" @update:model-value="thresholds"/>
      <label>比较符 · overdue_operator</label><el-select :model-value="config.overdue_operator||'>'" aria-label="逾期比较符" @change="v=>update({overdue_operator:v})">
        <el-option v-for="v in ['>','>=','<','<=']" :key="v" :label="v" :value="v"/>
      </el-select>
    </template>
    <template v-if="names.length"><label>训练主标签</label><el-select filterable :model-value="config.primary_index||0" aria-label="训练主标签" @change="v=>update({primary_index:v})">
      <el-option v-for="(name,i) in names" :key="name" :label="mode==='overdue'?conditionLabel(name):name" :value="i"/>
    </el-select></template>
    <label>缺失标签处理</label><el-select :model-value="config.handle_missing_target||'drop'" aria-label="缺失标签处理" @change="v=>update({handle_missing_target:v})">
      <el-option label="标记为缺失" value="drop"/><el-option label="发现缺失时报错" value="raise"/>
      <template v-if="!regression"><el-option label="计为好样本" value="negative"/><el-option label="计为坏样本" value="positive"/></template>
    </el-select>
    <el-checkbox v-if="!regression&&mode!=='column'" :model-value="!!config.del_grey" @change="v=>update({del_grey:v})">剔除灰样本</el-checkbox>
    <el-checkbox :model-value="config.drop_missing??true" @change="v=>update({drop_missing:v})">删除主标签缺失的行</el-checkbox>
  </div>
</template>
<style scoped>
.dictionary-heading{display:flex;align-items:baseline;justify-content:space-between;gap:8px}.label-error{color:var(--danger)}
.label-definition{display:grid;gap:5px;margin:10px 0 16px}.label-definition label{margin-top:7px;color:var(--muted);font-size:var(--font-caption)}
</style>
