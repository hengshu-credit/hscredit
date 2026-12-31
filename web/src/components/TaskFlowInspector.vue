<script setup>
import {computed,provide,ref} from 'vue'
import {useDatasetLabels} from '../dataset-labels'
import {taskParamLabel} from '../task-flow'
import {readNodeParameters,selectModels,taskConfiguration,taskEditorKeys} from '../task-flow-editor'
import {taskParameterSpecs} from '../workflow-parameters'
import {canGroup,defaultGroupTime} from '../explore-fields'
import CodeEditor from './CodeEditor.vue'
import FieldSelect from './FieldSelect.vue'
import ModelSelection from './ModelSelection.vue'
import ParameterControl from './ParameterControl.vue'
import SavedTaskTargets from './SavedTaskTargets.vue'
import ExploreGroupTime from './ExploreGroupTime.vue'

const props=defineProps({node:Object,graph:Object,datasets:Array,dataset:Object,models:Object,parameterCatalog:Object})
const emit=defineEmits(['change','replace'])
const {datasetLabel}=useDatasetLabels()
provide('fieldPickerDataset',computed(()=>props.dataset))
const config=computed(()=>taskConfiguration(props.graph))
const keys=computed(()=>taskEditorKeys(props.node,config.value))
const columns=computed(()=>props.dataset?.columns||[])
const asset=computed(()=>props.datasets.find(d=>d.id===config.value.dataset_id))
const fields=computed(()=>config.value.kind==='strategy'&&config.value.strategy_mode==='binary'
  ?columns.value.filter(c=>c.kind==='numeric'):columns.value)
const limit=computed(()=>['interaction','explore'].includes(config.value.kind)?3:undefined)
const specs=computed(()=>taskParameterSpecs(props.parameterCatalog,config.value,columns.value)
  .filter(s=>keys.value.includes(s.key)&&s.type!=='json'&&(!s.when||s.when(config.value))))
const modes={
  strategy_mode:{single:'单变量',pair:'双变量',binary:'二叉树',multiway:'多叉树'},
  model_mode:{experiment:'模型实验',compare:'模型对比'},rule_logic:{or:'任一命中',and:'全部命中'},
}
const extraFields=computed(()=>keys.value.filter(key=>['feature','other','group','target'].includes(key)
  &&!(key==='other'&&props.node.op==='explore_binning')
  &&!specs.value.some(s=>s.key===key)&&(key!=='target'||config.value.kind==='interaction')))
const groupFields=computed(()=>columns.value.filter(c=>!config.value.features?.includes(c.name)&&canGroup(c)))
const hasTargets=computed(()=>keys.value.includes('label_mode'))
const hasParams=computed(()=>Object.keys(props.node.params).length>0)
function set(key,value){
  const patch={[key]:value??null}
  if(key==='group'&&config.value.kind==='explore')patch.group_time=defaultGroupTime(columns.value,value)
  if(key==='features'&&props.node.op==='explore_interaction'){
    patch.axis_options=Object.fromEntries(Object.entries(config.value.axis_options||{}).filter(([name])=>value.includes(name)))
  }
  emit('change',patch)
}
function selectDataset(id){
  const dataset=props.datasets.find(d=>d.id===id)
  emit('change',{dataset_id:id,dataset_revision:dataset?.revision||1})
}
function applyTarget(payload){
  emit('change',{label_mode:'target',target:null,targets:[],positive_label:1,positive_labels:{},evaluation_targets:[],
    primary_index:0,target_order:[],overdue:[],dpds:[],overdue_operator:'>',tag:null,dpd:null,operator:null,
    del_grey:false,handle_missing_target:'drop',...payload})
}
const editing=ref(false),text=ref(''),error=ref('')
function edit(){
  text.value=JSON.stringify(props.node.params,null,2)
  error.value=''
  editing.value=true
}
function apply(){
  try{
    emit('replace',readNodeParameters(text.value,props.node,props.graph))
    editing.value=false
  }catch(e){error.value=e.message}
}
</script>

<template>
  <div class="task-inspector">
    <div class="task-params-heading">
      <strong>{{hasParams?'节点参数':'使用上游结果'}}</strong>
      <el-button v-if="hasParams" type="primary" link @click="edit">编辑完整参数 JSON</el-button>
    </div>
    <el-form v-if="hasParams" label-position="top" @submit.prevent>
      <template v-if="keys.includes('dataset_id')">
        <el-form-item label="主数据集">
          <el-select :model-value="config.dataset_id" filterable aria-label="主数据集" @change="selectDataset">
            <el-option v-for="d in datasets.filter(row=>row.kind!=='graph')" :key="d.id" :value="d.id" :label="datasetLabel(d)"/>
          </el-select>
        </el-form-item>
        <el-form-item label="数据版本">
          <el-input-number :model-value="config.dataset_revision" :min="1" :max="asset?.revision" step-strictly aria-label="数据版本" @change="v=>v&&set('dataset_revision',v)"/>
          <small v-if="dataset" class="muted">{{dataset.rows}} 行 × {{columns.length}} 列</small>
        </el-form-item>
      </template>
      <template v-for="(options,key) in modes" :key="key">
        <el-form-item v-if="keys.includes(key)" :label="taskParamLabel(key)">
          <el-select :model-value="config[key]" :aria-label="taskParamLabel(key)" @change="v=>set(key,v)">
            <el-option v-for="(label,value) in options" :key="value" :value="value" :label="label"/>
          </el-select>
        </el-form-item>
      </template>
      <el-form-item v-if="keys.includes('features')&&config.kind!=='ruleset'" label="分析字段">
        <FieldSelect :model-value="config.features" :fields="fields" label="分析字段" multiple clearable :limit="limit" @change="v=>set('features',v||[])"/>
      </el-form-item>
      <el-form-item v-for="key in extraFields" :key="key" :label="taskParamLabel(key)">
        <FieldSelect :model-value="config[key]" :fields="key==='group'?groupFields:columns" :label="taskParamLabel(key)" clearable @change="v=>set(key,v||null)"/>
      </el-form-item>
      <el-form-item v-if="keys.includes('group_time')&&columns.some(c=>c.name===config.group&&c.kind==='date')" label="时间分组频率或格式">
        <ExploreGroupTime :model-value="config.group_time" @update:model-value="v=>set('group_time',v)"/>
      </el-form-item>
      <SavedTaskTargets v-if="hasTargets&&dataset" :config="config" :dataset="dataset" @apply="applyTarget"/>
      <el-form-item v-if="keys.includes('include_target_features')&&['model','strategy','third_party'].includes(config.kind)" label="允许标签来源字段作为特征">
        <el-switch :model-value="config.include_target_features" aria-label="允许标签来源字段作为特征" @change="v=>set('include_target_features',v)"/>
      </el-form-item>
      <ModelSelection v-if="keys.includes('models')" :models="config.models" :parameters="config.model_params" :fit-parameters="config.model_fit_params"
        :catalog="models" :compare="!config.workflow||config.model_mode==='compare'"
        @update:models="v=>emit('change',selectModels(node.params,v))" @update:parameters="v=>set('model_params',v)" @update:fit-parameters="v=>set('model_fit_params',v)"/>
      <el-form-item v-for="s in specs" :key="s.key" :label="s.label" :title="s.description">
        <ParameterControl :s="s" :values="config" :model-value="config[s.key]" @update:model-value="v=>set(s.key,v)"/>
      </el-form-item>
      <el-form-item v-if="keys.includes('rule_name')" label="规则集名称">
        <el-input :model-value="config.rule_name" maxlength="100" aria-label="规则集名称" @update:model-value="v=>set('rule_name',v)"/>
      </el-form-item>
      <el-form-item v-if="keys.includes('sample_rows')" label="样本行号（从 1 开始）">
        <el-select :model-value="config.sample_rows.map(n=>n+1)" multiple :multiple-limit="10" filterable allow-create default-first-option
          aria-label="样本行号" @change="rows=>set('sample_rows',rows.map(Number).filter(n=>Number.isInteger(n)&&n>0).map(n=>n-1))"/>
      </el-form-item>
      <details v-if="hasParams"><summary>查看节点参数</summary><pre>{{JSON.stringify(node.params,null,2)}}</pre></details>
    </el-form>
    <el-dialog v-model="editing" :title="node.title+' · 完整参数'" width="min(740px,94vw)" append-to-body destroy-on-close :close-on-click-modal="false">
      <CodeEditor v-model="text" label="节点参数 JSON" :rows="15" binning-input/>
      <el-alert v-if="error" :title="error" type="error" :closable="false"/>
      <template #footer><el-button @click="editing=false">取消</el-button><el-button type="primary" @click="apply">应用配置</el-button></template>
    </el-dialog>
  </div>
</template>

<style scoped>
.task-params-heading{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:12px}
.task-inspector :deep(.el-form-item){margin-bottom:12px}
.task-inspector :deep(.el-form-item__content){gap:6px 12px}
.task-inspector :deep(.form-grid){grid-template-columns:minmax(0,1fr)}
.task-inspector :deep(.config-summary){flex-wrap:wrap;margin-bottom:12px}
summary{cursor:pointer;color:var(--accent-text)}
pre{background:var(--soft);padding:10px;white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}
</style>
