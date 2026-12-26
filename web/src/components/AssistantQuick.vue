<script setup>
import {computed,ref,watch} from 'vue'
import {Close} from '@element-plus/icons-vue'
import FieldSelect from './FieldSelect.vue'
import {useTargetConfig} from '../target-config'

const props=defineProps({mode:String,dataset:Object,models:Object})
const emit=defineEmits(['run','close'])
const config=useTargetConfig(()=>props.dataset,'training')
const target=computed(()=>config.draft.fields[0])
const feature=ref(''),features=ref([]),bins=ref(5),model=ref('logistic'),query=ref(''),page=ref(1)
const minimumIV=ref(0.02),operator=ref('<'),threshold=ref(null)
const skill=computed(()=>['select','rule'].includes(props.mode))
const labels=computed(()=>skill.value?config.binary.filter(c=>c.kind==='numeric'&&[0,1].every(n=>c.values?.some(item=>item.value===n))):config.binary)
const limit=computed(()=>props.mode==='select'?32:200)
const available=computed(()=>{
  const excluded=new Set([target.value,props.dataset.default_target,...(props.dataset.default_overdue||[])])
  return props.dataset.columns.filter(c=>(skill.value?c.kind==='numeric':c.kind!=='date')&&!excluded.has(c.name)
    &&!/^(?:(?:CURRENT_)?DPD|(?:MOB|FPD)\d*)$/i.test(c.name))
})
watch(skill,()=>{
  if(!labels.value.some(c=>c.name===target.value))config.draft.fields=labels.value.length?[labels.value[0].name]:[]
  if(skill.value&&target.value)config.draft.positives[target.value]=1
},{immediate:true})
watch([target,skill],()=>{
  const names=new Set(available.value.map(c=>c.name))
  if(!names.has(feature.value))feature.value=''
  features.value=features.value.filter(name=>names.has(name))
})
const algorithms=computed(()=>['logistic','scorecard','random_forest','extra_trees','gradient_boosting','lightgbm','xgboost','catboost']
  .filter(key=>props.models[key]?.available))
const disabled=computed(()=>props.mode==='fields'?!Number.isInteger(page.value):!!config.error||
  (props.mode==='binning'&&(!feature.value||!Number.isInteger(bins.value)))||
  (props.mode==='select'&&(!features.value.length||features.value.length>limit.value||!Number.isFinite(minimumIV.value)))||
  (props.mode==='rule'&&(!feature.value||!Number.isFinite(threshold.value)))||
  (props.mode==='model'&&(!features.value.length||!algorithms.value.includes(model.value))))
function run(){
  if(disabled.value)return
  const args={target:target.value,positive_label:config.draft.positives[target.value]}
  switch(props.mode){
    case 'fields':
      return emit('run','查询字段'+(query.value?' · '+query.value:''),{name:'hscredit_fields',arguments:{query:query.value.trim(),page:page.value}})
    case 'target':
      return emit('run','标签分布 · '+target.value,{name:'hscredit_target',arguments:args})
    case 'binning':
      return emit('run','分箱统计 · '+feature.value,{name:'hscredit_binning',arguments:{...args,feature:feature.value,bins:bins.value}})
    case 'select':
      return emit('run','IV 筛选 · '+target.value,{name:'hscredit_run_skill',arguments:{skill:'hsselect',operation:'selector_fit',
        target:target.value,features:[...features.value],selector:'IVSelector',threshold:minimumIV.value}})
    case 'rule':
      return emit('run','规则评估 · '+feature.value,{name:'hscredit_run_skill',arguments:{skill:'hsrule',operation:'rule_report',
        target:target.value,features:[feature.value],operator:operator.value,threshold:threshold.value}})
    case 'model':
      return emit('run','训练'+props.models[model.value].name+' · '+target.value,{name:'hscredit_submit_job',
        arguments:{...args,kind:'model',models:[model.value],features:[...features.value]}})
  }
}
</script>

<template>
  <form class="quick-panel" @submit.prevent="run">
    <div class="quick-head"><strong>本地工具</strong><small class="muted">仅在平台运行</small>
      <el-button text :icon="Close" aria-label="收起本地工具" @click="emit('close')"/>
    </div>
    <div v-if="mode==='fields'" class="quick-pair">
      <label>字段关键词<el-input v-model="query" :maxlength="128" aria-label="字段关键词" placeholder="留空检索全部字段" clearable @input="page=1"/></label>
      <label>页码 · 每页 20 个<el-input-number v-model="page" aria-label="页码" :min="1" :max="100000" step-strictly controls-position="right"/></label>
    </div>
    <template v-else-if="labels.length">
      <div class="quick-pair">
        <label>标签字段
          <FieldSelect :model-value="target" :fields="labels" label="标签字段" placeholder="选择二分类字段" @update:model-value="config.draft.fields=[$event]"/>
        </label>
        <label>坏样本取值
          <el-select v-model="config.draft.positives[target]" aria-label="坏样本取值" placeholder="请选择" :disabled="skill">
            <el-option v-for="value in config.values(target)" :key="value" :label="String(value)" :value="value"/>
          </el-select>
        </label>
      </div>
      <div v-if="mode==='binning'" class="quick-pair">
        <label>分箱字段<FieldSelect v-model="feature" :fields="available" label="分箱字段"/></label>
        <label>分箱数<el-input-number v-model="bins" aria-label="分箱数" :min="2" :max="20" step-strictly controls-position="right"/></label>
      </div>
      <template v-if="mode==='rule'">
        <label>规则字段<FieldSelect v-model="feature" :fields="available" label="规则字段"/></label>
        <div class="quick-pair">
          <label>比较符<el-select v-model="operator" aria-label="比较符">
            <el-option v-for="op in ['<','<=','>','>=','==','!=']" :key="op" :value="op" :label="op"/>
          </el-select></label>
          <label>阈值<el-input-number v-model="threshold" aria-label="规则阈值" :controls="false"/></label>
        </div>
      </template>
      <template v-if="mode==='model'||mode==='select'">
        <label>{{skill?'待筛选特征':'训练特征'}} · {{features.length}} / {{limit}}
          <FieldSelect v-model="features" :fields="available" :label="skill?'待筛选特征':'训练特征'" multiple :limit="limit" placeholder="选择决策时已知的字段"/>
        </label>
        <label v-if="skill">最低 IV<el-input-number v-model="minimumIV" aria-label="最低 IV" :min="0" :max="1" :step="0.01" controls-position="right"/></label>
        <label v-else>模型
          <el-select v-model="model" aria-label="模型">
            <el-option v-for="key in algorithms" :key="key" :label="models[key].name" :value="key"/>
          </el-select>
        </label>
      </template>
    </template>
    <p v-else class="muted">当前数据集没有{{skill?'数值型 0/1':'二分类'}}标签。请先加工标签或切换数据集。</p>
    <el-button native-type="submit" type="primary" :disabled="disabled">{{({fields:'查询字段',target:'查看分布',binning:'计算分箱',model:'提交训练任务',select:'筛选特征',rule:'评估规则'})[mode]}}</el-button>
  </form>
</template>

<style scoped>
.quick-panel{display:grid;grid-template-columns:minmax(0,1fr);gap:12px;background:var(--soft);padding:12px;border:1px solid var(--line-soft);margin-top:12px}
.quick-head{display:flex;gap:8px;align-items:center}
.quick-head .el-button{margin-left:auto;height:24px;padding:4px}
.quick-pair{display:grid;grid-template-columns:minmax(0,1fr) minmax(104px,34%);gap:10px}
.quick-panel label{display:flex;flex-direction:column;gap:5px;min-width:0;font-size:var(--font-caption)}
.quick-panel p{margin:0}
.quick-panel>.el-button{justify-self:end}
@container (max-width:350px){.quick-pair{grid-template-columns:minmax(0,1fr)}}
</style>
