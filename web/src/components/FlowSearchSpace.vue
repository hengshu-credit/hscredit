<script setup>
import {computed,ref} from 'vue'
import FlowObjectEditor from './FlowObjectEditor.vue'

const props=defineProps({modelValue:[Object,String],targets:Array})
const emit=defineEmits(['update:modelValue'])
const key=ref(''),kind=ref('choices')
const dimensions=[
  ['choices','枚举候选值'],['weighted','加权枚举'],['int','整数区间'],['intStep','步进整数'],['intLog','对数整数'],
  ['float','连续小数区间'],['floatStep','步进小数'],['floatLog','对数小数'],
  ['uniform','均匀分布'],['loguniform','对数均匀分布'],['quniform','量化均匀分布'],['qloguniform','量化对数均匀分布'],
  ['normal','正态分布'],['qnormal','量化正态分布'],['lognormal','对数正态分布'],['qlognormal','量化对数正态分布']
]
function distribution(type,choices){
  if(type==='choices')return choices
  if(type==='weighted')return {type:'categorical',choices,prior:choices.map(()=>1/choices.length)}
  if(type.startsWith('int')||type.startsWith('float')){
    const integer=type.startsWith('int')
    return {type:integer?'int':'float',low:integer?1:0.01,high:integer?10:1,
      ...(type.endsWith('Log')?{log:true}:type.endsWith('Step')?{step:integer?1:0.01}:{})}
  }
  const bounds=type.endsWith('normal')?{mu:0,sigma:1}:type.endsWith('loguniform')?{low:-4,high:0}:{low:0,high:1}
  return {type,...bounds,...(type.startsWith('q')?{q:0.1}:{})}
}
const names=computed(()=>{
  const sets=props.targets.map(m=>Object.keys({...m.params,...m.extra_params}))
  return (sets[0]||[]).filter(k=>sets.every(s=>s.includes(k)))
})
const canAdd=computed(()=>key.value.trim()&&typeof props.modelValue!=='string'&&!Object.hasOwn(props.modelValue||{},key.value.trim()))
function add(){
  if(!canAdd.value)return
  const name=key.value.trim(),m=props.targets[0]
  const choices=m?.search?.[name]||m?.choices?.[name]||[m?.params?.[name]??m?.extra_params?.[name]?.default??1]
  const dimension=distribution(kind.value,choices)
  emit('update:modelValue',{...props.modelValue,[name]:dimension});key.value=''
}
</script>
<template>
  <div class="space-controls"><div class="space-row">
    <el-select v-model="key" filterable allow-create default-first-option placeholder="输入或选择模型参数" aria-label="搜索参数名">
      <el-option v-for="name in names" :key="name" :value="name" :label="name"/>
    </el-select>
    <el-select v-model="kind" aria-label="搜索范围类型">
      <el-option v-for="[value,label] in dimensions" :key="value" :value="value" :label="label"/>
    </el-select>
    <el-button :disabled="!canAdd" @click="add">添加</el-button>
  </div></div>
  <FlowObjectEditor :model-value="modelValue" label="搜索空间 JSON" :rows="5" @update:model-value="v=>emit('update:modelValue',v)"/>
  <small class="muted">参数名使用模型构造参数。候选列表示例为 [2, 4, 8]，区间可设置 low、high 及 step 或 log。</small>
</template>
<style scoped>
.space-controls{container-type:inline-size}
.space-row{display:grid;grid-template-columns:minmax(0,1fr) 15em auto;gap:6px;align-items:center}
.space-row :deep(.el-select__wrapper){height:auto;min-height:var(--control-height)}
.space-row :deep(.el-select__selection){display:grid;grid-template-columns:minmax(0,1fr);height:auto}
.space-row :deep(.el-select__selected-item){grid-area:1/1;min-width:0}
.space-row :deep(.el-select__placeholder){position:static;transform:none;width:100%;white-space:normal;line-height:1.5;overflow:visible}
.space-row :deep(.el-select__selected-item span){white-space:normal;overflow-wrap:anywhere;text-overflow:clip}
@container(max-width:480px){.space-row{grid-template-columns:minmax(0,1fr) auto}.space-row>.el-select:first-child{grid-column:1/-1}}
</style>
