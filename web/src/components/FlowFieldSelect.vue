<script setup>
// 画布允许声明新列；搜索到已有字段时，回车优先选择原始字段，不把中文名创建成新列。
import {computed,ref} from 'vue'
import {useFieldLabels} from '../use-field-labels'
import {fieldNameIndex,suggestedFieldNames} from '../field-selection'

const props=defineProps({columns:Array, modelValue:[Array,String], multiple:Boolean})
const emit=defineEmits(['update:modelValue'])
const {aliases,fieldLabel}=useFieldLabels(()=>props.columns)
const query=ref('')
const index=computed(()=>{
  const selected=Array.isArray(props.modelValue)?props.modelValue:[props.modelValue]
  return fieldNameIndex([...(props.columns||[]).map(c=>c.name),...selected.filter(Boolean)],aliases.value)
})
const options=computed(()=>{
  const term=query.value.trim()
  if(!term)return [...index.value.exact]
  const names=suggestedFieldNames(term,index.value)
  if(!index.value.folded.has(term.toLowerCase()))names.push(term)
  return names
})
function update(value){
  query.value=''
  emit('update:modelValue',value)
}
</script>
<template>
  <el-select :model-value="modelValue" :multiple="multiple" filterable default-first-option :reserve-keyword="false"
    :filter-method="text=>query=text" @visible-change="v=>{if(!v)query=''}" @update:model-value="update">
    <el-option v-for="name in options" :key="name" :value="name" :label="fieldLabel(name)">
      {{fieldLabel(name)}}<small v-if="!index.exact.has(name)" class="muted"> · 新字段</small>
    </el-option>
  </el-select>
</template>

