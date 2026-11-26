<script setup>
import {ref,watch} from 'vue'
import CodeEditor from './CodeEditor.vue'
const props=defineProps({modelValue:[String,Object],label:String,schema:Object})
const emit=defineEmits(['update:modelValue'])
const format=v=>typeof v==='string'?v:JSON.stringify(v??{},null,2)
function parse(s){
  try{const v=JSON.parse(s);if(v&&typeof v==='object'&&!Array.isArray(v))return v}catch{}
  return s
}
const text=ref(format(props.modelValue))
watch(()=>props.modelValue,v=>{if(JSON.stringify(parse(text.value))!==JSON.stringify(v))text.value=format(v)})
function edit(s){text.value=s;emit('update:modelValue',parse(s))}
</script>
<template><CodeEditor :model-value="text" :label="label" :schema="schema" @update:model-value="edit"/></template>
