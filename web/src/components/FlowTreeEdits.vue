<script setup>
import {computed,ref,watch} from 'vue'
import TreeEditList from './TreeEditList.vue'
import {treeEditPayload} from '../tree-edits'
const props=defineProps({modelValue:Array,mode:String,fields:Array})
const emit=defineEmits(['update:modelValue'])
function toRows(edits){
  return edits.map((edit,i)=>edit.draft||{id:i+1,node:edit.node,action:edit.action||'split',feature:edit.feature||'',
    values:(edit.thresholds||[edit.threshold]).join(','),categories:edit.category_groups?JSON.stringify(edit.category_groups):''})
}
const rows=ref(toRows(props.modelValue||[]))
const parsed=computed(()=>rows.value.map(row=>{
  try{return {value:treeEditPayload(row,props.mode,props.fields)}}catch(e){return {value:{draft:{...row}},error:e.message}}
}))
watch([rows,()=>props.mode],()=>{
  const edits=parsed.value.map(item=>item.value)
  if(JSON.stringify(edits)!==JSON.stringify(props.modelValue))emit('update:modelValue',edits)
},{deep:true})
watch(()=>props.modelValue,edits=>{
  if(JSON.stringify(edits)!==JSON.stringify(parsed.value.map(item=>item.value)))rows.value=toRows(edits||[])
})
</script>
<template><TreeEditList v-model="rows" :mode="mode" :fields="fields" :errors="parsed.map(item=>item.error)"/></template>
