<script setup>
import {ref} from 'vue'
import {api} from '../api'
import FilePickerButton from './FilePickerButton.vue'

const emit=defineEmits(['imported'])
const file=ref(null),name=ref(''),loading=ref(''),error=ref('')
async function submit(demo=false){
  if(loading.value||(!demo&&!file.value))return
  error.value=''
  loading.value=demo?'demo':'file'
  try{
    const body=new FormData()
    if(!demo){body.append('file',file.value);body.append('name',name.value.trim())}
    const dataset=await api(demo?'/datasets/graph/demo':'/datasets/graph',{method:'POST',...(demo?{}:{body})})
    emit('imported',dataset)
  }catch(e){error.value=e.message}finally{loading.value=''}
}
</script>
<template>
  <el-form label-position="top" @submit.prevent="submit()" :disabled="!!loading">
    <el-form-item label="图 JSON 文件"><FilePickerButton v-model="file" accept=".json" label="选择图文件"/></el-form-item>
    <p class="muted">文件包含任务类型 task 和图对象 graph。同构图使用 x、edge_index，异构图使用 x_dict、edge_index_dict。</p>
    <el-form-item label="数据集名称"><el-input v-model="name" maxlength="150" placeholder="默认采用文件名"/></el-form-item>
    <el-alert v-if="error" type="error" :title="error" :closable="false"/>
    <el-button type="primary" native-type="submit" :loading="loading==='file'" :disabled="!file">导入图数据集</el-button>
    <el-button :loading="loading==='demo'" @click="submit(true)">载入空手道俱乐部示例</el-button>
  </el-form>
</template>
