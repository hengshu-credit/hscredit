<script setup>
import {computed, reactive, ref} from 'vue'
import CodeEditor from './CodeEditor.vue'
import {api} from '../api'

const props=defineProps({preset:Object})
const emit=defineEmits(['loaded'])
const preset=props.preset||{}
const method=ref(preset.method||'GET'), url=ref(preset.url||''), name=ref('')
const runtimeHeaders=preset.required_headers||[]
const headers=ref(JSON.stringify({...Object.fromEntries(runtimeHeaders.map(key=>[key,''])),...preset.headers},null,2))
const body=ref(preset.body||''), saveRequest=ref(!!preset.save_request)
const processor=ref(preset.processor||'none'), outputFile=ref(preset.output_file||'result.csv')
const scripts=reactive({
  python:`import json
import sys
from pathlib import Path
import pandas as pd

source, output = map(Path, sys.argv[1:3])
records = json.loads(source.read_text(encoding="utf-8"))["records"]
pd.DataFrame(records).to_csv(output, index=False, encoding="utf-8-sig")`,
  shell:'set -e\n# 将 gzip 响应解压为表格文件\ngzip -dc -- "$1" > "$2"',
})
if(preset.script&&processor.value!=='none')scripts[processor.value]=preset.script
const format=ref(preset.format||'auto'), encoding=ref(preset.encoding||'utf-8-sig'), sheet=ref(preset.sheet||'')
const busy=ref(false), error=ref('')
const ready=computed(()=>url.value.trim()&&(processor.value==='none'||outputFile.value.trim()&&scripts[processor.value].trim()))
function parseHeaders(){
  let parsed
  try{parsed=JSON.parse(headers.value.trim()||'{}')}catch{throw Error('请求头 JSON 格式不正确')}
  if(!parsed||typeof parsed!=='object'||Array.isArray(parsed)||Object.values(parsed).some(v=>typeof v!=='string'))
    throw Error('请求头须为 JSON 对象，且每个值都是字符串')
  if(runtimeHeaders.some(key=>Object.hasOwn(parsed,key)&&!parsed[key]))
    throw Error('请补充本次请求头的值，或移除不用的请求头')
  return parsed
}
async function download(){
  if(busy.value||!ready.value)return
  busy.value=true;error.value=''
  try{
    const request={url:url.value.trim(),name:name.value,method:method.value,headers:parseHeaders(),
      body:method.value==='POST'?body.value:'',save_request:saveRequest.value,processor:processor.value,
      format:format.value,encoding:encoding.value,sheet:sheet.value}
    if(processor.value!=='none')Object.assign(request,{script:scripts[processor.value],output_file:outputFile.value.trim()})
    const {download_recipe,...dataset}=await api('/flow/sources/download',{method:'POST',body:JSON.stringify(request)})
    emit('loaded',dataset,download_recipe)
  }catch(e){error.value=e.message}finally{busy.value=false}
}
</script>
<template>
  <el-form class="download-source" label-position="top" :disabled="busy" @submit.prevent>
    <el-form-item label="数据文件链接"><el-input v-model="url" aria-label="数据文件链接" placeholder="https://…"/></el-form-item>
    <el-form-item label="请求方法"><el-radio-group v-model="method" aria-label="请求方法">
      <el-radio-button value="GET">GET</el-radio-button><el-radio-button value="POST">POST</el-radio-button>
    </el-radio-group></el-form-item>
    <el-form-item label="请求头（JSON）"><CodeEditor v-model="headers" label="请求头 JSON" language="json" :rows="3" :disabled="busy"/></el-form-item>
    <el-form-item v-if="method==='POST'" label="请求体"><CodeEditor v-model="body" label="请求体" language="plaintext" :rows="4" :disabled="busy"
      :placeholder="preset.require_body?'请重新填写本次请求体':'按原文发送；有请求体时默认 Content-Type 为 application/json'"/></el-form-item>
    <el-checkbox v-model="saveRequest">随流程保存非凭据请求头和请求体</el-checkbox>
    <el-form-item label="下载后前处理"><el-select v-model="processor" aria-label="下载后前处理">
      <el-option label="直接读取" value="none"/><el-option label="Python" value="python"/><el-option label="Shell（Bash）" value="shell"/>
    </el-select></el-form-item>
    <template v-if="processor!=='none'">
      <el-form-item label="前处理脚本"><CodeEditor :key="processor" v-model="scripts[processor]" :language="processor" label="前处理脚本" :rows="8" :disabled="busy"/></el-form-item>
      <p class="muted">脚本在平台本机的临时目录运行。{{processor==='python'?'sys.argv[1]、sys.argv[2]':'$1、$2'}} 分别是下载文件和输出文件路径。</p>
      <el-form-item label="输出文件"><el-input v-model="outputFile" aria-label="输出文件" placeholder="result.csv"/></el-form-item>
    </template>
    <el-form-item label="文件格式"><el-select v-model="format" aria-label="文件格式">
      <el-option v-for="(text,key) in {auto:'按扩展名识别',csv:'CSV',xlsx:'Excel',parquet:'Parquet'}" :key="key" :value="key" :label="text"/>
    </el-select></el-form-item>
    <el-form-item v-if="format==='auto'||format==='csv'" label="CSV 编码"><el-select v-model="encoding" aria-label="CSV 编码"><el-option v-for="e in ['utf-8-sig','utf-8','gb18030']" :key="e" :value="e"/></el-select></el-form-item>
    <el-form-item v-if="format==='auto'||format==='xlsx'" label="Excel 工作表"><el-input v-model="sheet" aria-label="Excel 工作表" placeholder="默认第一张"/></el-form-item>
    <el-form-item label="数据集名称"><el-input v-model="name" aria-label="数据集名称" maxlength="150"/></el-form-item>
    <el-alert v-if="error" type="error" :closable="false" :title="error"/>
    <el-button type="primary" :disabled="!ready" :loading="busy" @click="download">下载数据集</el-button>
  </el-form>
</template>
<style scoped>
.download-source .el-checkbox{margin-bottom:12px}
.download-source :deep(.code-editor){width:100%}
</style>
