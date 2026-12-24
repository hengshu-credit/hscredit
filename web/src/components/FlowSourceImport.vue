<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {computed,ref,watch} from 'vue'
import DatasetImport from './DatasetImport.vue'
import FilePickerButton from './FilePickerButton.vue'
import FlowDownloadSource from './FlowDownloadSource.vue'
import GraphDatasetImport from './GraphDatasetImport.vue'
import {api} from '../api'
const {datasetLabel}=useDatasetLabels()
const props=defineProps({op:String,datasets:Array,nodeId:String,boundId:String,boundRevision:Number,boundName:String,preset:Object})
const emit=defineEmits(['loaded','created'])
const open=ref(true), nested=ref(false), busy=ref(false), error=ref('')
const builtin=ref(props.preset?.builtin||'hscredit_dataset'),file=ref(null),trusted=ref(false)
const name=ref('')
watch(file,()=>{trusted.value=false})
const choices={hscredit_full:'衡枢现金贷 · 全量字段（8,516 列）',hscredit_dataset:'衡枢现金贷 · 演示字段（88 列）',germancredit:'德国信用数据',titanic:'泰坦尼克生存数据',iris:'鸢尾花数据'}
const ready=computed(()=>props.op==='load_pickle'?file.value&&trusted.value:builtin.value)
const locked=computed(()=>props.op==='query_database'?'database':'file')
const snapshotKey=d=>d.id+'/'+(d.revision||1)
const boundKey=computed(()=>props.boundId?props.boundId+'/'+(props.boundRevision||1):'')
const historicalBinding=computed(()=>boundKey.value&&!props.datasets.some(d=>snapshotKey(d)===boundKey.value))
function selectDataset(key){
  const selected=props.datasets.find(d=>snapshotKey(d)===key)
  if(selected)emit('loaded',props.nodeId,selected,{})
}
function loaded(d,recipe){
  emit('loaded',props.nodeId,d,recipe)
  emit('created')
}
async function read(){
  busy.value=true;error.value=''
  try{
    let d
    if(props.op==='load_pickle'){
      const body=new FormData();body.append('file',file.value);body.append('trusted',String(trusted.value));body.append('name',name.value)
      d=await api('/flow/sources/pickle',{method:'POST',body})
    }else d=await api('/flow/sources/builtin/'+builtin.value,{method:'POST'})
    let recipe={}
    if(props.op==='load_pickle')recipe={filename:file.value.name}
    if(props.op==='load_datasets')recipe={builtin:builtin.value}
    loaded(d,recipe)
  }catch(e){error.value=e.message}finally{busy.value=false}
}
</script>
<template>
  <DatasetImport embedded v-if="op==='query_database'||nested" v-model="open" :locked-source="locked" :preset="preset" :draft-key="boundId?'flow-import/'+boundId:'flow-import/node/'+nodeId"
    @imported="loaded"/>
  <el-button v-if="nested" link @click="nested=false;open=true">返回已注册数据集</el-button>
  <FlowDownloadSource v-if="op==='download_table'" :preset="preset" @loaded="loaded"/>
  <div v-else-if="op==='graph_dataset'">
    <el-form-item label="已注册图快照"><el-select :model-value="boundKey" filterable aria-label="已注册图快照" @change="selectDataset">
      <el-option v-if="historicalBinding" :value="boundKey" :label="boundName+' · v'+boundRevision" disabled/>
      <el-option v-for="d in datasets.filter(d=>d.kind==='graph')" :key="d.id" :value="snapshotKey(d)" :label="datasetLabel(d)+' · v'+d.revision"/>
    </el-select></el-form-item>
    <GraphDatasetImport @imported="d=>loaded(d,{})"/>
  </div>
  <div v-else-if="op!=='query_database'&&!nested">
    <el-form label-position="top" :disabled="busy" @submit.prevent>
      <template v-if="op==='pandas_frame'"><el-form-item label="已注册 DataFrame"><el-select :model-value="boundKey" filterable aria-label="已注册 DataFrame" @change="selectDataset">
        <el-option v-if="historicalBinding" :value="boundKey" :label="(boundName||'已绑定快照')+' · v'+(boundRevision||1)" disabled/>
        <el-option v-for="d in datasets.filter(d=>d.kind!=='graph')" :key="d.id" :value="snapshotKey(d)" :label="datasetLabel(d)+' · v'+(d.revision||1)"/></el-select></el-form-item>
        <p class="muted">Notebook 中可用 <code>server.add_dataset(df, name)</code> 注册内存数据，也可在此读取表格文件。</p>
        <el-button @click="nested=true">读取 CSV / Excel / Parquet</el-button></template>
      <el-form-item v-if="op==='load_datasets'" label="内置数据集"><el-select v-model="builtin" aria-label="内置数据集"><el-option v-for="(text,key) in choices" :key="key" :value="key" :label="text"/></el-select></el-form-item>
      <template v-if="op==='load_pickle'"><el-form-item label="DataFrame 文件"><FilePickerButton v-model="file" label="选择 Pickle 文件" :disabled="busy"/></el-form-item>
        <el-checkbox v-model="trusted">我确认此 pickle 来自可信来源</el-checkbox><p class="muted">反序列化可执行文件中的代码，仅允许在本机导入可信 DataFrame。</p></template>
      <el-form-item v-if="op==='load_pickle'" label="数据集名称"><el-input v-model="name" maxlength="150"/></el-form-item>
    </el-form>
    <el-alert v-if="error" type="error" :closable="false" :title="error"/>
    <el-button v-if="op!=='pandas_frame'" type="primary" :disabled="!ready" :loading="busy" @click="read">{{op==='load_pickle'?'导入 Pickle 文件':'导入内置数据集'}}</el-button>
  </div>
</template>
