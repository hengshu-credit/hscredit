<script setup>
import {computed,ref} from 'vue'
import DatasetImport from './DatasetImport.vue'
import FilePickerButton from './FilePickerButton.vue'
import {api} from '../api'
const props=defineProps({op:String,datasets:Array,nodeId:String,boundId:String,preset:Object})
const emit=defineEmits(['loaded'])
const open=ref(true), nested=ref(false), busy=ref(false), error=ref('')
const asset=ref(props.boundId||''), builtin=ref(props.preset?.builtin||'hscredit_dataset'),file=ref(null),trusted=ref(false)
const url=ref(props.preset?.url||''),format=ref(props.preset?.format||'auto'),name=ref(''),encoding=ref(props.preset?.encoding||'utf-8-sig'),sheet=ref(props.preset?.sheet||'')
const choices={hscredit_dataset:'衡枢现金贷样例',germancredit:'德国信用数据',titanic:'泰坦尼克生存数据',iris:'鸢尾花数据'}
const ready=computed(()=>({pandas_frame:asset.value,load_pickle:file.value&&trusted.value,load_datasets:builtin.value,download_table:url.value.trim()})[props.op])
const locked=computed(()=>props.op==='query_database'?'database':'file')
function loaded(d,recipe){emit('loaded',props.nodeId,d,recipe)}
async function read(){
  busy.value=true;error.value=''
  try{
    let d
    if(props.op==='pandas_frame')d=await api('/datasets/'+encodeURIComponent(asset.value))
    else if(props.op==='load_pickle'){
      const body=new FormData();body.append('file',file.value);body.append('trusted',String(trusted.value));body.append('name',name.value)
      d=await api('/flow/sources/pickle',{method:'POST',body})
    }else if(props.op==='load_datasets')d=await api('/flow/sources/builtin/'+builtin.value,{method:'POST'})
    else d=await api('/flow/sources/download',{method:'POST',body:JSON.stringify({url:url.value,format:format.value,name:name.value,encoding:encoding.value,sheet:sheet.value})})
    let recipe={}
    if(props.op==='load_pickle')recipe={filename:file.value.name}
    if(props.op==='load_datasets')recipe={builtin:builtin.value}
    if(props.op==='download_table'){
      const link=new URL(url.value)
      recipe={url:link.search||link.hash?'':link.href,format:format.value,encoding:encoding.value,sheet:sheet.value}
    }
    loaded(d,recipe)
  }catch(e){error.value=e.message}finally{busy.value=false}
}
</script>
<template>
  <DatasetImport embedded v-if="op==='query_database'||nested" v-model="open" :locked-source="locked" :preset="preset" :draft-key="boundId?'flow-import/'+boundId:'flow-import/node/'+nodeId"
    @imported="loaded"/>
  <el-button v-if="nested" link @click="nested=false;open=true">返回已注册数据集</el-button>
  <div v-if="op!=='query_database'&&!nested">
    <el-form label-position="top" :disabled="busy" @submit.prevent>
      <template v-if="op==='pandas_frame'"><el-form-item label="已注册 DataFrame"><el-select v-model="asset" filterable aria-label="已注册 DataFrame">
        <el-option v-for="d in datasets" :key="d.id" :value="d.id" :label="d.name"/></el-select></el-form-item>
        <p class="muted">Notebook 中可用 <code>server.add_dataset(df, name)</code> 注册内存数据，也可在此读取表格文件。</p>
        <el-button @click="nested=true">读取 CSV / Excel / Parquet</el-button></template>
      <el-form-item v-if="op==='load_datasets'" label="内置数据集"><el-select v-model="builtin" aria-label="内置数据集"><el-option v-for="(text,key) in choices" :key="key" :value="key" :label="text"/></el-select></el-form-item>
      <template v-if="op==='load_pickle'"><el-form-item label="DataFrame 文件"><FilePickerButton v-model="file" label="选择 Pickle 文件" :disabled="busy"/></el-form-item>
        <el-checkbox v-model="trusted">我确认此 pickle 来自可信来源</el-checkbox><p class="muted">反序列化可执行文件中的代码，仅允许在本机导入可信 DataFrame。</p></template>
      <template v-if="op==='download_table'"><el-form-item label="数据文件链接"><el-input v-model="url" aria-label="数据文件链接" placeholder="https://…"/></el-form-item>
        <el-form-item label="文件格式"><el-select v-model="format" aria-label="文件格式"><el-option v-for="(text,key) in {auto:'按扩展名识别',csv:'CSV',xlsx:'Excel',parquet:'Parquet'}" :key="key" :label="text" :value="key"/></el-select></el-form-item>
        <el-form-item v-if="format==='csv'||format==='auto'" label="CSV 编码"><el-select v-model="encoding"><el-option v-for="e in ['utf-8-sig','utf-8','gb18030']" :key="e" :value="e"/></el-select></el-form-item>
        <el-form-item v-if="format==='xlsx'||format==='auto'" label="Excel 工作表"><el-input v-model="sheet" placeholder="默认第一张"/></el-form-item></template>
      <el-form-item v-if="['load_pickle','download_table'].includes(op)" label="数据集名称"><el-input v-model="name" maxlength="150"/></el-form-item>
    </el-form>
    <el-alert v-if="error" type="error" :closable="false" :title="error"/>
    <el-button type="primary" :disabled="!ready" :loading="busy" @click="read">读取并绑定</el-button>
  </div>
</template>
