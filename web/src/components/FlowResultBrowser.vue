<script setup>
import {computed,ref,watch} from 'vue'
import {Search,Aim} from '@element-plus/icons-vue'
import {resultEntries} from '../flow-results'
import FlowNodeResult from './FlowNodeResult.vue'

const props=defineProps({graph:Object,catalog:Object,job:Object,locatable:Boolean})
const emit=defineEmits(['locate'])
const opened=ref(false),query=ref(''),selected=ref(null)
const entries=computed(()=>resultEntries(props.graph,props.catalog,props.job))
const visible=computed(()=>{
  const text=query.value.trim().toLowerCase()
  return text?entries.value.filter(({name,category,output})=>
    [name,category,...output.files||[],...output.tables||[]].some(v=>v?.toLowerCase().includes(text))):entries.value
})
const current=computed(()=>visible.value.find(e=>e.id===selected.value)||visible.value[0])
function open(id){
  query.value=''
  selected.value=id??entries.value[0]?.id
  opened.value=true
}
watch(()=>props.job.id,()=>{opened.value=false})
defineExpose({open})
</script>
<template>
  <el-dialog v-model="opened" title="运行结果" width="min(940px,95vw)" append-to-body destroy-on-close>
    <div class="result-browser">
      <div class="result-nav">
        <el-input v-model="query" :prefix-icon="Search" aria-label="搜索运行结果" placeholder="搜索节点、表或文件" clearable/>
        <nav aria-label="按节点查看结果">
          <button v-for="item in visible" :key="item.id??'files'" type="button" :aria-pressed="current.id===item.id" @click="selected=item.id">
            <span>{{item.number?item.number+' · ':''}}{{item.name}}</span>
            <small>{{item.output.files?.length?item.output.files.length+' 个文件':item.output.tables?.length?item.output.tables.length+' 张表':'运行摘要'}}</small>
          </button>
        </nav>
      </div>
      <div v-if="current" :key="current.id" class="result-detail">
        <header><h3>{{current.name}}</h3>
          <el-button v-if="locatable&&current.id" link type="primary" :icon="Aim" @click="opened=false;emit('locate',current.id)">定位节点</el-button>
        </header>
        <FlowNodeResult :node-id="current.id" :job="job" :output="current.output"/>
      </div>
      <p v-else class="muted" role="status">{{query?'没有匹配的节点、表或文件':'此任务未记录节点结果。'}}</p>
    </div>
  </el-dialog>
</template>
<style scoped>
.result-browser{display:grid;grid-template-columns:minmax(180px,28%) minmax(0,1fr);gap:18px;height:min(62dvh,590px);grid-template-rows:minmax(0,1fr)}
.result-nav{display:flex;min-height:0;flex-direction:column;gap:10px;border-right:1px solid var(--border);padding-right:12px}
.result-nav nav,.result-detail{overflow:auto;overscroll-behavior:contain}
.result-nav button{display:grid;gap:3px;width:100%;text-align:left;cursor:pointer;padding:10px;color:var(--text);border:0;border-radius:var(--radius);background:transparent;overflow-wrap:anywhere;font:inherit}
.result-nav button:hover{background:var(--soft)}
.result-nav button[aria-pressed=true]{color:var(--accent-text);background:var(--accent-soft)}
.result-nav small{color:var(--muted)}
.result-detail{padding-right:8px}
.result-detail header{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:14px}
.result-detail h3{margin:0;overflow-wrap:anywhere}
@media(max-width:650px){
  .result-browser{grid-template-columns:minmax(0,1fr);grid-template-rows:auto minmax(0,1fr);height:68dvh;gap:12px}
  .result-nav{border:0;padding:0}
  .result-nav nav{display:flex}
  .result-nav button{width:max-content;flex:none;max-width:200px}
}
</style>
