<script setup>
import {ref, shallowRef, watch} from 'vue'
import FlowCanvas from './FlowCanvas.vue'
import {normalizeCanvas} from '../flow-graph'
import {api} from '../api'
import {flowReportUrl} from '../task-center'

const props=defineProps({row:{type:Object,required:true}})
const emit=defineEmits(['close'])
const saved=shallowRef(null), catalog=shallowRef(null), graph=shallowRef(null), board=ref()
const error=ref(''), retry=ref(0)
watch([()=>props.row.id,retry],async([id],_,onCleanup)=>{
  const controller=new AbortController()
  onCleanup(()=>controller.abort())
  graph.value=null
  saved.value=null
  error.value=''
  try{
    const options={signal:controller.signal}
    const [record,operators]=await Promise.all([api('/flows/'+id,options),api('/flow/operators',options)])
    if(controller.signal.aborted)return
    const data=normalizeCanvas(record.graph,operators)
    if(data.nodes.some(node=>!operators[node.op]))throw Error('画布包含当前平台无法识别的算子')
    catalog.value=operators
    saved.value=record
    graph.value=data
  }catch(e){if(!controller.signal.aborted)error.value=e.message}
},{immediate:true})
</script>
<template>
  <el-dialog :model-value="true" title="查看画布" width="min(1100px,95vw)" append-to-body @opened="board?.fit()" @close="emit('close')">
    <div class="preview-heading">
      <strong>{{saved?.name||row.name}}</strong>
      <span v-if="saved" class="muted">v{{saved.revision}} · {{graph.nodes.length}} 个节点 · {{graph.edges.length}} 条连线</span>
    </div>
    <el-alert v-if="error" :title="error" type="error" :closable="false"><el-button link @click="retry++">重新读取</el-button></el-alert>
    <p v-else-if="!graph" class="muted" role="status">正在读取画布…</p>
    <div v-else-if="graph.nodes.length" class="preview-surface"><FlowCanvas ref="board" :initial="graph" :catalog="catalog" read-only/></div>
    <el-empty v-else description="画布还没有节点"/>
    <template #footer>
      <el-button v-if="graph?.nodes.length" @click="board?.fit()">适应画布</el-button>
      <el-button v-if="saved?.job_id" tag="a" :href="flowReportUrl(saved.job_id,'#flow')">报告</el-button>
      <el-button @click="emit('close')">关闭</el-button>
    </template>
  </el-dialog>
</template>
<style scoped>
.preview-heading{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:12px;overflow-wrap:anywhere}
.preview-surface{position:relative;height:clamp(220px,55dvh,600px);border:1px solid var(--border);--flow-palette-seed:var(--accent)}
</style>
