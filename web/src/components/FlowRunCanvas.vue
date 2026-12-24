<script setup>
import {computed, ref, shallowRef, watch} from 'vue'
import FlowCanvas from './FlowCanvas.vue'
import {api} from '../api'
import {normalizeCanvas} from '../flow-graph'
import {runningStatuses} from '../exploration'

const props=defineProps({graph:Object, operators:Object, sourceNames:Object, status:String, execution:Object})
const catalog=shallowRef(null), error=ref(''), retry=ref(0), board=ref()
watch([()=>props.operators,retry],async ([operators],_,onCleanup)=>{
  if(operators){catalog.value=operators;return}
  const controller=new AbortController()
  onCleanup(()=>controller.abort())
  error.value=''
  try{
    const result=await api('/flow/operators',{signal:controller.signal})
    if(!controller.signal.aborted)catalog.value=result
  }catch(e){if(!controller.signal.aborted)error.value=e.message}
},{immediate:true})
const snapshot=computed(()=>catalog.value && normalizeCanvas(props.graph,catalog.value))
const nodeStates=computed(()=>{
  const completed=new Set(props.execution?.completed)
  const connected=new Set(props.graph.edges.flatMap(e=>[e.source,e.target]))
  const states={}
  for(const n of props.graph.nodes){
    let state='待运行'
    if(n.op==='label_definition'&&!connected.has(n.id))state='未参与'
    else if(completed.has(n.id)||props.status==='成功')state='已完成'
    else if(n.id===props.execution?.current)state=props.status
    else if(!runningStatuses.includes(props.status))state=props.execution?'未运行':'无记录'
    states[n.id]=state
  }
  return states
})
</script>

<template>
  <div class="flow-run">
    <header><h3>运行画布</h3><el-button v-if="snapshot" link @click="board?.fit()">适应画布</el-button></header>
    <el-alert v-if="error" :title="error" type="error" :closable="false"><el-button link @click="retry++">重新读取</el-button></el-alert>
    <div v-else class="run-surface">
      <FlowCanvas v-if="snapshot" ref="board" :initial="snapshot" :catalog="catalog" :node-states="nodeStates" :source-names="sourceNames"
        :running="runningStatuses.includes(status)" read-only/>
      <span v-else class="muted" role="status">正在读取运行画布…</span>
    </div>
  </div>
</template>

<style scoped>
.flow-run header{display:flex;align-items:center;justify-content:space-between}
.run-surface{position:relative;height:clamp(260px,46dvh,550px);border:1px solid var(--border);--flow-palette-seed:var(--accent)}
</style>
