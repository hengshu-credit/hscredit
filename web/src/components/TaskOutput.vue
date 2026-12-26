<script setup>
import {computed, ref, watch} from 'vue'
import {ArrowDown, ArrowRight, Clock, CopyDocument, Search} from '@element-plus/icons-vue'
import {ElMessage} from 'element-plus'
import {api} from '../api'
import {runningStatuses} from '../exploration'
import TaskElapsed from './TaskElapsed.vue'
import {appendOutput, filterOutput} from '../task-output'

const props=defineProps({job:{type:Object,required:true}, text:{type:String,default:''}})
const active=computed(()=>runningStatuses.includes(props.job.status))

const opened=ref(props.job.status!=='成功'), following=ref(true), box=ref(null)
const query=ref(''), saved=ref(''), loading=ref(false), error=ref(''), retry=ref(0)
const content=computed(()=>props.text||saved.value)
const visible=computed(()=>filterOutput(content.value,query.value))
const searching=computed(()=>!!query.value.trim())
const count=computed(()=>visible.value.trimEnd().split('\n').filter(Boolean).length)
watch(()=>props.job.status,status=>{
  // 完成后给报告留出空间。正在查阅前文时保持阅读位置。
  if(status==='成功'&&following.value&&!searching.value)opened.value=false
  if(status==='失败')opened.value=true
})
// 已完成的历史任务仅在展开时取一次末段，不重启进度轮询。
watch([opened,active,retry,()=>!!props.text],async([show,running],_,cleanup)=>{
  if(!show||running||props.text||saved.value)return
  const controller=new AbortController()
  cleanup(()=>{controller.abort();loading.value=false})
  loading.value=true;error.value=''
  try{
    const {output}=await api('/jobs/'+props.job.id+'/progress?offset=0',{signal:controller.signal})
    if(!controller.signal.aborted)saved.value=appendOutput('',output)
  }catch(e){if(!controller.signal.aborted)error.value=e.message}
  finally{if(!controller.signal.aborted)loading.value=false}
},{immediate:true})
function scrollToEnd(){
  if(box.value&&following.value&&!searching.value)box.value.scrollTop=box.value.scrollHeight
}
watch([visible,opened],scrollToEnd,{flush:'post'})
function onScroll({target}){
  if(!searching.value)following.value=target.scrollHeight-target.scrollTop-target.clientHeight<16
}
function resume(){
  query.value='';following.value=true;scrollToEnd()
}
async function copy(){
  try{
    await navigator.clipboard.writeText(visible.value)
    ElMessage.success('已复制当前显示的输出')
  }catch{ElMessage.error('无法访问剪贴板，请选中输出后手动复制')}
}
const placeholder=computed(()=>loading.value?'正在读取运行输出…':searching.value?'没有匹配的输出':
  !active.value?'该任务没有保留运行输出。':props.job.status==='排队中'?'任务启动后将在这里显示输出。':'等待工作进程输出…')
</script>

<template>
  <div class="task-output">
    <div v-if="active" class="run-progress">
      <strong role="status">{{job.message}}</strong>
      <el-progress :percentage="job.progress||0" :stroke-width="7"/>
    </div>
    <el-alert v-else-if="job.message && job.message!=='任务完成'" :title="job.message" :type="job.status==='失败'?'error':'info'" :closable="false"/>
    <div class="output-heading">
      <button type="button" class="toggle" :aria-expanded="opened" @click="opened=!opened">
        <el-icon><ArrowDown v-if="opened"/><ArrowRight v-else/></el-icon>运行输出
      </button>
      <TaskElapsed class="elapsed" :job="job"><el-icon><Clock/></el-icon></TaskElapsed>
      <div v-if="opened&&content" class="output-tools">
        <el-button v-if="!following||searching" link type="primary" @click="resume">回到最新</el-button>
        <span v-if="searching" class="muted">{{count}} 行匹配</span>
        <el-input v-model="query" aria-label="筛选运行输出" size="small" placeholder="筛选运行输出" clearable :prefix-icon="Search"/>
        <el-button size="small" :icon="CopyDocument" :disabled="!visible" @click="copy">复制</el-button>
      </div>
    </div>
    <template v-if="opened">
      <div v-if="error" role="alert">{{error}} <el-button link type="primary" @click="retry++">重新读取</el-button></div>
      <pre v-else ref="box" tabindex="0" aria-label="运行输出" @scroll="onScroll">{{visible||placeholder}}</pre>
    </template>
  </div>
</template>
<style scoped>
.task-output{container-type:inline-size;min-width:0}
.run-progress{padding-bottom:8px;overflow-wrap:anywhere}
.run-progress .el-progress{margin-top:6px}
.run-progress :deep(.el-progress__text){min-width:40px;text-align:right;font-variant-numeric:tabular-nums}
.output-heading,.output-tools,.elapsed,.toggle{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.output-heading{border-top:1px solid var(--line-soft);padding-top:10px;min-height:36px;gap:8px 18px}
.el-alert+.output-heading{margin-top:10px}
.toggle{border:0;background:none;padding:2px 0;font-weight:600;color:var(--text)}
.toggle:hover,.toggle .el-icon{color:var(--accent-text)}
.elapsed{font-size:var(--font-caption);font-variant-numeric:tabular-nums;color:var(--muted);gap:5px}
.output-tools{margin-left:auto}
.output-tools .el-input{width:190px}
pre{margin:8px 0 0;background:var(--soft);border:1px solid var(--line-soft);border-radius:var(--radius);padding:10px 12px;max-height:210px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font:var(--font-body)/1.7 var(--code-font);color:var(--text);overscroll-behavior:contain}
@container(max-width:620px){
  .output-tools{width:100%}
  .output-tools .el-input{flex:1 1 110px}
  .elapsed{margin-left:auto}
}
</style>
