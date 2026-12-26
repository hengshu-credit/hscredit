<script setup>
import {computed,inject,onMounted,onScopeDispose,ref,watch} from 'vue'
import {ArrowRight,EditPen,Refresh} from '@element-plus/icons-vue'
import {api} from '../api'
import {assistantJobUrl,canvasPrompt,canvasUrl,flowExamples,useAssistantFlows} from '../assistant-flow'
import {taskStatusType} from '../task-center'

const props=defineProps({dataset:Object,busy:Boolean,ready:Boolean})
const emit=defineEmits(['suggest','open'])
const {rows,loading,error,refresh}=useAssistantFlows(()=>props.dataset,api)
const jobs=inject('platformJobs',ref([]))
const byId=computed(()=>new Map(jobs.value.map(job=>[job.id,job])))
const examples=computed(()=>flowExamples(props.dataset?.kind==='graph'))
const limit=ref(6),search=ref('')
const filtered=computed(()=>rows.value.filter(row=>row.name.toLowerCase().includes(search.value.trim().toLowerCase())))
watch([()=>props.dataset?.id,()=>props.dataset?.revision],()=>{limit.value=6;search.value=''})
watch(search,()=>{limit.value=6})
const report=row=>assistantJobUrl({id:row.job_id,kind:'flow'},row.id)

// 原生 Harness 在独立的进程中保存画布。仅在用户查阅画布目录时刷新摘要。
let timer
function poll(){
  if(!document.hidden&&!loading.value)refresh()
}
onMounted(()=>{
  timer=setInterval(poll,12000)
  document.addEventListener('visibilitychange',poll)
})
onScopeDispose(()=>{
  clearInterval(timer)
  document.removeEventListener('visibilitychange',poll)
})
</script>

<template>
  <section class="assistant-flows" aria-label="流程画布">
    <div class="bar">
      <a href="#flow" @click="emit('open')">画布管理 <el-icon><ArrowRight/></el-icon></a>
      <el-button link :icon="Refresh" :loading="loading" :disabled="!dataset" @click="refresh">刷新画布</el-button>
    </div>
    <p v-if="!dataset" class="muted">请选择数据集查看已保存画布。</p>
    <template v-else>
      <h3>已保存画布 · {{rows.length}}<small>数据版本 {{dataset.revision||1}}</small></h3>
      <p v-if="error" role="alert">{{error}}</p>
      <el-input v-if="rows.length>6||search" v-model="search" clearable placeholder="搜索画布名称" aria-label="搜索画布名称"/>
      <p v-if="!filtered.length&&!error" class="muted">{{loading?'正在读取…':search?'没有匹配的画布。':'当前数据版本还没有已保存的画布。'}}</p>
      <article v-for="row in filtered.slice(0,limit)" :key="row.id">
        <a :href="canvasUrl(row.id)" title="打开画布编辑器" @click="emit('open')">{{row.name}} <el-icon><ArrowRight/></el-icon></a>
        <div class="bar">
          <small>画布 v{{row.revision}} · {{row.node_count}} 个节点 · {{row.edge_count}} 条连线</small>
          <el-tag v-if="byId.has(row.job_id)" :type="taskStatusType(byId.get(row.job_id).status)" size="small">{{byId.get(row.job_id).status}}</el-tag>
        </div>
        <div class="links">
          <a :href="canvasUrl(row.id)" @click="emit('open')">编辑</a>
          <a v-if="report(row)" :href="report(row)" @click="emit('open')">查看任务</a>
          <el-button link :disabled="busy||!ready||!!error" @click="emit('suggest',canvasPrompt(row))">引用到对话</el-button>
        </div>
      </article>
      <el-button v-if="filtered.length>limit" link @click="limit+=6">显示更多画布</el-button>
      <h3>流程示例</h3>
      <p class="muted">{{ready?'选择示例填入草稿，确认后再发送。':'连接助手后可将画布和流程示例加入对话。'}}</p>
      <div class="examples">
        <button v-for="item in examples" :key="item.kind" :title="item.prompt" :disabled="busy||!ready"
          type="button" @click="emit('suggest',item.prompt)"><el-icon><EditPen/></el-icon>{{item.title}}</button>
      </div>
    </template>
  </section>
</template>

<style scoped>
.assistant-flows{min-width:0;min-height:0;flex:1;padding:12px;overflow:auto;overscroll-behavior:contain;overflow-wrap:anywhere;background:var(--surface)}
.bar,.links,h3{display:flex;align-items:center;flex-wrap:wrap;justify-content:space-between;gap:6px}
h3{margin:16px 0 8px;font-size:var(--font-body)}
a,.el-button.is-link{color:var(--accent-text);text-decoration:none;font-size:var(--font-caption)}
a:hover{text-decoration:underline}
article{background:var(--soft);padding:10px;border:1px solid var(--line-soft);margin-top:8px}
article>a{font-size:var(--font-body)}
article .bar{margin-top:4px}
small{color:var(--muted);font-weight:400}
.links{margin-top:6px;justify-content:flex-start;gap:12px}
.links .el-button{margin-left:auto}
.el-button.is-disabled{color:var(--muted)}
p{margin:8px 0}
p[role=alert]{color:var(--danger)}
.examples{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:6px}
.examples button{display:flex;align-items:center;gap:5px;text-align:left;color:var(--text);border:1px solid var(--line-soft);background:var(--soft);padding:7px;font-size:var(--font-caption)}
.examples button:enabled:hover{color:var(--accent-text);background:var(--accent-soft)}
.examples button:disabled{cursor:not-allowed;color:var(--muted)}
</style>
