<script setup>
import {computed,inject,ref} from 'vue'
import {ArrowRight,Loading} from '@element-plus/icons-vue'
import {taskModule,taskName,taskStatusType,taskUrl} from '../task-center'
import {featureBinValue} from '../report-columns'
import DataTable from './DataTable.vue'

const props=defineProps({call:Object,local:Boolean,waiting:Boolean})
const emit=defineEmits(['open'])
const jobs=inject('platformJobs')
const title={hscredit_fields:'查询字段',hscredit_target:'标签分布',hscredit_binning:'分箱统计',
  hscredit_submit_job:'提交任务',hscredit_job:'查询任务',hscredit_skills:'查询技能',hscredit_run_skill:'调用技能'}
const expanded=ref(props.local)
const finished=computed(()=>'result' in props.call)
const job=computed(()=>props.call.result?.job_id&&jobs.value.find(row=>row.id===props.call.result.job_id))
const rows=computed(()=>Object.entries(props.call.result||{}).filter(([key])=>key!=='job_id'&&(!job.value||!['状态','进度'].includes(key))))
const table=value=>Array.isArray(value)&&value.length&&value.every(row=>row&&typeof row==='object'&&!Array.isArray(row))
// 字典中文名、标签用途等可选列可能只在后面的行出现。
const columns=value=>[...new Set(value.flatMap(row=>Object.keys(row)))].map(key=>({key,label:key}))
</script>

<template>
  <section class="tool-call">
    <button type="button" :aria-expanded="expanded" @click="expanded=!expanded">
      <el-icon class="chevron"><ArrowRight/></el-icon>
      {{title[call.name]||call.name}}
      <small v-if="call.error" class="failed">调用失败</small>
      <small v-else-if="finished" class="complete">已返回</small>
      <small v-else-if="waiting"><el-icon class="is-loading"><Loading/></el-icon> 正在调用</small>
      <small v-else>未收到结果</small>
    </button>
    <div v-if="expanded||call.error" class="tool-result">
      <details v-if="call.args"><summary>调用参数 · {{call.name}}</summary><pre>{{JSON.stringify(call.args,null,2)}}</pre></details>
      <template v-for="[key,value] in rows" :key="key">
        <DataTable v-if="table(value)" :rows="value" :column-groups="columns(value)" :show-tools="false" :format-value="featureBinValue" compact continuous :height="240"/>
        <div v-else class="result-item"><span>{{key}}</span><strong>{{Array.isArray(value)?value.join('、')||'—':featureBinValue(key,value)}}</strong></div>
      </template>
    </div>
    <div v-if="job" class="task">
      <el-tag :type="taskStatusType(job.status)" size="small">{{job.status}}</el-tag>
      <a :href="taskUrl(taskModule(job),job.id)" @click="emit('open')">查看{{taskName(job)}}任务 <el-icon><ArrowRight/></el-icon></a>
    </div>
    <small v-else-if="call.result?.job_id">任务编号 {{call.result.job_id}}</small>
  </section>
</template>

<style scoped>
.tool-call{border:1px solid var(--border);margin-block:8px;font-size:var(--font-caption);color:var(--text)}
.tool-call>button,.task,.result-item{display:flex;align-items:center;gap:7px;padding:8px 10px}
.tool-call>button{width:100%;color:inherit;background:var(--soft);border:0;text-align:left}
.tool-call>button:hover{background:var(--hover)}
.tool-call>button[aria-expanded=true] .chevron{transform:rotate(90deg)}
.tool-call small{margin-left:auto;color:var(--muted)}
.tool-call>.task,.tool-call>small{padding:8px 10px;display:flex;flex-wrap:wrap}
.tool-call .failed{color:var(--danger)}
.tool-call .complete{color:var(--success)}
.tool-result{padding:8px 10px;overflow-wrap:anywhere}
.result-item{justify-content:space-between;align-items:flex-start;padding:4px 0}
.result-item span{flex:none;color:var(--muted)}
summary{color:var(--muted);cursor:pointer}
pre{white-space:pre-wrap;max-height:156px;overflow:auto;background:var(--soft);padding:8px;font:inherit}
.task a{display:inline-flex;align-items:center;color:var(--accent-text)}
</style>
