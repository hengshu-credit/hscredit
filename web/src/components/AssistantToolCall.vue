<script setup>
import {computed,inject,ref} from 'vue'
import {ArrowRight,Loading} from '@element-plus/icons-vue'
import {taskName,taskStatusType} from '../task-center'
import {assistantJobUrl,canvasUrl,flowTools} from '../assistant-flow'
import {featureBinValue} from '../report-columns'
import DataTable from './DataTable.vue'
import AssistantGuideTopic from './AssistantGuideTopic.vue'

const props=defineProps({call:Object,local:Boolean,waiting:Boolean})
const emit=defineEmits(['open'])
const jobs=inject('platformJobs')
const title={hscredit_guide:'查询使用指南',hscredit_fields:'查询字段',hscredit_target:'标签分布',hscredit_binning:'分箱统计',
  hscredit_submit_job:'提交任务',hscredit_job:'查询任务',hscredit_skills:'查询技能',hscredit_run_skill:'调用技能'}
const expanded=ref(props.local)
const finished=computed(()=>'result' in props.call)
const job=computed(()=>props.call.result?.job_id&&jobs.value.find(row=>row.id===props.call.result.job_id))
const editor=computed(()=>!props.call.error&&canvasUrl(props.call.result?.flow_id))
const report=computed(()=>!props.call.error&&props.call.name.startsWith('hscredit_flow_')&&assistantJobUrl({kind:'flow',id:props.call.result?.job_id},props.call.result?.flow_id))
const canvases=computed(()=>props.call.name==='hscredit_flow_list'&&Array.isArray(props.call.result?.画布)
  ?props.call.result.画布.filter(row=>canvasUrl(row?.flow_id)):[])
const rows=computed(()=>Object.entries(props.call.result||{}).filter(([key])=>key!=='job_id'&&(!job.value||!['状态','进度'].includes(key))))
const table=value=>Array.isArray(value)&&value.length&&value.every(row=>row&&typeof row==='object'&&!Array.isArray(row))
// 字典中文名、标签用途等可选列可能只在后面的行出现。
const columns=value=>[...new Set(value.flatMap(row=>Object.keys(row)))].map(key=>({key,label:key}))
</script>

<template>
  <section class="tool-call">
    <button type="button" :aria-expanded="expanded" @click="expanded=!expanded">
      <el-icon class="chevron"><ArrowRight/></el-icon>
      {{title[call.name]||flowTools[call.name]?.[0]||call.name}}
      <small v-if="call.error" class="failed">调用失败</small>
      <small v-else-if="finished" class="complete">已返回</small>
      <small v-else-if="waiting"><el-icon class="is-loading"><Loading/></el-icon> 正在调用</small>
      <small v-else>未收到结果</small>
    </button>
    <div v-if="expanded||call.error" class="tool-result">
      <details v-if="call.args"><summary>调用参数 · {{call.name}}</summary><pre>{{JSON.stringify(call.args,null,2)}}</pre></details>
      <template v-for="[key,value] in rows" :key="key">
        <div v-if="key==='画布'&&canvases.length" class="canvas-links">
          <a v-for="item in canvases" :key="item.flow_id" :href="canvasUrl(item.flow_id)" @click="emit('open')">
            {{item.名称}} · v{{item.revision}} <el-icon><ArrowRight/></el-icon>
          </a>
        </div>
        <details v-else-if="key==='graph'"><summary>画布节点与连线</summary><pre>{{JSON.stringify(value,null,2)}}</pre></details>
        <template v-else-if="call.name==='hscredit_guide'&&key==='主题'&&table(value)">
          <AssistantGuideTopic v-for="item in value" :key="item.名称" :page="item.页面" :topic="{title:item.名称,what:item.是什么,
            why:item.为什么,steps:item.怎么做,demo:item.演示,api:item.Python接口,python:item.Python示例}"/>
        </template>
        <div v-else-if="call.name==='hscredit_guide'&&key==='接口'&&value">
          <strong>{{value.名称}}</strong>
          <pre v-if="value.签名">{{value.签名}}</pre>
          <p>{{value.说明}}</p>
        </div>
        <DataTable v-else-if="table(value)" :rows="value" :column-groups="columns(value)" :show-tools="false" :format-value="featureBinValue" compact continuous :height="240"/>
        <div v-else class="result-item"><span>{{key}}</span><strong>{{Array.isArray(value)?value.join('、')||'—':featureBinValue(key,value)}}</strong></div>
      </template>
    </div>
    <div v-if="editor" class="task">
      <a :href="editor" @click="emit('open')">打开画布编辑器 <el-icon><ArrowRight/></el-icon></a>
      <span v-if="call.result.revision">画布 v{{call.result.revision}}</span>
    </div>
    <div v-if="job" class="task">
      <el-tag :type="taskStatusType(job.status)" size="small">{{job.status}}</el-tag>
      <a :href="assistantJobUrl(job,call.result.flow_id)" @click="emit('open')">查看{{taskName(job)}}任务 <el-icon><ArrowRight/></el-icon></a>
    </div>
    <div v-else-if="report" class="task"><a :href="report" @click="emit('open')">查看流程任务 <el-icon><ArrowRight/></el-icon></a></div>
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
.guide-topic{padding-block:10px;border-top:1px solid var(--line-soft)}
.result-item{justify-content:space-between;align-items:flex-start;padding:4px 0}
.result-item span{flex:none;color:var(--muted)}
summary{color:var(--muted);cursor:pointer}
pre{white-space:pre-wrap;max-height:156px;overflow:auto;background:var(--soft);padding:8px;font:inherit}
.task a{display:inline-flex;align-items:center;color:var(--accent-text)}
.canvas-links{display:grid;gap:5px}
.canvas-links a{color:var(--accent-text)}
</style>
