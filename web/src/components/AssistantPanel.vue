<script setup>
import {computed,inject,nextTick,ref,watch} from 'vue'
import {Delete,Loading,Plus,Promotion,Refresh} from '@element-plus/icons-vue'
import {assistantChat} from '../api'
import {useAssistant} from '../assistant'
import {flowExamples} from '../assistant-flow'
import AssistantQuick from './AssistantQuick.vue'
import AssistantToolCall from './AssistantToolCall.vue'

const props=defineProps({visible:Boolean,sidebarTools:Boolean,dataset:Object,models:Object,config:Object,loading:Boolean})
const emit=defineEmits(['open','manage','refresh','guide'])
const {choices,active,current,create,remove,busy,send,cancel,storageError}=useAssistant(()=>props.dataset,assistantChat,inject('refreshTaskList'))
const log=ref(null),writer=ref(null),mode=ref('')
const bound=computed(()=>!!props.dataset?.id)
const graph=computed(()=>props.dataset?.kind==='graph')
const quick=[['fields','查询字段'],['target','标签分布'],['binning','分箱统计'],['select','IV 筛选'],['rule','规则评估'],['model','模型训练']]
const examples=[
  '检查数据集的字段和标签分布，提示可能的标签泄漏。',
  '帮我选择一个贷前变量，做分箱分析并解读坏样本率和 IV。',
  '帮我设计逻辑回归与评分卡的对比实验，先确认标签和训练特征。',
  flowExamples(false).find(item=>item.kind==='compare').prompt,
]
const graphExamples=flowExamples(true).map(item=>item.prompt)
const guideExamples=[
  'HSCredit 和 Web 平台分别能做什么？第一次使用从哪里开始？',
  '为什么要做分箱？请演示怎样查看每箱的坏样本率，不运行任务。',
  '请用一小段 Python 示例说明如何计算 KS 和 AUC，解释这两个指标的区别。',
]
const prompts=computed(()=>!bound.value?guideExamples:graph.value?graphExamples:examples)
const privacy=computed(()=>{
  if(!bound.value)return '对话和查询结果会发送给配置的模型。'
  if(!props.config?.ready)return '快捷工具仅在本地运行。'
  return '对话、工具返回的字段名和汇总会发送给配置的模型。快捷工具仅在本地运行。'
})
function scroll(force=false){
  const box=log.value
  if(!box||(!force&&box.scrollHeight-box.clientHeight-box.scrollTop>56))return
  nextTick(()=>{box.scrollTop=box.scrollHeight})
}
watch(()=>props.visible,open=>{if(open)scroll(true)})
watch(active,()=>{mode.value='';scroll(true)})
watch(mode,value=>{if(value)scroll(true)})
watch(()=>{
  const turn=current.value.turns.at(-1)
  return [turn?.reply,turn?.calls.length,turn?.calls.at(-1)?.result,busy.value]
},()=>scroll())
function suggest(text){
  mode.value=''
  current.value.draft=text
  nextTick(()=>writer.value?.focus())
}
function run(prompt,tool){
  mode.value=''
  send(prompt,tool)
  scroll(true)
}
function submit(){
  const prompt=current.value.draft.trim()
  if(prompt&&props.config?.ready&&!busy.value)run(prompt)
}
function enter(event){
  if(event.isComposing||event.shiftKey)return
  event.preventDefault()
  submit()
}
defineExpose({
  busy,suggest,
  quick(key){mode.value=key;scroll(true)},
  query(jobId){run('查询任务 · '+jobId.slice(0,8),{name:'hscredit_job',arguments:{job_id:jobId}})},
  quote(text){
    const draft=[current.value.draft,text].filter(Boolean).join('\n\n')
    if(draft.length>12000)throw new Error('引用后超出输入长度，请缩短草稿后重试。')
    suggest(draft)
  },
})
</script>

<template>
  <section class="local-assistant" aria-label="本地工具与备用对话">
    <div class="context">
      <div class="service">
        <span><i :class="{ready:config?.ready}"/>DeepSeek Harness{{config?.ready?' · '+config.model:''}}</span>
        <el-button link :icon="Refresh" :loading="loading" :disabled="busy" @click="emit('refresh')">刷新配置</el-button>
      </div>
      <p v-if="storageError" role="alert" class="problem">{{storageError}}</p>
      <p v-if="config&&!config.ready" role="status" class="muted">{{config.message}}</p>
      <div v-if="bound||config?.ready||current.turns.length" class="sessions">
        <el-select v-model="active" aria-label="当前会话" :disabled="busy" placeholder="选择会话">
          <el-option v-for="s in choices" :key="s.id" :value="s.id" :label="s.turns[0]?.prompt.slice(0,40)||'新会话'"/>
        </el-select>
        <el-button text :icon="Plus" :disabled="busy||(!current.turns.length&&!current.draft)" @click="create">新会话</el-button>
        <el-popconfirm title="清除此会话？已提交的任务将保留。" confirm-button-text="清除" cancel-button-text="取消" @confirm="remove">
          <template #reference><el-button text :icon="Delete" aria-label="清除当前会话" :disabled="busy||(!current.turns.length&&!current.draft)"/></template>
        </el-popconfirm>
      </div>
    </div>
    <div ref="log" class="chat-log" aria-label="助手会话">
      <div v-if="!current.turns.length&&!mode" class="intro">
        <h3>{{bound?'从当前数据集开始分析':'了解 HSCredit 和 Web 平台'}}</h3>
        <template v-if="!bound">
          <p class="muted">无需数据集即可查看指南和示例。分析自己的数据时，请先选择或导入数据集。</p>
          <el-button type="primary" @click="emit('guide')">查看使用指南</el-button>
          <el-button @click="emit('manage')">前往数据管理</el-button>
        </template>
        <p v-else-if="graph" class="muted">图数据集 · 可查阅使用指南、操作流程画布。切换为表格数据集可使用快捷工具。</p>
        <p v-else class="muted">{{dataset.rows.toLocaleString()}} 行 · {{dataset.columns.length.toLocaleString()}} 个字段 · 会话仅在当前标签页保留</p>
        <template v-if="config?.ready">
          <button v-for="text in prompts" :key="text" type="button" class="example" @click="suggest(text)">{{text}}</button>
        </template>
        <p v-else-if="config&&bound&&!graph">选择本地快捷工具，可直接计算分箱、筛选特征、评估规则或提交训练任务。</p>
      </div>
      <article v-for="(turn,index) in current.turns" :key="current.id+'-'+index">
        <div class="question">{{turn.prompt}}</div>
        <small>{{turn.local?'本地工具':'AI 助手'}}</small>
        <AssistantToolCall v-for="(call,n) in turn.calls" :key="n" :call="call" :local="turn.local"
          :waiting="busy&&index===current.turns.length-1" @open="emit('open')"/>
        <div v-if="turn.reply" class="answer">{{turn.reply}}</div>
        <p v-if="turn.error" class="problem" role="alert">{{turn.error}}
          <el-button v-if="!turn.local" link type="primary" :disabled="busy" @click="suggest(turn.prompt)">重新编辑</el-button>
        </p>
      </article>
      <p v-if="busy" class="muted" role="status"><el-icon class="is-loading"><Loading/></el-icon> 正在处理…</p>
      <AssistantQuick v-if="mode&&bound&&!graph" :key="current.id" :mode="mode" :dataset="dataset" :models="models" @run="run" @close="mode=''"/>
    </div>
    <div v-if="config&&(bound&&!graph||config.ready)" class="composer">
      <div v-if="bound&&!sidebarTools&&!graph" class="quick" role="group" aria-label="本地快捷工具">
        <button v-for="[key,name] in quick" :key="key" type="button" :disabled="busy"
          :aria-pressed="mode===key" @click="mode=mode===key?'':key">{{name}}</button>
      </div>
      <el-input v-if="config.ready" ref="writer" v-model="current.draft" type="textarea" :maxlength="12000"
        :autosize="{minRows:2,maxRows:6}" resize="none" aria-label="向助手提问" :placeholder="bound?'描述分析需求，Shift + 回车换行':'询问概念、操作步骤或示例，Shift + 回车换行'" @keydown.enter="enter"/>
      <div class="submit">
        <small class="muted">{{privacy}}</small>
        <el-button v-if="busy" @click="cancel">停止回复</el-button>
        <el-button v-else-if="config.ready" :icon="Promotion" type="primary" :disabled="!current.draft.trim()" @click="submit">发送</el-button>
      </div>
    </div>
  </section>
</template>

<style scoped>
.local-assistant{display:flex;flex:1;flex-direction:column;min-height:0;min-width:0;overflow:auto;container-type:inline-size;background:var(--surface)}
.context,.composer{display:grid;gap:9px;padding:12px 16px;grid-template-columns:minmax(0,1fr);flex:none}
.context{border-bottom:1px solid var(--line-soft);background:var(--soft)}
.context p,.chat-log p{margin:0;overflow-wrap:anywhere}
.service,.sessions,.submit,.quick{display:flex;align-items:center;gap:8px;justify-content:space-between}
.service,.chat-log small{color:var(--muted);font-size:var(--font-caption);overflow-wrap:anywhere}
.service i{display:inline-block;background:var(--muted);width:7px;height:7px;margin-right:7px;border-radius:50%}
.service i.ready{background:var(--success)}
.sessions .el-select{flex:1;min-width:0}
.sessions .el-button{padding-inline:4px;margin:0}
.chat-log{flex:auto;min-height:160px;overflow:auto;padding:16px;overscroll-behavior:contain}
.intro h3{margin:4px 0}
.intro p{margin-bottom:12px}
.intro .example,.quick button{border:1px solid var(--border);color:var(--text);background:var(--surface);padding:8px 10px}
.intro .example{display:block;width:100%;text-align:left;margin-top:8px}
.intro .example:hover,.quick button:is(:hover,[aria-pressed=true]):enabled{border-color:var(--accent-text);color:var(--accent-text);background:var(--accent-soft)}
article{margin-bottom:18px;overflow-wrap:anywhere}
.question,.answer{white-space:pre-wrap;line-height:1.8}
.question{width:fit-content;max-width:92%;margin:0 0 12px auto;padding:8px 12px;background:var(--accent-soft)}
.answer{margin-top:4px}
.problem{color:var(--danger)}
.composer{border-top:1px solid var(--line-soft)}
.quick{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
@container (max-width:340px){.quick{grid-template-columns:repeat(2,minmax(0,1fr))}}
.quick button{flex:auto;padding:5px 8px;font-size:var(--font-caption)}
.quick button:disabled{background:var(--soft);color:var(--muted);cursor:not-allowed}
.submit small{max-width:32em}
</style>
