<script setup>
import {ArrowLeft,EditPen,Search} from '@element-plus/icons-vue'
import {api} from '../api'
import {guidePrompt,useAssistantGuide} from '../assistant-guide'
import AssistantGuideTopic from './AssistantGuideTopic.vue'

const props=defineProps({source:String,modelTab:String,busy:Boolean,ready:Boolean})
const emit=defineEmits(['suggest','back'])
const {query,items,pages,selected,topic,loading,error,refresh}=useAssistantGuide(()=>props.source,api,()=>props.modelTab)
</script>

<template>
  <section class="assistant-guide" aria-label="使用指南">
    <div class="guide-head">
      <el-input v-model="query" aria-label="搜索使用指南" :prefix-icon="Search" :maxlength="100" clearable
        placeholder="搜分箱、KS 或 Python 接口"/>
      <el-button link :icon="ArrowLeft" @click="emit('back')">返回对话</el-button>
    </div>
    <p v-if="error" role="alert">{{error}} <el-button link type="primary" @click="refresh">重试</el-button></p>
    <p v-else-if="!topic" role="status" class="muted">
      {{loading?'正在查找…':'没有匹配的主题。'}}
      <el-button v-if="query&&!loading" link type="primary" @click="query=''">查看全部</el-button>
    </p>
    <div v-else class="guide-body" :aria-busy="loading">
      <nav aria-label="指南主题" :key="items[0].id">
        <button v-for="item in items" :key="item.id" type="button" :disabled="loading"
          :aria-current="item.id===selected?'true':null" @click="selected=item.id">{{item.title}}</button>
      </nav>
      <el-select v-model="selected" aria-label="切换指南主题" :disabled="loading">
        <el-option v-for="item in items" :key="item.id" :label="item.title" :value="item.id"/>
      </el-select>
      <div :key="selected" class="guide-detail">
        <AssistantGuideTopic :topic="topic" :page="pages[topic.page]">
          <el-button v-if="ready" link type="primary" :icon="EditPen" :disabled="busy||loading"
            title="把演示请求加入当前对话草稿，确认后再发送" @click="emit('suggest',guidePrompt(topic,pages[topic.page]))">请 AI 演示（加入草稿）</el-button>
        </AssistantGuideTopic>
      </div>
    </div>
  </section>
</template>

<style scoped>
.assistant-guide{display:flex;flex-direction:column;min-width:0;min-height:0;flex:1;container-type:inline-size;overflow:auto}
.guide-head{display:flex;align-items:center;gap:12px;padding:12px;border-bottom:1px solid var(--line-soft)}
.guide-head .el-input{min-width:0;max-width:440px}
.guide-head .el-button{margin-left:auto}
.guide-body{display:flex;flex:1;min-height:160px}
.guide-body[aria-busy=true]{opacity:.65}
.guide-body .el-select{display:none}
nav,.guide-detail{overflow:auto;overscroll-behavior:contain}
nav{width:clamp(185px,28%,270px);flex:none;padding:8px;border-right:1px solid var(--line-soft)}
nav button{display:block;text-align:left;width:100%;background:transparent;border:0;color:var(--text);padding:8px;overflow-wrap:anywhere}
nav button:hover{background:var(--hover)}
nav button[aria-current]{font-weight:600;color:var(--accent-text);background:var(--accent-soft)}
.guide-detail{flex:1;min-width:0;padding:18px 22px}
p{margin:12px;overflow-wrap:anywhere}
p[role=alert]{color:var(--danger)}
@container (max-width:650px){
  .guide-body{flex-direction:column}
  .guide-head{padding-bottom:8px;border-bottom:0}
  .guide-body .el-select{display:block;flex:none;margin:0 12px 8px;width:auto}
  nav{display:none}
  .guide-detail{border-top:1px solid var(--line-soft);padding:12px}
}
</style>
