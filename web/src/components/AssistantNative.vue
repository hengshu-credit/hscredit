<script setup>
import {onBeforeUnmount,onMounted,ref,shallowRef,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {Loading,Refresh} from '@element-plus/icons-vue'
import {api} from '../api'
import {assistantFont,assistantTheme} from '../assistant-theme'
import {useAssistantFrame,useAssistantRecovery} from '../assistant-frame'
import {mentionResults} from '../assistant-mentions'
import {readVisuals} from '../assistant-visuals'
import AssistantShare from './AssistantShare.vue'

const props=defineProps({visible:Boolean,full:Boolean,mentions:Object})
const emit=defineEmits(['pick','pick-page','page','ready','toggle','tools','guide','files','restart','mention'])
const frame=ref(null),url=ref(''),error=ref('')
const share=shallowRef(null)
let controller,deadline,pending,resume
let choices=new Map()
const {loaded,session,reset:resetFrame,onLoad,receive,post}=useAssistantFrame(frame,{
  theme:assistantTheme,ready,disconnect,message,
})
const recovery=useAssistantRecovery({locate,post,replace:showWorkspace})
const {reconnecting,stalled}=recovery
function reconnect(){
  if(session.value&&url.value)recovery.start(session.value,new URL(url.value).origin)
}
function retryIfNeeded(){
  if(stalled.value)reconnect()
}
function finishDelivery(message){
  if(!pending)return
  clearTimeout(pending.timeout)
  pending.resolve(!message)
  pending=null
  if(message)ElMessage.warning(message)
}
function disconnect(){
  recovery.cancel()
  resume=null
  share.value=null
  choices.clear()
  finishDelivery('工作区已切换，请确认当前会话后重新引用。')
  emit('ready','')
}
function reset(){
  controller?.abort()
  controller=null
  clearTimeout(deadline)
  resetFrame()
  url.value=''
  error.value=''
}
function syncTheme(){
  if(session.value)post({type:'theme',theme:assistantTheme()})
}
function frameLoaded(){
  clearTimeout(deadline)
  error.value=''
  onLoad()
}
async function locate(signal,restart=false){
  const result=await api('/assistant/web',{method:'POST',body:JSON.stringify(restart?{workspace:true,restart:true}:{workspace:true}),signal})
  let target
  try{target=new URL(result.url)}catch{throw new Error('工作台地址无效，请重试。')}
  if(!['127.0.0.1','localhost'].includes(target.hostname)||target.protocol!=='http:'||
     target.hostname!==location.hostname||target.protocol!==location.protocol||!target.port||
     target.origin===location.origin||target.username||target.password)throw new Error('工作台地址与当前平台的本机地址不匹配。')
  return target
}
function showWorkspace(target,restore){
  resetFrame(target.origin)
  resume=restore
  url.value=target.href
  deadline=setTimeout(()=>{error.value='工作台加载超时，请检查服务后重试。'},45000)
}
async function connect(restore,restart=false){
  reset()
  controller=new AbortController()
  const {signal}=controller
  try{
    const target=await locate(signal,restart)
    if(!signal.aborted)showWorkspace(target,restore)
  }catch(failure){
    if(!signal.aborted){
      resume=restore
      error.value=failure.message
    }
  }
}
function ready(sessionId,first,reply){
  recovery.cancel()
  finishDelivery('会话已切换，请确认目标会话后重新引用。')
  choices.clear()
  if(first){
    syncTheme()
    assistantFont().then(font=>reply({type:'font',font})).catch(()=>{/* 保留平台后备字体。 */})
  }
  // 重启后端口会变，只在本次重连时向原会话交还草稿，不落盘或写入其它会话。
  if(resume){
    if(resume.previous===sessionId){
      reply({type:'resume',sessionId,...resume})
      resume=null
    }else if(first){
      reply({type:'resume',sessionId,previous:resume.previous})
    }else resume=null
  }
  emit('ready',sessionId)
}
function message(data,reply){
  if(data.type==='connection-lost')return reconnect()
  if(data.type==='connection-restored')return recovery.cancel()
  if(data.type==='draft-captured')return recovery.captured(data)
  if(data.type==='consumed'&&pending&&pending.id===data.requestId)finishDelivery()
  if(data.type==='stale'&&pending&&pending.id===data.requestId)finishDelivery('草稿已变更，请重新输入 @ 选择引用。')
  if(!props.visible)return
  if(data.type==='share-preview'&&!share.value&&typeof data.targetSessionId==='string'&&
      /^[a-zA-Z0-9_-]{1,160}$/.test(data.targetSessionId)){
    share.value={id:data.targetSessionId,title:typeof data.title==='string'?data.title:'',
      events:Array.isArray(data.events)?data.events:[],livePort:data.livePort,error:data.error}
    return
  }
  if(data.type==='preview-visuals'&&typeof data.requestId==='string'){
    readVisuals(data.key).then(images=>reply({type:'preview-images',requestId:data.requestId,sessionId:data.sessionId,images}))
    return
  }
  if(data.type==='mention-query'&&typeof data.query==='string'&&typeof data.requestId==='string'&&data.requestId){
    const result=mentionResults(props.mentions,data.query,data.requestId)
    choices=result.choices
    reply({type:'mention-results',sessionId:session.value,requestId:data.requestId,items:result.items})
  }else if(data.type==='mention'&&choices.has(data.value)){
    const choice=choices.get(data.value)
    choices.clear()
    emit('mention',choice,data.value)
  }else if(data.type==='directory'&&typeof data.requestId==='string'&&data.requestId){
    emit('files',path=>reply({type:'directory-result',requestId:data.requestId,sessionId:data.sessionId,path}))
  }else if(data.type==='help')emit('guide')
  else if(data.type==='files')emit('files')
  else if(data.type==='restart')emit('restart',session.value,data.draft)
  else if(['pick','pick-page','page','toggle','tools'].includes(data.type))emit(data.type,session.value)
}
function deliver(type,text,summary,expectedSession,mentionId){
  if(!session.value||!frame.value||!text||pending||(expectedSession&&expectedSession!==session.value)){
    ElMessage.warning(pending?'请等待上一条引用写入完成。':'请确认工作台已连接，且仍在原会话中。')
    return Promise.resolve(false)
  }
  return new Promise(resolve=>{
    const id=crypto.randomUUID()
    pending={id,resolve,timeout:setTimeout(()=>finishDelivery('未确认内容已写入，请检查工作台输入框后重试。'),8000)}
    // 插件只负责填入草稿。用户仍在原生会话内确认并手动发送。
    post({type,text,summary:summary?.body??summary,title:summary?.title,requestId:id,sessionId:session.value,mentionId})
  })
}
defineExpose({
  restart(draft){
    return connect({previous:session.value,draft},true)
  },
  quote:(text,summary,expectedSession,mentionId)=>deliver('quote',text,summary,expectedSession,mentionId),
  suggest:(text,expectedSession)=>deliver('suggest',text,undefined,expectedSession),
})
onMounted(()=>{
  window.addEventListener('message',receive)
  window.addEventListener('hscredit-theme-change',syncTheme)
  window.addEventListener('hscredit-api-ready',retryIfNeeded)
  window.addEventListener('online',retryIfNeeded)
})
watch(()=>props.visible,visible=>{
  if(!visible)choices.clear()
  if(visible&&!controller)connect()
  else if(visible)retryIfNeeded()
},{immediate:true})
onBeforeUnmount(()=>{
  window.removeEventListener('message',receive)
  window.removeEventListener('hscredit-theme-change',syncTheme)
  window.removeEventListener('hscredit-api-ready',retryIfNeeded)
  window.removeEventListener('online',retryIfNeeded)
  reset()
})
</script>

<template>
  <section class="assistant-native" :class="{'is-full':full}" aria-label="DeepSeek Harness Web">
    <div v-if="error" class="native-state" role="alert">
      <strong>暂时无法连接 DeepSeek Harness Web</strong>
      <p>{{error}}</p>
      <div>
        <el-button :icon="Refresh" type="primary" @click="connect(resume)">重试</el-button>
      </div>
    </div>
    <div v-else-if="!loaded" class="native-state" role="status">
      <el-icon class="is-loading"><Loading/></el-icon>
      <strong>正在启动 DeepSeek Harness Web…</strong>
    </div>
    <div v-if="reconnecting" class="native-offline" role="status">
      <el-icon class="is-loading"><Loading/></el-icon> 正在重新连接助手，请稍后发送。
    </div>
    <div v-else-if="stalled" class="native-offline" role="alert">
      助手连接已断开，草稿仍保留在当前页面。
      <el-button size="small" :icon="Refresh" @click="reconnect">重新连接</el-button>
    </div>
    <iframe v-if="url" :key="url" :class="{'is-hidden':!loaded||error}" ref="frame" :src="url" title="DeepSeek Harness Web"
      referrerpolicy="no-referrer" allow="clipboard-read; clipboard-write" @load="frameLoaded"/>
    <AssistantShare v-if="share" :preview="share" @close="share=null"/>
  </section>
</template>

<style scoped>
.assistant-native{position:relative;flex:1;min-height:0;min-width:0;overflow:hidden;background:var(--surface)}
iframe,.native-state{position:absolute;inset:0;width:100%;height:100%;border:0}
iframe.is-hidden{visibility:hidden}
.native-offline{position:absolute;z-index:1;top:8px;left:50%;transform:translateX(-50%);width:max-content;max-width:95%;display:flex;align-items:center;gap:8px;padding:6px 10px;background:var(--surface);color:var(--text);border:1px solid var(--border);box-shadow:var(--shadow);font-size:var(--font-caption)}
.native-state{display:flex;align-items:center;justify-content:center;flex-direction:column;gap:12px;text-align:center;padding:18px;overflow:auto}
.native-state p{margin:0;color:var(--muted);overflow-wrap:anywhere}
.native-state .el-icon{font-size:22px;color:var(--accent-text)}
</style>
