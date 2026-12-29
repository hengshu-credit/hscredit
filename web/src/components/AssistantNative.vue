<script setup>
import {onBeforeUnmount,onMounted,ref,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {Loading,Refresh} from '@element-plus/icons-vue'
import {api} from '../api'
import {assistantFont,assistantTheme} from '../assistant-theme'
import {mentionResults} from '../assistant-mentions'

const props=defineProps({visible:Boolean,full:Boolean,mentions:Object})
const emit=defineEmits(['pick','pick-page','page','ready','toggle','tools','guide','files','restart','mention'])
const frame=ref(null),url=ref(''),error=ref(''),session=ref('')
const channel='hscredit-context'
let controller,initTimer,deadline,origin='',pending,resume
let choices=new Map()
function stopInit(){
  clearInterval(initTimer)
  clearTimeout(deadline)
}
function finishDelivery(message){
  if(!pending)return
  clearTimeout(pending.timeout)
  pending.resolve(!message)
  pending=null
  if(message)ElMessage.warning(message)
}
function reset(){
  controller?.abort()
  controller=null
  stopInit()
  finishDelivery('工作区已切换，请确认当前会话后重新引用。')
  session.value=''
  origin=''
  url.value=''
  error.value=''
}
function post(message){
  if(origin&&frame.value?.contentWindow)frame.value.contentWindow.postMessage({channel,...message},origin)
}
function syncTheme(){
  if(origin&&session.value)post({type:'theme',theme:assistantTheme()})
}
function handshake(){
  stopInit()
  if(!origin)return
  session.value=''
  emit('ready','')
  finishDelivery('工作台已重新加载，请检查输入框后重试。')
  const init=()=>post({type:'init',hasPages:true,hasTools:true,hasFiles:true,hasMentions:true,theme:assistantTheme()})
  init()
  initTimer=setInterval(init,500)
  deadline=setTimeout(()=>{
    stopInit()
    error.value='未收到工作台插件的连接确认，请重试。'
  },30000)
}
async function connect(restart=false){
  reset()
  emit('ready','')
  controller=new AbortController()
  const {signal}=controller
  try{
    const result=await api('/assistant/web',{method:'POST',body:JSON.stringify(restart?{workspace:true,restart:true}:{workspace:true}),signal})
    if(signal.aborted)return
    let target
    try{target=new URL(result.url)}catch{throw new Error('工作台地址无效，请重试。')}
    if(!['127.0.0.1','localhost'].includes(target.hostname)||target.protocol!=='http:'||
       target.hostname!==location.hostname||target.protocol!==location.protocol||!target.port||
       target.origin===location.origin||target.username||target.password)throw new Error('工作台地址与当前平台的本机地址不匹配。')
    origin=target.origin
    url.value=target.href
    deadline=setTimeout(()=>{error.value='工作台加载超时，请检查服务后重试。'},45000)
  }catch(failure){
    if(!signal.aborted)error.value=failure.message
  }
}
function receive(event){
  const data=event.data
  if(!origin||event.origin!==origin||!frame.value||event.source!==frame.value.contentWindow||
    data?.channel!==channel||typeof data.sessionId!=='string'||!data.sessionId)return
  if(data.type==='ready'){
    stopInit()
    if(session.value===data.sessionId)return
    const first=!session.value
    finishDelivery('会话已切换，请确认目标会话后重新引用。')
    choices.clear()
    session.value=data.sessionId
    if(first){
      syncTheme()
      assistantFont().then(font=>post({type:'font',font})).catch(()=>{/* 保留平台后备字体。 */})
    }
    // 重启后端口会变，只在本次重连时向原会话交还草稿，不落盘或写入其它会话。
    if(resume){
      if(resume.previous===session.value){
        post({type:'resume',sessionId:session.value,...resume})
        resume=null
      }else if(first){
        post({type:'resume',sessionId:session.value,previous:resume.previous})
      }else resume=null
    }
    error.value=''
    emit('ready',session.value)
  }else if(data.sessionId===session.value){
    if(data.type==='consumed'&&pending&&pending.id===data.requestId)finishDelivery()
    if(data.type==='stale'&&pending&&pending.id===data.requestId)finishDelivery('草稿已变更，请重新输入 @ 选择引用。')
    if(!props.visible)return
    if(data.type==='mention-query'&&typeof data.query==='string'&&typeof data.requestId==='string'&&data.requestId){
      const result=mentionResults(props.mentions,data.query,data.requestId)
      choices=result.choices
      post({type:'mention-results',sessionId:session.value,requestId:data.requestId,items:result.items})
    }else if(data.type==='mention'&&choices.has(data.value)){
      const choice=choices.get(data.value)
      choices.clear()
      emit('mention',choice,data.value)
    }else if(data.type==='directory'&&typeof data.requestId==='string'&&data.requestId){
      emit('files',path=>post({type:'directory-result',requestId:data.requestId,sessionId:data.sessionId,path}))
    }else if(data.type==='help')emit('guide')
    else if(data.type==='files')emit('files')
    else if(data.type==='restart')emit('restart',session.value,data.draft)
    else if(['pick','pick-page','page','toggle','tools'].includes(data.type))emit(data.type,session.value)
  }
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
    resume={previous:session.value,draft}
    return connect(true)
  },
  quote:(text,summary,expectedSession,mentionId)=>deliver('quote',text,summary,expectedSession,mentionId),
  suggest:(text,expectedSession)=>deliver('suggest',text,undefined,expectedSession),
})
onMounted(()=>{
  window.addEventListener('message',receive)
  window.addEventListener('hscredit-theme-change',syncTheme)
})
watch(()=>props.visible,visible=>{
  if(!visible)choices.clear()
  if(visible&&!controller)connect()
},{immediate:true})
onBeforeUnmount(()=>{
  window.removeEventListener('message',receive)
  window.removeEventListener('hscredit-theme-change',syncTheme)
  reset()
})
</script>

<template>
  <section class="assistant-native" :class="{'is-full':full}" aria-label="DeepSeek Harness Web">
    <div v-if="error" class="native-state" role="alert">
      <strong>暂时无法连接 DeepSeek Harness Web</strong>
      <p>{{error}}</p>
      <div>
        <el-button :icon="Refresh" type="primary" @click="connect()">重试</el-button>
        <el-button @click="emit('guide')">使用指南</el-button>
      </div>
    </div>
    <div v-else-if="!session" class="native-state" role="status">
      <el-icon class="is-loading"><Loading/></el-icon>
      <strong>{{url?'正在连接工作台插件…':'正在启动 DeepSeek Harness Web…'}}</strong>
    </div>
    <iframe v-if="url" :class="{'is-hidden':!session||error}" ref="frame" :src="url" title="DeepSeek Harness Web"
      referrerpolicy="no-referrer" allow="clipboard-read; clipboard-write" @load="handshake"/>
  </section>
</template>

<style scoped>
.assistant-native{position:relative;flex:1;min-height:0;min-width:0;overflow:hidden;background:var(--surface)}
iframe,.native-state{position:absolute;inset:0;width:100%;height:100%;border:0}
iframe.is-hidden{visibility:hidden}
.native-state{display:flex;align-items:center;justify-content:center;flex-direction:column;gap:12px;text-align:center;padding:18px;overflow:auto}
.native-state p{margin:0;color:var(--muted);overflow-wrap:anywhere}
.native-state .el-icon{font-size:22px;color:var(--accent-text)}
</style>
