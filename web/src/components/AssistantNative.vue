<script setup>
import {computed,onBeforeUnmount,onMounted,ref,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {Loading,Refresh} from '@element-plus/icons-vue'
import {api} from '../api'

const props=defineProps({dataset:Object,visible:Boolean,full:Boolean})
const emit=defineEmits(['pick','page','ready','fallback','toggle'])
const frame=ref(null),url=ref(''),error=ref(''),session=ref('')
const channel='hscredit-context'
const binding=computed(()=>JSON.stringify(props.dataset?.id&&props.dataset.kind!=='graph'
  ?{dataset_id:props.dataset.id,revision:props.dataset.revision||1}
  :{dataset_id:null,revision:null}))
let controller,initTimer,deadline,origin='',pending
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
function handshake(){
  stopInit()
  if(!origin)return
  session.value=''
  finishDelivery('工作台已重新加载，请检查输入框后重试。')
  post({type:'init'})
  initTimer=setInterval(()=>post({type:'init'}),500)
  deadline=setTimeout(()=>{
    stopInit()
    error.value='未收到工作台插件的连接确认，请重试或使用本地工具。'
  },30000)
}
async function connect(){
  reset()
  controller=new AbortController()
  const {signal}=controller
  try{
    const result=await api('/assistant/web',{method:'POST',body:binding.value,signal})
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
    finishDelivery('会话已切换，请确认目标会话后重新引用。')
    session.value=data.sessionId
    error.value=''
    emit('ready',session.value)
  }else if(data.sessionId===session.value){
    if(data.type==='consumed'&&pending&&pending.id===data.requestId)finishDelivery()
    if(props.visible&&['pick','page','toggle'].includes(data.type))emit(data.type,session.value)
  }
}
function deliver(type,text,summary,expectedSession){
  if(!session.value||!frame.value||!text||pending||(expectedSession&&expectedSession!==session.value)){
    ElMessage.warning(pending?'请等待上一条引用写入完成。':'请确认工作台已连接，且仍在原会话中。')
    return Promise.resolve(false)
  }
  return new Promise(resolve=>{
    const id=crypto.randomUUID()
    pending={id,resolve,timeout:setTimeout(()=>finishDelivery('未确认内容已写入，请检查工作台输入框后重试。'),8000)}
    // 插件只负责填入草稿。用户仍在原生会话内确认并手动发送。
    post({type,text,summary,requestId:id,sessionId:session.value})
  })
}
defineExpose({
  quote:(text,summary,expectedSession)=>deliver('quote',text,summary,expectedSession),
  suggest:text=>deliver('suggest',text),
})
onMounted(()=>window.addEventListener('message',receive))
watch(binding,reset,{flush:'sync'})
watch([()=>props.visible,binding],([visible])=>{if(visible&&!controller)connect()},{immediate:true})
onBeforeUnmount(()=>{
  window.removeEventListener('message',receive)
  reset()
})
</script>

<template>
  <section class="assistant-native" :class="{'is-full':full}" aria-label="DeepSeek Harness Web">
    <div v-if="error" class="native-state" role="alert">
      <strong>暂时无法连接 DeepSeek Harness Web</strong>
      <p>{{error}}</p>
      <div><el-button :icon="Refresh" type="primary" @click="connect">重试</el-button><el-button @click="emit('fallback')">使用本地工具</el-button></div>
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
