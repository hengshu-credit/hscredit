import {ref} from 'vue'

const channel='hscredit-context'
const viewKey='hscredit-native-files-view'
const views=['columns','list','icons']

// 原生工作台重启会更换端口，平台仅持久化布局名称。
function fileView(){
  try{
    const saved=window.localStorage.getItem(viewKey)
    if(views.includes(saved))return saved
  }catch{/* 未开放本地存储时沿用默认目录树。 */}
  return 'columns'
}

// DSH 页面的生命周期与插件的安装、卸载相互独立。插件缺席时仍可直接使用原生页面。
export function useAssistantFrame(frame,{theme,ready,disconnect,message}){
  const loaded=ref(false),session=ref('')
  let origin='',link,retry
  function send(payload){
    if(origin&&frame.value?.contentWindow)frame.value.contentWindow.postMessage({channel,...payload},origin)
  }
  function post(payload){
    if(session.value)send(payload)
  }
  function unplug(){
    if(!link)return
    clearTimeout(retry)
    link=null
    session.value=''
    disconnect()
  }
  function reset(nextOrigin=''){
    unplug()
    origin=nextOrigin
    loaded.value=false
  }
  function handshake(attempts){
    clearTimeout(retry)
    link??={}
    function init(){
      send({type:'init',hasPages:true,hasTools:true,hasFiles:true,fileView:fileView(),hasMentions:true,theme:theme()})
      if(--attempts>0)retry=setTimeout(init,500)
    }
    init()
  }
  function onLoad(){
    if(!origin)return
    if(loaded.value)unplug()
    loaded.value=true
    // available 可能早于 iframe 的 load。未收到时兼容旧版插件以及监听建立前发出的通知。
    if(!link)handshake(3)
  }
  function receive(event){
    const data=event.data
    if(!origin||event.origin!==origin||!event.source||event.source!==frame.value?.contentWindow||data?.channel!==channel)return
    if(data.type==='disconnected')return unplug()
    if(data.type==='available')return handshake(60)
    if(!link||typeof data.sessionId!=='string'||!data.sessionId)return
    const current=link
    // 目录选择和字体加载可能晚于插件卸载。同一会话重新启用时也不能接收旧回执。
    const reply=payload=>{
      if(current===link&&session.value===data.sessionId)post(payload)
    }
    if(data.type==='ready'){
      clearTimeout(retry)
      if(session.value===data.sessionId)return
      const first=!session.value
      session.value=data.sessionId
      ready(data.sessionId,first,reply)
    }else if(data.sessionId===session.value){
      if(data.type==='file-view'&&views.includes(data.fileView)){
        try{window.localStorage.setItem(viewKey,data.fileView)}catch{/* 保留当前窗口的布局。 */}
      }else message(data,reply)
    }
  }
  return {loaded,session,reset,onLoad,receive,post}
}

// DSH 只能重连原端口。平台重载后，请求当前实例，确认地址已变再交接草稿。
// 查询期间旧页面仍可编辑，连接已恢复、切换会话或插件卸载时取消交接。
export function useAssistantRecovery({locate,post,replace}){
  const reconnecting=ref(false),stalled=ref(false)
  let active,timer,handoff
  function cancel(){
    active?.abort()
    clearTimeout(timer)
    active=handoff=null
    reconnecting.value=false
    stalled.value=false
  }
  function start(sessionId,origin){
    if(!sessionId||active)return
    reconnecting.value=true
    stalled.value=false
    active=new AbortController()
    const {signal}=active
    const delays=[800,1500,3000,6000]
    function retry(){
      handoff=null
      if(delays.length)timer=setTimeout(check,delays.shift())
      else{
        cancel()
        stalled.value=true
      }
    }
    async function check(){
      try{
        const target=await locate(signal)
        if(signal.aborted)return
        if(target.origin===origin)return retry()
        const requestId=crypto.randomUUID()
        handoff={target,requestId,sessionId}
        timer=setTimeout(retry,2500)
        post({type:'capture-draft',requestId,sessionId})
      }catch{
        if(!signal.aborted)retry()
      }
    }
    retry()
  }
  function captured({requestId,sessionId,draft,files}){
    if(!handoff||handoff.sessionId!==sessionId||handoff.requestId!==requestId)return
    const {target}=handoff
    cancel()
    replace(target,{previous:sessionId,draft,files})
  }
  return {start,cancel,captured,reconnecting,stalled}
}
