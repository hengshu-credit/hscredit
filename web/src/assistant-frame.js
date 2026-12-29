import {ref} from 'vue'

const channel='hscredit-context'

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
      send({type:'init',hasPages:true,hasTools:true,hasFiles:true,hasMentions:true,theme:theme()})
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
    }else if(data.sessionId===session.value)message(data,reply)
  }
  return {loaded,session,reset,onLoad,receive,post}
}
