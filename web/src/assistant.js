import {computed,onScopeDispose,ref,watch} from 'vue'
import {canvasVersion} from './assistant-flow.js'
import {assistantToolAvailable} from './assistant-guide.js'

// 同一个汉字、同一行事件都可能被拆成多次读取。只有完整的 done 才表示本轮正常结束。
export async function* assistantEvents(body){
  const reader=body.getReader(),decoder=new TextDecoder('utf-8',{fatal:true})
  let tail=''
  try{
    while(true){
      const {value,done}=await reader.read()
      const rows=(tail+decoder.decode(value,{stream:!done})).split('\n')
      if(!done)tail=rows.pop()
      for(const row of rows){
        if(!row.trim())continue
        let event
        try{event=JSON.parse(row)}catch{throw new Error('助手返回的消息格式不正确')}
        if(event.type==='error')throw new Error(event.message||'助手请求失败')
        if(event.type==='done')return
        yield event
      }
      if(done)throw new Error('回复意外中断，请检查任务状态后再试')
    }
  }finally{
    await reader.cancel().catch(()=>{})
    reader.releaseLock()
  }
}

export function chatHistory(turns,prompt){
  const messages=[{role:'user',content:prompt}]
  let remaining=48000-prompt.length
  // 本地快捷操作、失败或中止的半条回复都不作为模型的对话上下文。
  for(let i=turns.length-1;i>=0&&messages.length<21;i--){
    const turn=turns[i]
    if(turn.local||turn.error)continue
    const jobs=turn.calls.flatMap(call=>call.result?.job_id&&!call.error?[call.result.job_id]:[])
    const flows=turn.calls.map(call=>!call.error&&canvasVersion(call.result?.flow_id,call.result?.revision)).filter(Boolean)
    const receipt=(jobs.length?'\n平台任务编号 '+[...new Set(jobs)].join('、'):'')+
      (flows.length?'\n已保存画布 '+[...new Set(flows)].join('、'):'')
    const answer=(turn.reply.slice(0,12000-receipt.length)+receipt).trim()
    if(!answer)continue
    remaining-=turn.prompt.length+answer.length
    if(remaining<0)break
    messages.unshift({role:'user',content:turn.prompt},{role:'assistant',content:answer})
  }
  return messages
}

export const ASSISTANT_STORAGE_KEY='hscredit-assistant-v1'

function readSessions(raw){
  const groups=new Map(JSON.parse(raw)),ids=new Set()
  let serial=0
  for(const group of groups.values()){
    if(!Array.isArray(group.sessions)||!group.sessions.some(s=>s.id===group.active))throw new Error('会话记录损坏')
    for(const s of group.sessions){
      if(!Number.isSafeInteger(s.id)||s.id<=0||ids.has(s.id)||typeof s.draft!=='string'||!Array.isArray(s.turns))throw new Error('会话记录损坏')
      ids.add(s.id)
      serial=Math.max(serial,s.id)
      for(const turn of s.turns){
        if(typeof turn.prompt!=='string'||typeof turn.reply!=='string'||typeof turn.error!=='string'||
          !Array.isArray(turn.calls)||turn.calls.some(call=>typeof call?.name!=='string'))throw new Error('消息记录损坏')
        if(turn.pending){
          turn.pending=false
          turn.error='页面刷新中断了回复，请在任务管理中核对已提交的任务。'
        }
      }
    }
  }
  return {groups,serial}
}

export function useAssistant(dataset,chat,onJob){
  let serial=0,groups=new Map(),request,storage,timer
  const group=ref(),busy=ref(false),storageError=ref('')
  if(typeof window!=='undefined'){
    try{
      storage=window.sessionStorage
      const raw=storage.getItem(ASSISTANT_STORAGE_KEY)
      if(raw)({groups,serial}=readSessions(raw))
    }catch{
      storageError.value='无法恢复此标签页的会话，当前页面仍可使用。'
    }
  }
  const context=computed(()=>JSON.stringify([dataset()?.id,dataset()?.revision||1]))
  const choices=computed(()=>group.value.sessions)
  const current=computed(()=>choices.value.find(s=>s.id===group.value.active))
  const active=computed({
    get:()=>group.value.active,
    set:value=>{
      if(busy.value||!choices.value.some(s=>s.id===value))return
      group.value.active=value
      save()
    },
  })
  function save(){
    clearTimeout(timer)
    if(!storage)return
    try{
      storage.setItem(ASSISTANT_STORAGE_KEY,JSON.stringify([...groups]))
      storageError.value=''
    }catch{
      storageError.value='标签页存储不可用或空间不足，当前会话仍可使用，刷新后可能丢失。'
    }
  }
  function fresh(){
    return {id:++serial,turns:[],draft:''}
  }
  function create(){
    if(busy.value)return
    const session=fresh()
    choices.value.unshift(session)
    active.value=session.id
  }
  function remove(){
    if(busy.value)return
    const remaining=choices.value.filter(s=>s!==current.value)
    if(!remaining.length)remaining.push(fresh())
    group.value.sessions=remaining
    active.value=remaining[0].id
  }
  function cancel(){
    if(!request)return
    request.turn.error='已停止接收。已提交的后台任务可在任务管理中查看或停止。'
    request.turn.pending=false
    request.controller.abort()
    request=null
    busy.value=false
    save()
  }
  watch(context,key=>{
    cancel()
    if(!groups.has(key)){
      const session=fresh()
      groups.set(key,{active:session.id,sessions:[session]})
    }
    group.value=groups.get(key)
  },{immediate:true,flush:'sync'})
  // 输入时合并写入。刷新时立即保存草稿和未完成的流，避免逐字序列化历史。
  watch(()=>current.value?.draft,()=>{
    if(!storage)return
    clearTimeout(timer)
    timer=setTimeout(save,250)
  },{flush:'sync'})
  if(typeof window!=='undefined')window.addEventListener?.('pagehide',save)
  onScopeDispose(()=>{
    if(typeof window!=='undefined')window.removeEventListener?.('pagehide',save)
    if(request)cancel()
    else save()
    storage=null
  })
  async function send(prompt,tool){
    const data=dataset(),session=current.value
    if(!prompt.trim()||busy.value||tool&&!assistantToolAvailable(tool.name,data))return
    const payload=data?.id?{dataset_id:data.id,revision:data.revision||1}:{}
    if(tool)payload.tool=tool
    else{
      payload.messages=chatHistory(session.turns,prompt)
      session.draft=''
    }
    session.turns.push({prompt,local:!!tool,calls:[],reply:'',error:'',pending:true})
    const turn=session.turns.at(-1),controller=new AbortController()
    request={turn,controller}
    busy.value=true
    save()
    try{
      const body=await chat(payload,controller.signal)
      for await(const event of assistantEvents(body)){
        if(controller.signal.aborted)return
        if(event.type==='delta')turn.reply+=event.text
        if(event.type==='tool_start')turn.calls.push({name:event.name,args:event.arguments})
        if(event.type==='tool_result'){
          let call=turn.calls.find(c=>c.name===event.name&&!('result' in c))
          if(!call){call={name:event.name};turn.calls.push(call)}
          Object.assign(call,{result:event.result,error:event.error})
          save()
          if(event.result?.job_id&&!event.error)onJob()
        }
      }
      if(!turn.reply&&!turn.calls.some(c=>'result' in c))turn.error='未收到回复或工具结果'
    }catch(error){
      if(!controller.signal.aborted)turn.error=error.message
    }finally{
      if(request?.controller===controller){
        turn.pending=false
        request=null
        busy.value=false
        save()
      }
    }
  }
  return {active,choices,current,create,remove,busy,send,cancel,storageError}
}
