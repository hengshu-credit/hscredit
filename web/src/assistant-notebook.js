// 只有平台主页面与本机服务通信，模型不会拿到 iframe、Cookie 或访问令牌。
export function connectNotebook(session,operate,ask){
  let socket,retry,closed=false,active,grant
  function stop(){
    active?.controller.abort()
    active=null
  }
  function connect(){
    const url=new URL('/jupyter/hscredit-assistant',location.href)
    url.protocol=location.protocol==='https:'?'wss:':'ws:'
    socket=new WebSocket(url)
    socket.onopen=()=>socket.send(session)
    socket.onclose=()=>{
      grant=null
      stop()
      if(!closed)retry=setTimeout(connect,3000)
    }
    socket.onmessage=event=>receive(JSON.parse(event.data))
  }
  async function receive({id,arguments:args,cancel,scope}){
    if(cancel){
      if(cancel===active?.id)stop()
      return
    }
    if(closed||active||!id||!args)return
    const controller=new AbortController()
    const {signal}=controller
    active={id,controller}
    const timer=setTimeout(()=>controller.abort(),76000)
    let reply
    try{
      let remember=false
      const confirm=async preview=>{
        if(grant&&grant.scope===scope&&grant.path===args.path&&grant.actions.includes(args.action))return true
        const choice=await ask({...args,...preview},signal)
        remember=choice==='turn'
        return Boolean(choice)
      }
      // 运行由 Lab 在拿到实际源码和内核后确认，再复核版本。其它写操作在调用前确认。
      if(args.action!=='run'&&!await confirm({}))throw new Error('用户已取消本次笔记本操作')
      signal.throwIfAborted()
      const result=await operate({...args,signal,confirm})
      signal.throwIfAborted()
      // 同名文件等失败不能把新建授权误用于已有文档。执行和删除始终逐次确认。
      if(remember&&scope&&args.path&&result.笔记本===args.path){
        const actions=args.action==='create'?['read','insert','replace','save']:['read','insert']
        grant={scope,path:args.path,actions}
      }
      reply={id,result}
    }catch(error){
      const message=signal.aborted?'操作已停止，请先核对笔记本状态，勿重复执行':error?.message
      reply={id,error:message?.slice(0,300)||'笔记本操作失败，请在 JupyterLab 中核对状态'}
    }finally{
      clearTimeout(timer)
      if(active?.id===id){
        active=null
        if(socket.readyState===WebSocket.OPEN)socket.send(JSON.stringify(reply))
      }
    }
  }
  connect()
  return ()=>{
    closed=true
    clearTimeout(retry)
    stop()
    socket.close()
  }
}
