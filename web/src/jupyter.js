import {ref} from 'vue'

// 直接保留资产层级。只有虚拟节点不可选，有实际样本的中间分组也可作为取数对象。
export function datasetCatalog(roots,selected){
  function option({id,name,isGroup,children}){
    return {id,name,isGroup:Boolean(isGroup),children:(children||[]).map(option)}
  }
  return {
    options:roots.map(option),
    selected:selected&&{
      id:selected.id,revision:selected.revision||1,rows:selected.rows,kind:selected.kind,
      columns:selected.columns.map(({name,kind})=>({name,kind})),
    },
  }
}

export function useJupyterSession(api){
  const url=ref(''),error=ref(''),loaded=ref(false)
  let pending,deadline
  function reset(){
    pending?.abort()
    clearTimeout(deadline)
    url.value=''
    error.value=''
    loaded.value=false
  }
  function fail(message){
    reset()
    error.value=message
  }
  async function connect(){
    reset()
    pending=new AbortController()
    const {signal}=pending
    deadline=setTimeout(()=>fail('连接 JupyterLab 超时，请检查本机服务后重试。'),60000)
    try{
      const session=await api('/jupyter/session',{method:'POST',signal})
      if(signal.aborted)return
      if(session.url!=='/jupyter/lab')return fail('JupyterLab 地址无效，请重试。')
      url.value=session.url
    }catch(e){
      if(!signal.aborted)fail(e instanceof TypeError?'无法连接本机平台，请检查服务后重试。':e.message)
    }
  }
  function frameLoaded(event){
    // HTTP 错误页同样触发 load。仅检查首次加载的页面标记，不读取笔记本内容。
    if(loaded.value||!url.value)return
    if(!event.target.contentDocument?.getElementById('jupyter-config-data')){
      fail('未能载入 JupyterLab，请确认本机服务可用并允许浏览器使用 Cookie。')
      return
    }
    clearTimeout(deadline)
    loaded.value=true
  }
  return {url,error,loaded,connect,frameLoaded,reset}
}
