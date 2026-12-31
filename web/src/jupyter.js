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

// 在工作台侧管理一个共享浮窗。浏览字段时只为停留的那一列挂载统计组件。
export function useSnippetProfile(currentDataset){
  const preview=ref(null),pinned=ref(false)
  let timer
  function enter(){clearTimeout(timer)}
  function close(){
    enter()
    pinned.value=false
    preview.value=null
  }
  function hide(){
    enter()
    if(!pinned.value)preview.value=null
  }
  function leave(){
    enter()
    if(!pinned.value)timer=setTimeout(hide,250)
  }
  function hover(id,revision,name,anchor){
    enter()
    if(pinned.value||preview.value?.field.name===name)return
    timer=setTimeout(()=>{
      const dataset=currentDataset()
      if(pinned.value||!dataset||dataset.id!==id||(dataset.revision||1)!==revision)return
      const field=dataset.columns.find(column=>column.name===name)
      if(field)preview.value={field,anchor}
    },300)
  }
  return {preview,pinned,enter,leave,close,hide,hover}
}

// iframe 的 load 只表示文档已到达。Lab 3 先挂载工作区，Lab 4 可能先显示启动遮罩。
// 仅监听 body 的直接子节点和主题标记，保留原生遮罩的淡出、移除及超时恢复逻辑。
function watchSplash(doc,show){
  let seen=false
  function sync(){
    const splash=doc.getElementById('jupyterlab-splash')
    if(splash){
      seen=true
      const galaxy=splash.querySelector('#galaxy')
      if(galaxy)galaxy.style.display='none'
    }
    const ready=!splash&&(seen||doc.body.dataset.jpThemeName&&doc.getElementById('jp-main-dock-panel'))
    show(!ready&&!doc.querySelector('.jp-Dialog, dialog[open]'))
  }
  const observer=new doc.defaultView.MutationObserver(sync)
  observer.observe(doc.body,{childList:true,attributeFilter:['data-jp-theme-name']})
  sync()
  return ()=>observer.disconnect()
}

export function useJupyterSession(api){
  const url=ref(''),error=ref(''),loaded=ref(false),loading=ref(true)
  let pending,deadline,stopWatching
  function reset(){
    pending?.abort()
    stopWatching?.()
    stopWatching=undefined
    clearTimeout(deadline)
    url.value=''
    error.value=''
    loaded.value=false
    loading.value=true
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
    // HTTP 错误页同样触发 load。只检查 Lab 页面标记，不读取笔记本内容。
    if(!url.value)return
    const doc=event.target.contentDocument
    if(!doc?.getElementById('jupyter-config-data')){
      fail('未能载入 JupyterLab，请确认本机服务可用并允许浏览器使用 Cookie。')
      return
    }
    stopWatching?.()
    loaded.value=true
    stopWatching=watchSplash(doc,visible=>{
      loading.value=visible
      if(!visible)clearTimeout(deadline)
    })
  }
  return {url,error,loaded,loading,connect,frameLoaded,reset}
}
