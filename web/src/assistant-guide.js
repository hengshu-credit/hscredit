import {computed,ref,shallowRef,watch} from 'vue'
import {businessHash} from './assistant-navigation.js'
import {flowTools} from './assistant-flow.js'

// 传递模块名即可。任务编号、数据版本、查询参数和页面内容都不进入指南请求。
export function guidePage(source,modelTab){
  const page=businessHash(source).slice(1).split(/[/?]/)[0]||'ai'
  // 模型构建内切换子标签不会改变地址栏。
  if(['model','compare'].includes(page)&&modelTab)return modelTab==='compare'?'compare':'model'
  return page
}

export function guidePrompt(topic,page){
  return '请用“'+page+'”里的“'+topic.title+'”举例。先简述是什么、为什么，再分步演示操作和结果核对方法。'+
    '\n示例：'+topic.demo+'\n仅演示，不读取我的数据，不保存画布或提交任务。'
}

export function assistantToolAvailable(name,dataset){
  // 旧版固定快照的直接调用不可跨数据集；原生工作台经目录查到版本后再携带引用。
  if(name==='hscredit_export_skill'||name==='hscredit_export_workbook')return false
  if(name==='hscredit_datasets'||name==='hscredit_recent_jobs')return !dataset?.id
  if(name==='hscredit_guide'||name==='hscredit_skills'||name==='hscredit_flow_catalog'||name==='hscredit_flow_operator')return true
  if(!dataset?.id)return false
  return dataset.kind!=='graph'||Object.hasOwn(flowTools,name)
}

export function useAssistantGuide(source,api,modelTab){
  const page=computed(()=>guidePage(source(),modelTab?.()))
  const query=ref(''),items=shallowRef([]),pages=shallowRef({}),selected=ref('')
  const topic=computed(()=>items.value.find(item=>item.id===selected.value))
  const loading=ref(false),error=ref(''),retry=ref(0)
  const term=computed(()=>query.value.trim().slice(0,100))
  watch([page,term,retry],([page,query],_,cleanup)=>{
    const controller=new AbortController(),{signal}=controller
    error.value=''
    loading.value=true
    async function load(){
      try{
        const data=await api('/assistant/guide?'+new URLSearchParams({page,query}),{signal})
        if(signal.aborted)return
        items.value=data.items
        pages.value=data.pages
        selected.value=data.items[0]?.id||''
      }catch(e){
        if(!signal.aborted)error.value=e.message
      }finally{
        if(!signal.aborted)loading.value=false
      }
    }
    const timer=query?setTimeout(load,180):undefined
    cleanup(()=>{clearTimeout(timer);controller.abort()})
    if(!query)load()
  },{immediate:true})
  return {query,items,pages,selected,topic,loading,error,refresh:()=>retry.value++}
}
