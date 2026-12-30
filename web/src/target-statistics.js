import {computed,ref,shallowRef,watch} from 'vue'

// 目标预览按定义顺序返回。现有二分类标签在训练请求中拆成主标签和评估标签。
export function targetPreviewRequest(dataset,config){
  if(!dataset?.id||dataset.flowFields||config.draft.mode==='none'||config.error)return null
  const params={...config.payload}
  delete params.primary_index
  if(typeof params.target==='string'){
    params.targets=[params.target,...(params.evaluation_targets||[])]
    params.positive_labels={...params.positive_labels,[params.target]:params.positive_label}
    delete params.target
    delete params.positive_label
    delete params.evaluation_targets
  }
  return {
    path:'/datasets/'+encodeURIComponent(dataset.id)+'/target-preview?revision='+(dataset.revision||1),
    body:JSON.stringify(params),
  }
}

export function targetStatisticsRows(preview,config,training){
  const payload=config.payload
  return preview.map((item,index)=>{
    const primary=typeof payload.target==='string'?payload.target===item.标签:index===config.primaryIndex
    const valid=item.有效样本数??item.有效样本
    const excluded=item.剔除样本数??item.剔除样本
    return {
      标签:item.标签,primary:training&&config.purpose==='training'&&primary,
      总样本数:item.总样本数??(valid+excluded),
      有效样本数:valid,
      缺失样本数:item.缺失样本数,
      灰样本数:item.灰样本数,
      剔除样本数:excluded,
      好样本数:item.好样本数??item.好样本,
      坏样本数:item.坏样本数??item.坏样本,
      坏样本率:item.坏样本率,
    }
  })
}

// 页面与编辑弹窗只共享当前组件内最后一次成功的结果，不保存到浏览器或复用其他数据版本。
export function useTargetStatistics(request,api,cache={},delay=250){
  const preview=shallowRef([]),busy=ref(false),error=ref(''),retry=ref(0)
  const params=computed(request)
  watch([()=>params.value?.path,()=>params.value?.body,retry],([path,body],_,cleanup)=>{
    const cached=path&&cache.path===path&&cache.body===body
    preview.value=cached?cache.rows:[]
    error.value=''
    busy.value=!!path&&!cached
    if(!busy.value)return
    const controller=new AbortController()
    const timer=setTimeout(async()=>{
      try{
        const rows=await api(path,{method:'POST',body,signal:controller.signal})
        if(controller.signal.aborted)return
        Object.assign(cache,{path,body,rows})
        preview.value=rows
      }catch(e){
        if(!controller.signal.aborted)error.value=e.message
      }finally{
        if(!controller.signal.aborted)busy.value=false
      }
    },delay)
    cleanup(()=>{clearTimeout(timer);controller.abort()})
  },{immediate:true})
  function refresh(){cache.path=null;retry.value++}
  return {preview,busy,error,refresh}
}
