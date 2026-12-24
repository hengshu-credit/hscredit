import {computed,inject,provide,ref,shallowRef,watch} from 'vue'
import {displayField,displayCondition,displayReportLabel,overdueLabels,fieldAliases,reportBinding} from './field-labels.js'
import {api} from './api'
import {useDatasetLabels} from './dataset-labels.js'

// 由数据集、历史任务或流程节点就近提供字段上下文，不使用全局按列名合并的字典。
export function useFieldLabels(fields, source) {
  const dataset=inject('fieldPickerDataset',ref(null))
  const context=computed(()=>{
    const data=source?source():dataset.value
    const columns=fields?.()||data?.columns
    const aliases=fieldAliases(data,columns),titles=new Map()
    for(const col of columns||[]){
      if(col.labelField&&col.overdueTitle)titles.set(col.name,displayCondition(col.overdueTitle,aliases))
    }
    // 画布字段选择器也允许按展示口径检索，仍返回实际列名。
    for(const [name,title] of titles)aliases.set(name,title)
    return {aliases,titles}
  })
  const aliases=computed(()=>context.value.aliases)
  const fieldLabel=name=>context.value.titles.get(name)??displayField(name,aliases.value)
  const conditionLabel=value=>displayCondition(value,aliases.value)
  return {aliases,fieldLabel,conditionLabel}
}

// 子表与图表共用所属预览或任务的配置，切换标签时仍用服务端返回的标识。
export function useTargetLabels(config,source,job){
  const {reportDatasetLabel}=useDatasetLabels()
  const {aliases,conditionLabel}=useFieldLabels(undefined,source)
  const labels=computed(()=>overdueLabels(config(),aliases.value))
  const targetLabel=name=>{
    const target=config()?.target
    if(target&&typeof target==='object')return name
    return labels.value.get(name)??conditionLabel(name)
  }
  const reportLabel=text=>reportDatasetLabel(job?.(),displayReportLabel(text,labels.value))
  provide('targetLabels',{targetLabel,reportLabel})
  return {targetLabel,reportLabel}
}

export function useReportDataset(job,sample=()=>'') {
  const datasets=inject('platformDatasets',ref([]))
  const binding=computed(()=>reportBinding(job(),sample()))
  const current=computed(()=>binding.value&&datasets.value.find(d=>d.id===binding.value.id&&(d.revision||1)===(binding.value.revision||1)))
  const previous=shallowRef(null)
  const key=computed(()=>binding.value&&!current.value?encodeURIComponent(binding.value.id)+'?revision='+(binding.value.revision||1):'')
  watch(key,async(path,_,cleanup)=>{
    previous.value=null
    if(!path)return
    const controller=new AbortController()
    cleanup(()=>controller.abort())
    try{
      const data=await api('/datasets/'+path,{signal:controller.signal})
      if(!controller.signal.aborted)previous.value=data
    }catch{
      // 原数据集删除后，已生成的报告仍可按原字段名阅读。
    }
  },{immediate:true})
  const source=computed(()=>current.value||previous.value)
  provide('fieldPickerDataset',source)
  return source
}

