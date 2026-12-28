import {computed,ref,watch} from 'vue'

export const dataKey=row=>row?.id?row.id+':'+(row.revision||1):''

// 分析工具单独选择快照。刷新后只更新同一版本的元数据，不跟随业务页切换。
export function useAssistantData(datasets){
  const selection=ref('')
  const dataset=computed(()=>selection.value?datasets().find(row=>dataKey(row)===selection.value):undefined)
  watch([selection,dataset],([key,row])=>{if(key&&!row)selection.value=''})
  return {dataset,selection}
}

export async function dataReference(row,api){
  const revision=row.revision||1
  const {reference}=await api('/assistant/reference',{
    method:'POST',body:JSON.stringify({dataset_id:row.id,revision}),
  })
  if(!/^[a-f0-9]{32}$/.test(reference))throw new Error('数据引用无效，请重新选择。')
  // 数据集名称只用于本地显示，引用正文不携带名称、字段、样例值或实际编号。
  return (row.kind==='graph'?'图数据':'表格数据')+' · 版本 '+revision+'\n【数据引用：'+reference+'】'
}
