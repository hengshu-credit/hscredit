import {computed,inject,provide} from 'vue'
import {reportBinding} from './field-labels.js'

// 只为展示构建路径，划分配置、改名输入框和报告索引仍使用原始名称。
export function datasetPaths(roots){
  const paths=new Map()
  function visit(row,parent){
    // 方案标题是虚拟节点，中间分组有自己的样本和标识，参与路径。
    const prefix=parent||row.splitting?.source_name||''
    const path=row.isGroup?parent:prefix?prefix+'/'+row.name:row.name
    if(!row.isGroup)paths.set(row.id,{path,prefix,revision:row.revision||1})
    for(const child of row.children||[])visit(child,path)
  }
  for(const root of roots)visit(root,'')
  return paths
}

export function createDatasetLabels(paths){
  function label(id,revision,name,saved){
    const current=paths.value.get(id)
    if(current&&(!revision||current.revision===revision))return current.path
    if(saved)return saved
    if(current?.prefix&&name)return current.prefix+'/'+name
    return name||current?.path||''
  }
  function datasetLabel(row){
    if(typeof row==='string')return paths.value.get(row)?.path||''
    if(!row||row.isGroup)return row?.name||''
    const parent=paths.value.get(row.parent_id)?.path||row.splitting?.source_name
    return label(row.id,row.revision,row.name,parent&&parent+'/'+row.name)
  }
  function bindingLabel(job,binding,name){
    if(!binding)return name
    const {id,revision=1}=binding
    return label(id,revision,name,job?.dataset_paths?.[id+'/'+revision])
  }
  function jobDatasetLabel(job){
    return bindingLabel(job,reportBinding(job),job?.dataset_name)
  }
  function reportDatasetLabel(job,title){
    if(!job||typeof title!=='string'||!title.includes(' · '))return title
    // 报告的章节分隔符两侧有空格。按样本角色找绑定，不对字段名或业务值做全局替换。
    return title.split(' / ').map(part=>{
      const match=part.match(/^(训练集|主评估样本|测试集|评估集\d+) · (.+)$/)
      if(!match||(Array.isArray(job.result?.datasets)&&!job.result.datasets.includes(part)))return part
      return match[1]+' · '+bindingLabel(job,reportBinding(job,part),match[2])
    }).join(' / ')
  }
  return {datasetLabel,jobDatasetLabel,bindingLabel,reportDatasetLabel}
}

const key=Symbol('datasetLabels')
export function provideDatasetLabels(tree){
  const labels=createDatasetLabels(computed(()=>datasetPaths(tree.value)))
  provide(key,{...labels,assetTree:tree})
  return labels
}
export function useDatasetLabels(){
  return inject(key)
}
