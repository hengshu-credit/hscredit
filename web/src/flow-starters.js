import {arrangeNodes,datasetLabelParams,graphLearningCanvas,labelFields,nodeParams,normalizeCanvas,templateGraph} from './flow-graph.js'

export const starters={
  model:['分类建模','逻辑回归 · 分类评估与预测明细'],
  regression:['回归建模','线性回归 · 误差分析与预测明细'],
  rules:['规则挖掘','单特征挖掘 · 规则策略评估'],
  exploration:['变量探索','字段概况、分布与交叉统计'],
  features:['三方变量评估','分箱、区分能力与稳定性分析'],
  graph:['图建模','图目标划分、模型训练与评估']
}

// 使用公开目录和编辑器原有示例搭建普通可编辑节点，不创建任务或覆盖已有画布。
export function starterGraph(kind,catalog,dataset,{target,features=[],positive=1,direction='LR'}={}){
  if(kind==='graph'){
    const graph=normalizeCanvas(graphLearningCanvas(dataset),catalog)
    graph.direction=direction
    arrangeNodes(graph,catalog,direction)
    return graph
  }
  const node=(id,op,params)=>({id,op,params:{...nodeParams(op,catalog),...params}})
  const source=node('source','pandas_frame',{dataset_id:dataset.id,revision:dataset.revision||1})
  // undefined 表示使用数据集定义，空字符串则是用户明确选了无标签探索。
  const defaults=target===undefined&&kind!=='regression'?datasetLabelParams(dataset):null
  const label=node('label','label_definition',defaults||{target,positive_label:positive,task_type:kind==='regression'?'regression':'classification'})
  const hasLabel=!!(target||defaults)
  if(defaults){
    const excluded=new Set(labelFields(defaults,dataset.columns||[]).filter(c=>c.labelSource||c.labelField).map(c=>c.name))
    features=features.filter(name=>!excluded.has(name))
  }
  if(kind==='features'||kind==='exploration'){
    const report=node('report',kind==='features'?'feature_batch_report':'exploration_report',{features:[...features]})
    const nodes=hasLabel?[source,label,report]:[source,report]
    const edges=hasLabel?[{source:source.id,target:label.id,source_port:'out',target_port:'in'}]:[]
    edges.push({source:hasLabel?label.id:source.id,source_port:hasLabel?'data':'out',target:report.id,
      ...(kind==='features'?{target_port:'sample',input_order:1}:{target_port:'in'})})
    const graph={version:2,direction,nodes,edges,groups:[]}
    arrangeNodes(graph,catalog,direction)
    return graph
  }
  const fields=node('fields','field_set',{mode:'keep',fields:[...features]})
  const graph=templateGraph(kind==='rules'?'rules':'model',catalog,dataset,source,direction,{current:{nodes:[source,label,fields],edges:[]}})
  // 单链按准备数据、建模评估分两行，避免六七个节点在普通屏幕上缩小到难以阅读。
  if(direction==='LR'){
    const ordered=[...graph.nodes].sort((a,b)=>a.x-b.x)
    const start=ordered.findIndex(n=>catalog[n.op].family==='split_dataset')
    if(start>0){
      const shift=ordered[start].x-ordered[0].x
      for(const n of ordered.slice(start)){n.x-=shift;n.y+=202}
    }
  }
  return graph
}
