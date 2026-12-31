import {runningStatuses} from './exploration.js'
import {graphLabels,inputPorts,outputPorts} from './flow-graph.js'
import {operatorTitle} from './flow-node-display.js'

// 编辑页和历史任务共用一份状态。孤立的标签定义可保存在画布上，执行时会跳过。
export function flowNodeStates(graph,status,execution){
  if(!status)return undefined
  const completed=new Set(execution?.completed)
  const connected=new Set(graph.edges.flatMap(e=>[e.source,e.target]))
  return Object.fromEntries(graph.nodes.map(n=>{
    let state='待运行'
    if(n.op==='label_definition'&&!connected.has(n.id))state='未参与'
    else if(completed.has(n.id)||status==='成功')state='已完成'
    else if(n.id===execution?.current)state=status
    else if(!runningStatuses.includes(status))state=execution?'未运行':'无记录'
    return [n.id,state]
  }))
}

export function nodeName(node,catalog){
  return node.title||(catalog[node.op]?operatorTitle(node.op,catalog[node.op]):node.op)
}

const nextByType={
  frame:['exploration_report','feature_batch_report','temporal_graph'],
  graph_data:['split_graph'],
  artifact:['evaluate_report','comparison_report','custom_report'],
  regression_artifact:['regression_report','custom_report'],
  graph_model:['graph_report'],
  rules:['combine_rules','comparison_report']
}

// 建议只针对实际输出端口。报告可追加的样本端口不能代替主模型输入。
export function outputPaths(node,graph,catalog){
  const byId=new Map(graph.nodes.map(n=>[n.id,n]))
  const outgoing=graph.edges.filter(e=>e.source===node.id)
  return outputPorts(node,catalog,graph).map(port=>{
    const linked=outgoing.filter(e=>(e.source_port||'out')===port.id)
      .map(e=>byId.get(e.target)).filter(Boolean)
    const suggestions=[]
    const temporalSplit=node.op==='split_graph'&&graph.edges.some(e=>e.target===node.id&&byId.get(e.source)?.op==='temporal_graph')
    for(const op of temporalSplit?['GCN']:nextByType[port.type]||[]){
      const spec=catalog[op]
      if(!spec||spec.unavailable||spec.legacy||linked.some(n=>n.op===op))continue
      const slot=inputPorts(op,catalog).find(p=>(p.types||spec.inputs).includes(port.type))
      if(slot)suggestions.push({op,label:spec.label,slot:slot.id})
    }
    return {...port,kind:port.type==='frame'?'数据表':graphLabels[port.type]||port.label,
      linked:[...new Set(linked)],suggestions}
  })
}

export function expectedOutput(node,spec){
  if(spec.output==='report'){
    if(['evaluate_report','regression_report'].includes(node.op))return 'Excel 评估报告、预测明细 CSV'
    if(node.op==='graph_report'&&node.params.with_plots)return 'Excel 图模型报告、交互图'
    return 'Excel 分析报告'
  }
  if(spec.output==='graph_model')return '可下载的图模型'
  if(node.op==='temporal_graph')return '带时间权重的图数据集，接图目标划分、GCN 和图模型报告'
  if(['artifact','regression_artifact'].includes(spec.output))return '可下载、发布的模型或策略'
  if(spec.output==='selected')return '筛选汇总、字段明细和筛选结果'
  if(spec.data_source)return spec.output==='graph_data'?'图快照与规模摘要':'数据表与行列数'
  if(spec.output==='rules')return '候选规则，接入规则集策略后可评估'
  if(spec.output==='pipeline')return '特征流水线，接入模型后拟合'
  if(['frame','partitions'].includes(spec.output))return '传给下游的数据表，作为末节点时导出 Parquet'
  return graphLabels[spec.output]||'节点运行摘要'
}

export function fileKind(file){
  if(file.endsWith('.xlsx'))return {label:'Excel 报告',workbook:true}
  if(file.startsWith('model_')&&file.endsWith('.joblib'))return {label:'模型或策略',publish:true}
  if(file.endsWith('.parquet'))return {label:'数据表'}
  if(file.startsWith('graph_')&&file.endsWith('.pkl'))return {label:'图模型'}
  if(file.startsWith('selection_')&&file.endsWith('.csv'))return {label:'筛选明细'}
  if(file.endsWith('.csv'))return {label:file.startsWith('predictions_')?'预测明细':'数据明细'}
  if(file.endsWith('.html'))return {label:'交互图'}
  if(file.endsWith('.py'))return {label:'执行脚本'}
  if(file.startsWith('rules_'))return {label:'规则明细'}
  if(file.startsWith('tuning_'))return {label:'调参记录'}
  return {label:'结果文件'}
}

// 不按展示名或文件名前缀猜测归属。同名节点和多端口都用执行清单的稳定标识。
export function resultEntries(graph,catalog,job){
  const outputs=job.result?.node_outputs||{},owned=new Set(),entries=[]
  for(const [index,node] of graph.nodes.entries()){
    const output=Object.hasOwn(outputs,node.id)?outputs[node.id]:null
    if(!output)continue
    const files=output.files||[]
    files.forEach(f=>owned.add(f))
    entries.push({id:node.id,name:nodeName(node,catalog),number:index+1,output,
      category:catalog[node.op]?.group,rank:files.some(f=>fileKind(f).workbook)?0:files.length?1:2})
  }
  const files=(job.artifacts||[]).filter(f=>!owned.has(f))
  if(files.length)entries.push({id:null,name:'流程文件',output:{files},rank:3})
  return entries.sort((a,b)=>a.rank-b.rank)
}
