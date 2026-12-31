// 画布存储业务节点和有向边，坐标与执行顺序相互独立。
import {overdueCondition} from './field-labels.js'
export const graphLabels={frame:'DataFrame',partitions:'分区数据集',data:'数据',samples:'训练 / 评估样本',pipeline:'特征流水线',rules:'候选规则',artifact:'推理制品',regression_artifact:'回归模型制品',report:'评估报告',selected:'筛后数据与已拟合筛选器',fitted:'已拟合筛选器'}
export const optionLabels={keep:'保留',exclude:'剔除',binary:'手工二叉树',multiway:'手工多叉树',inner:'inner · 共同字段',outer:'outer · 全部字段',left:'left · 左表字段',right:'right · 右表字段',condition:'按条件',time:'按时间',group:'按分组',ratio:'按比例',cutoff:'按时间边界',random:'随机拆分',oot:'时间外验证',quantile:'等频',uniform:'等距',tree:'决策树',or:'任一命中',and:'全部命中'}
export const clone=value=>JSON.parse(JSON.stringify(value))
Object.assign(optionLabels,{keep:'仅保留字段集',exclude:'剔除字段集'})

// 画布连线和训练沿用原列名，节点摘要与字段选项使用对应的展示条件。
export function flowOverdueLabels(p){
  const op=p.overdue_operator||'>'
  const dpds=Array.isArray(p.dpds)?p.dpds:[]
  return (p.overdue||[]).flatMap(tag=>dpds.map(dpd=>({
    name:op==='>'?tag+'_'+dpd+'+':tag+op+dpd,
    title:overdueCondition(tag,op,dpd)
  })))
}

export function labelFields(p,columns){
  let names,sources,overdue
  if(p.label_mode==='python'){
    names=p.target_order||[]
    sources=p.opaque_sources&&!p.source_fields?.length?columns.map(c=>c.name):[...(p.inferred_sources||[]),...(p.source_fields||[])]
  }else if(p.label_mode==='overdue'){
    sources=p.overdue||[]
    overdue=flowOverdueLabels(p)
    names=overdue.map(item=>item.name)
  }else if(p.target&&typeof p.target==='object'){
    names=p.target_order?.length?p.target_order:Object.keys(p.target)
    sources=Object.values(p.target).map(v=>v?.field)
  }else names=sources=[p.target,...(p.evaluation_targets||[])].filter(Boolean)
  const result=new Map(columns.map(c=>[c.name,c.labelField||sources.includes(c.name)
    ?{...c,labelSource:true,labelField:false,primaryLabel:false,regressionTarget:false}:c]))
  for(const [index,name] of names.entries())result.set(name,{
    ...result.get(name),name,kind:'numeric',
    ...(p.task_type==='regression'?{regressionTarget:true}:{unique:2,values:[{value:0},{value:1}]}),
    labelField:true,primaryLabel:name===names[p.primary_index||0],
    ...(overdue?{overdueTitle:overdue[index].title}:{})
  })
  return [...result.values()]
}
export function projectedFields(p,columns){
  const selected=new Set(p.fields||[]),report=new Set([p.date,...[p.group||[]].flat(),p.amount,...(p.report_fields||[])].filter(Boolean))
  const training=new Set(p.train_roles||[])
  const reserved=columns.filter(c=>c.labelField||c.reportField||c.reportOnly||report.has(c.name)).map(c=>report.has(c.name)?{...c,reportField:true,reportOnly:!training.has(c.name)}:c)
  const candidates=columns.filter(c=>(!c.labelSource||p.mode==='keep')&&!c.labelField&&!c.reportField&&!c.reportOnly&&!report.has(c.name)).map(c=>c.labelSource?{...c,labelSource:false}:c)
  const byName=new Map(candidates.map(c=>[c.name,c]))
  return [...(p.mode==='keep'?[...selected].map(n=>byName.get(n)).filter(Boolean):candidates.filter(c=>!selected.has(c.name))),...reserved]
}
Object.assign(graphLabels,{graph_data:'图数据集',graph_split:'图目标划分',graph_model:'图模型制品',graph_search:'图验证搜索配置'})
graphLabels.tuning='超参数搜索配置'
Object.assign(graphLabels,{label_config:'标签定义',regression_samples:'回归建模样本',split_pair:'训练 / 评估分区'})
Object.assign(optionLabels,{auto:'自动（分类 AUC / 回归 RMSE）',tpe:'TPE 贝叶斯搜索',grid:'网格搜索',auc:'AUC',ks:'KS',rmse:'RMSE',mae:'MAE',mse:'MSE',r2:'R²'})
Object.assign(optionLabels,{optuna:'Optuna 搜索',accuracy:'准确率',macro_f1:'宏平均 F1',f1:'F1',log_loss:'对数损失',brier:'Brier 分数'})

export function mergedFields(left,right,params){
  const shared=params.on?.length?params.on:(params.left_on||[]).filter((name,i)=>name===params.right_on?.[i])
  const used=new Set(shared),lhs=new Set(left.map(c=>c.name)),rhs=new Set(right.map(c=>c.name))
  const suffixes=params.suffixes||['_x','_y']
  const renamed=(field,suffix)=>lhs.has(field.name)&&rhs.has(field.name)&&!used.has(field.name)
    ? {...field,name:field.name+suffix}:field
  return [...left.map(c=>renamed(c,suffixes[0])),...right.filter(c=>!used.has(c.name)).map(c=>renamed(c,suffixes[1]))]
}

export function selectorInputType(n,catalog,graph,visited=new Set(),memo=new Map()){
  const link=graph?.edges.find(e=>e.target===n.id&&(e.target_port||'in')==='in')
  const parent=link&&graph.nodes.find(p=>p.id===link.source)
  if(!parent||visited.has(n.id))return 'frame'
  visited.add(n.id)
  return outputPorts(parent,catalog,graph,visited,memo).find(p=>p.id===(link.source_port||'out'))?.type||'frame'
}
export const frameMethod=op=>['field_set','label_definition','derive_feature'].includes(op)
const slotNumber=slot=>Number(slot?.split('_')[1]||1)
const methodOutput=(op,slot)=>(op==='label_definition'?'data':'out')+(slot||'in').slice(2)
export function dataLinks(n,graph){
  return (graph?.edges||[]).filter(e=>e.target===n.id&&e.target_port!=='labels')
    .sort((a,b)=>slotNumber(a.target_port)-slotNumber(b.target_port))
}
export function methodLink(n,graph,port){
  return dataLinks(n,graph).find(e=>methodOutput(n.op,e.target_port)===port)
}
function upstreamLabel(n,graph,visited,port){
  if(!n||visited.has(n.id))return null
  if(n.op==='label_definition'||n.op==='define_labels')return n
  visited.add(n.id)
  const links=(graph?.edges||[]).filter(e=>e.target===n.id&&e.target_port!=='tuning'&&
    (!frameMethod(n.op)||e.target_port==='labels'||methodOutput(n.op,e.target_port)===port)).sort((a,b)=>Number(b.target_port==='labels')-Number(a.target_port==='labels'))
  for(const link of links){
    const label=upstreamLabel(graph.nodes.find(p=>p.id===link.source),graph,visited,link.source_port||'out')
    if(label)return label
  }
  return null
}
export function labelTask(n,graph,visited=new Set(),port='out'){
  const label=upstreamLabel(n,graph,visited,port)
  return label?(label.params.task_type||'classification'):null
}
export function outputPorts(n,catalog,graph,visited=new Set(),memo=new Map()){
  if(memo.has(n.id))return memo.get(n.id)
  const ports=resolveOutputs(n,catalog,graph,visited,memo)
  memo.set(n.id,ports)
  return ports
}
function resolveOutputs(n,catalog,graph,visited,memo){
  if(frameMethod(n.op)){
    const ports=n.op==='label_definition'?[{id:'out',label:'标签规则',type:'label_config',binding:'标签配置'}]:[]
    const links=dataLinks(n,graph)
    if(!links.length)ports.push({id:methodOutput(n.op,'in'),label:'数据 1',type:'frame',binding:'对输入数据应用本节点配置'})
    for(const e of links){
      const parent=graph.nodes.find(p=>p.id===e.source)
      const path=new Set(visited)
      path.add(n.id)
      const source=parent&&!path.has(parent.id)?outputPorts(parent,catalog,graph,path,memo).find(p=>p.id===(e.source_port||'out')):null
      const id=methodOutput(n.op,e.target_port)
      let type=n.op==='field_set'?source?.type||'frame':'frame'
      if(type!=='frame'&&graph.edges.some(link=>link.target===n.id&&link.target_port==='labels'))
        type=labelTask(n,graph,new Set(),id)==='regression'?'regression_samples':'samples'
      ports.push({id,label:'数据 '+slotNumber(e.target_port),type,binding:[parent?.title||catalog[parent?.op]?.label||e.source,source?.label].filter(Boolean).join(' · ')})
    }
    return ports
  }
  if(catalog[n.op]?.output_ports)return catalog[n.op].output_ports
  if((catalog[n.op]?.family||n.op)==='split_dataset'){
    const ports=(n.params.parts||[]).map(p=>({id:p.id,label:p.name,type:'frame',binding:'['+JSON.stringify(p.id)+']'}))
    if(n.op!=='split_dataset'&&ports.length===2){
      const task=labelTask(n,graph)
      ports.push({id:'@samples',label:'建模样本',type:task==='regression'?'regression_samples':task?'samples':'split_pair',binding:'.samples'})
    }
    return ports
  }
  if(n.op==='define_labels'){
    const type=graph?.edges.some(e=>e.target===n.id&&e.target_port==='test')?
      (n.params.task_type==='regression'?'regression_samples':'samples'):'frame'
    return [{id:'out',label:type==='frame'?'数据表':'建模样本',type,binding:'返回值'}]
  }
  const type=catalog[n.op]?.output
  if(type==='selected')return [{id:'out',label:'筛后数据',binding:'.out',type:selectorInputType(n,catalog,graph,visited,memo)},{id:'fitted',label:'已拟合筛选器',binding:'.fitted',type:'fitted'}]
  const ports=type?[{id:'out',type,label:type==='report'?'评估报告':n.op==='split_samples'?'训练＋评估':'输出',binding:'返回值'}]:[]
  if(n.op==='split_samples')ports.push({id:'train',label:'训练集',binding:'.train',type:'frame'},{id:'test',label:'评估集',binding:'.test',type:'frame'})
  return ports
}
export function inputPorts(node,catalog,graph){
  const op=node.op||node
  if(frameMethod(op)){
    const linked=new Set(dataLinks(node,graph).map(e=>slotNumber(e.target_port)))
    let next=1
    while(linked.has(next))next++
    return [...[...linked,next].sort((a,b)=>a-b).map(i=>({id:i===1?'in':'in_'+i,label:'数据 '+i,binding:'输入',types:(catalog[op]?.inputs||[]).filter(t=>t!=='label_config')})),
      ...(catalog[op]?.input_ports||[]).filter(p=>p.id==='labels')]
  }
  if(catalog[op]?.repeat_inputs)return catalog[op].repeat_inputs.flatMap(({prefix,label,types})=>{
    const linked=new Set((graph?.edges||[]).filter(e=>e.target===node.id&&e.target_port?.startsWith(prefix+'_')).map(e=>Number(e.target_port.split('_')[1])))
    let next=1
    while(linked.has(next))next++
    return [...linked,next].sort((a,b)=>a-b).map(i=>({id:prefix+'_'+i,label:label+' '+i,types,binding:prefix+'_'+i}))
  })
  if(catalog[op]?.input_ports)return catalog[op].input_ports
  if(op==='combine_rules')return Array.from({length:node.rule_inputs||1},(_,i)=>({id:'group_'+(i+1),label:'规则组 '+(i+1),binding:'groups['+i+']'}))
  // 兼容只有 Python 形参映射的历史目录。当前目录直接返回 input_ports。
  const spec=catalog[op]
  if(!spec?.inputs?.length)return []
  return Object.entries(spec.input_parameters||{in:'in'}).map(([id,binding])=>({id,binding,label:id==='in'?'上游节点':id}))
}

function upgradeOperator(node,catalog){
  const original=catalog[node.op]
  if(!original?.legacy||['split_dataset','split_samples','null_filter','iv_filter'].includes(node.op))return
  const params={...original.defaults,...node.params}
  let key
  if(node.op==='woe_encode')key='WOEEncoder'
  else if(node.op==='score_model')key='StandardScoreTransformer'
  else key=Object.keys(catalog).find(k=>{
    const spec=catalog[k]
    return spec.family===node.op && !spec.input_parameters?.unlabeled && Object.entries(spec.fixed).every(([name,value])=>params[name]===value)
  })
  const spec=catalog[key]
  if(!spec)return
  const next=clone(spec.defaults)
  for(const [name,value] of Object.entries(params)){
    if(Object.hasOwn(spec.fixed,name))continue
    if(Object.hasOwn(next,name))next[name]=value
    else if(Object.hasOwn(spec.class_options,name))next.options[name]=value
    else return
  }
  node.op=key
  node.params=next
}

export function normalizeCanvas(data,catalog={}){
  const g=clone(data)
  const nodes=new Map(g.nodes.map(n=>[n.id,n]))
  const last=new Map(), pending=[]
  for(const e of g.edges){
    const op=nodes.get(e.target)?.op, ports=catalog[op]?.input_ports
    if(!ports)continue
    if(op==='combine_rules'&&ports.some(p=>p.multiple)&&(!e.target_port||e.target_port==='in'))e.target_port='group'
    const legacy=/^([a-z]+)_([1-9]\d*)$/.exec(e.target_port)
    const port=ports.find(p=>p.multiple&&(p.id===e.target_port||p.id===legacy?.[1]))
    if(!port)continue
    const key=JSON.stringify([e.target,port.id])
    if(legacy){e.target_port=port.id;e.input_order=Number(legacy[2])}
    if(e.input_order!=null)last.set(key,Math.max(last.get(key)||0,e.input_order))
    else pending.push([e,key])
  }
  for(const [e,key] of pending){e.input_order=(last.get(key)||0)+1;last.set(key,e.input_order)}
  for(const node of g.nodes){
    upgradeOperator(node,catalog)
    const spec=catalog[node.op]
    if(spec?.defaults&&!spec.legacy)node.params={...clone(spec.defaults),...node.params}
  }
  g.direction=g.direction||'LR'
  for(const node of g.nodes.filter(n=>n.op==='combine_rules')){
    const links=g.edges.filter(e=>e.target===node.id)
    if(links.every(e=>!e.target_port||e.target_port==='in'))
      links.forEach((e,i)=>{e.target_port='group_'+(i+1)})
    node.rule_inputs=Math.max(node.rule_inputs||1,links.length)
  }
  return g
}

// 复制组框时递归包含成员，只保留两端都在副本中的业务连线。
export function canvasFragment(graph,selectedIds){
  const ids=new Set(selectedIds),groups=graph.groups||[]
  const byId=new Map(groups.map(group=>[group.id,group]))
  for(const id of ids){
    for(const child of byId.get(id)?.children||[])ids.add(child)
  }
  return clone({
    nodes:graph.nodes.filter(node=>ids.has(node.id)),
    groups:groups.filter(group=>ids.has(group.id)),
    edges:graph.edges.filter(edge=>ids.has(edge.source)&&ids.has(edge.target))
  })
}

export function nodeSize(node={}){
  return {width:node.width??200,height:node.height??96}
}

// 选中组框时只组合整组，不把它的后代重复加入新组。
export function groupingSelection(graph,selectedIds){
  const all=[...graph.nodes,...graph.groups||[]],parent=new Map()
  for(const group of graph.groups||[])for(const id of group.children)parent.set(id,group.id)
  const selected=new Set(selectedIds)
  const members=all.filter(item=>{
    if(!selected.has(item.id))return false
    const seen=new Set([item.id])
    let id=parent.get(item.id)
    while(id!==undefined){
      if(seen.has(id)||selected.has(id))return false
      seen.add(id);id=parent.get(id)
    }
    return true
  })
  const container=parent.get(members[0]?.id)
  return {members:members.every(item=>parent.get(item.id)===container)?members:[],parent:container}
}

export function groupSelection(graph,selectedIds,id){
  const {members,parent}=groupingSelection(graph,selectedIds)
  if(members.length<2)return null
  const children=members.map(item=>item.id)
  const group={id,title:'分组',...groupBounds(members),children}
  const groups=graph.groups??=[]
  groups.push(group)
  let ancestor=groups.find(item=>item.id===parent)
  if(ancestor)ancestor.children=[...ancestor.children.filter(child=>!children.includes(child)),id]
  const byId=new Map([...graph.nodes,...groups].map(item=>[item.id,item]))
  while(ancestor){
    Object.assign(ancestor,groupBounds(ancestor.children.map(child=>byId.get(child))))
    ancestor=groups.find(item=>item.children.includes(ancestor.id))
  }
  return group
}

// 删除组框仅解组，原有成员提升到上一级；显式选中的算子仍按删除处理。
export function removeCanvasNodes(graph,selectedIds){
  const removed=new Set(selectedIds),groups=new Map((graph.groups||[]).map(g=>[g.id,g]))
  const expand=id=>!removed.has(id)?[id]:(groups.get(id)?.children||[]).flatMap(expand)
  graph.nodes=graph.nodes.filter(n=>!removed.has(n.id))
  graph.groups=(graph.groups||[]).filter(g=>!removed.has(g.id)).map(g=>({...g,children:g.children.flatMap(expand)}))
  graph.edges=graph.edges.filter(e=>!removed.has(e.source)&&!removed.has(e.target))
}

const arrangementAxes={
  left:['x','width',-1],centerX:['x','width',0],right:['x','width',1],
  top:['y','height',-1],centerY:['y','height',0],bottom:['y','height',1],
  distributeX:['x','width'],distributeY:['y','height']
}

// 以选区外框为对齐基准；分布按节点边缘之间的净间距计算。
export function selectionPositions(nodes,command){
  const [axis,size,side]=arrangementAxes[command]||[]
  if(!axis||nodes.length<(side===undefined?3:2))return []
  const start=n=>n[axis]-n[size]/2,end=n=>n[axis]+n[size]/2
  const position=(n,value)=>({id:n.id,x:n.x,y:n.y,[axis]:value})
  if(side!==undefined){
    const low=Math.min(...nodes.map(start)),high=Math.max(...nodes.map(end))
    const target=side===0?(low+high)/2:side<0?low:high
    return nodes.map(n=>position(n,target-side*n[size]/2))
  }
  const sorted=[...nodes].sort((a,b)=>a[axis]-b[axis])
  let cursor=start(sorted[0])
  const available=end(sorted[sorted.length-1])-cursor-sorted.reduce((total,n)=>total+n[size],0)
  const gap=available>=0?available/(sorted.length-1):24
  return sorted.map(n=>{
    const result=position(n,cursor+n[size]/2)
    cursor+=n[size]+gap
    return result
  })
}

export function portSpacing(node,count,direction){
  return (direction==='TB'?node.width:node.height)/(count+1)
}

export function portPosition(node,side,index,count,direction){
  const sign=side==='in'?-1:1,offset=(index-(count-1)/2)*portSpacing(node,count,direction)
  if(direction==='TB')return {x:node.x+offset,y:node.y+sign*node.height/2}
  return {x:node.x+sign*node.width/2,y:node.y+offset}
}

export function nodeSummary({op,params:p={}},spec,sourceCaption,models){
  if(op==='label_definition'||op==='define_labels'){
    const prefix=op==='label_definition'?(p.task_type==='regression'?'回归':'分类')+' · ':''
    const index=p.primary_index||0
    if(p.label_mode==='overdue'){
      const labels=flowOverdueLabels(p)
      return prefix+(labels[index]?.title||'待定义标签')+(labels.length>1?'（共 '+labels.length+' 个口径）':'')
    }
    const title=typeof p.target==='string'?p.target:(p.target_order||Object.keys(p.target||{}))[index]
    return prefix+(title||(op==='label_definition'?'待配置':'待定义标签'))
  }
  if(op==='mine_tree_rules')return (optionLabels[p.mode||'binary'])+' · LIFT ≥ '+(p.min_lift??1)
  if(op==='feature_batch_report')return p.group_col?'按 '+p.group_col+' 独立分析':'逐样本独立分箱'
  if(op==='comparison_report')return '按样本与标签评估'
  if(op==='exploration_report')return p.features?.join('、')||'沿用上游字段'
  if(op==='field_set')return optionLabels[p.mode]+' · '+(p.fields||[]).length+' 个字段'
  if(op==='configure_search')return Object.keys(typeof p.search_space==='object'&&p.search_space||{}).length+' 个参数 · '+(p.cv===null?'单次留出':(p.cv??3)+' 折')+' · '+p.n_trials+' 次试验'
  if(op==='temporal_graph')return (p.user_col?'用户图':'订单节点')+(p.objective==='regression'?'回归':'分类')+' · '+(p.freq||'D')
  if(op==='graph_search')return (p.search_method==='optuna'?'Optuna · '+(p.n_trials??20)+' 次试验':'网格搜索')+' · '+(p.metric==='auto'?'自动选指标':optionLabels[p.metric||'log_loss'])
  if(spec.graph_input){
    const kind=spec.graph_input.graph_type==='heterogeneous'?'异构图':'同构图'
    return p.params?.max_epochs?kind+' · 最多 '+p.params.max_epochs+' 轮':kind
  }
  if(spec.family==='split_dataset')return (p.parts?.length||0)+' 份数据集'
  if(op==='merge_frames')return (p.how||'inner')+' · '+(p.on?.join('、')||p.left_on?.join('、')||'待选关联键')
  if(spec.custom)return 'Python · '+spec.signature.replace(/^def |:$/g,'')
  if(spec.data_source)return p.dataset_id?[sourceCaption||'数据集快照',p.revision&&'v'+p.revision].filter(Boolean).join(' · '):'待配置数据来源'
  if(spec.selector_options){
    const threshold=p.options?.threshold??spec.selector_options.threshold?.default
    if(threshold!=null)return '阈值 '+threshold
    if(p.options?.selectors?.length)return p.options.selectors.length+' 个筛选步骤'
    return op
  }
  if(spec.family && !spec.fixed.model){
    const summary=Object.entries(p.options||{}).slice(0,2).map(([key,value])=>key+'='+JSON.stringify(value))
    if(p.max_bins)summary.unshift('最多 '+p.max_bins+' 箱')
    return summary.join(' · ')||spec.class_name
  }
  if(spec.fixed?.model)return Object.keys(p.params||{}).length+' 项自定义参数 · 种子 '+p.seed
  const method=optionLabels[p.method]||p.method
  switch(op){
    case 'split_dataset':return [method,(p.parts?.length||0)+' 份数据集'].filter(Boolean).join(' · ')
    case 'concat_frames':return optionLabels[p.join]||p.join
    case 'pair_samples':
    case 'read_source':return [p.target&&'目标 '+p.target,p.all_features?'全部特征':(p.features?.length||0)+' 个特征'].filter(Boolean).join(' · ')
    case 'split_samples':return p.method==='oot'?'时间外 · '+(p.cutoff||'待选日期'):'留出 '+Math.round(p.test_ratio*100)+'%'
    case 'derive_feature':return p.field_name+(p.expression?' = '+p.expression:'')
    case 'null_filter':
    case 'iv_filter':return '阈值 '+p.threshold
    case 'apply_selection':return '复用已拟合的筛选器'
    case 'woe_encode':return '平滑系数 '+p.regularization
    case 'bin_features':return method+' · 最多 '+p.max_bins+' 箱'
    case 'train_model':
    case 'train_regression':return models?.[p.model]?.name||p.model
    case 'calibrate_model':return p.method+' · 正类 '+p.positive_label
    case 'score_model':return '基准 '+p.base_score+' · PDO '+p.pdo
    case 'mine_rules':return 'LIFT ≥ '+p.min_lift+' · 前 '+p.top_n+' 条'
    case 'define_rule':return p.expression||p.name
    case 'combine_rules':return optionLabels[p.logic]
    case 'evaluate_report':return '评估分箱数 '+p.bins
    case 'regression_report':return 'MAE · RMSE · R²'
    default:return graphLabels[spec.output]||spec.label
  }
}

export function groupBounds(items){
  const left=Math.min(...items.map(n=>n.x-nodeSize(n).width/2))-22
  const right=Math.max(...items.map(n=>n.x+nodeSize(n).width/2))+22
  const top=Math.min(...items.map(n=>n.y-nodeSize(n).height/2))-44
  const bottom=Math.max(...items.map(n=>n.y+nodeSize(n).height/2))+22
  return {x:(left+right)/2,y:(top+bottom)/2,width:right-left,height:bottom-top}
}

// 不连通的流程独立居中，避免孤立节点或空组框把主流程挤偏。
function arrangeSiblings(items,edges,direction){
  const byId=new Map(items.map(n=>[n.id,n])),neighbors=new Map(items.map(n=>[n.id,new Set()]))
  for(const {source,target} of edges){neighbors.get(source).add(target);neighbors.get(target).add(source)}
  const seen=new Set(),axis=direction==='TB'?'x':'y',size=direction==='TB'?'width':'height'
  let cursor=32
  for(const item of items){
    if(seen.has(item.id))continue
    const ids=new Set([item.id])
    for(const id of ids){seen.add(id);for(const next of neighbors.get(id))ids.add(next)}
    const component=items.filter(n=>ids.has(n.id))
    arrangeComponent(component,edges.filter(e=>ids.has(e.source)),direction)
    const low=Math.min(...component.map(n=>n[axis]-nodeSize(n)[size]/2))
    const high=Math.max(...component.map(n=>n[axis]+nodeSize(n)[size]/2))
    for(const id of ids)byId.get(id)[axis]+=cursor-low
    cursor+=high-low+60
  }
}

// 同级元素优先按外框中心排布；端口偏移只用于居中效果相同的排列之间择优。
function arrangeComponent(items,edges,direction){
  const vertical=direction==='TB',levels=new Map(),layers=[],axis=vertical?'x':'y',size=vertical?'width':'height'
  const byId=new Map(items.map(n=>[n.id,n])),half=n=>nodeSize(n)[size]/2
  const outgoing=new Map(items.map(n=>[n.id,new Set()])),incoming=new Set()
  for(const {source,target} of edges){outgoing.get(source).add(target);incoming.add(target)}
  // 流程可以离开分组后再次进入，只在布局计算中跳过回边。
  const visiting=new Set(),visited=new Set(),order=[]
  function visit(id){
    if(visited.has(id))return
    visiting.add(id)
    for(const target of outgoing.get(id)){
      if(visiting.has(target))outgoing.get(id).delete(target)
      else visit(target)
    }
    visiting.delete(id);visited.add(id);order.push(id)
  }
  for(const n of items)if(!incoming.has(n.id))visit(n.id)
  for(const n of items)visit(n.id)
  const topological=order.reverse()
  for(const id of topological)for(const target of outgoing.get(id)){
    levels.set(target,Math.max(levels.get(target)||0,(levels.get(id)||0)+1))
  }
  const parents=new Map(items.map(n=>[n.id,new Set()]))
  for(const [source,targets] of outgoing)for(const target of targets)parents.get(target).add(source)
  // 最早层次只是初值。让短支路贴近汇合层，避免把无前驱的辅助输入全部塞进首层。
  // 每次移动都保持依赖先后，并缩短总跨层距离；距离相同时优先贴近直接下游。
  const lastLevel=Math.max(...items.map(n=>levels.get(n.id)||0))
  for(let pass=0;pass<items.length;pass++){
    let changed=false
    for(const id of [...topological].reverse()){
      const before=parents.get(id),after=outgoing.get(id),current=levels.get(id)||0
      const low=before.size?Math.max(...[...before].map(p=>(levels.get(p)||0)+1)):0
      const high=after.size?Math.min(...[...after].map(n=>(levels.get(n)||0)-1)):lastLevel
      const next=after.size>=before.size&&after.size?high:low
      if(next!==current){levels.set(id,next);changed=true}
    }
    if(!changed)break
  }
  for(const n of items)(layers[levels.get(n.id)||0]??=[]).push(n)
  let start=32
  for(const layer of layers){
    const span=Math.max(...layer.map(n=>nodeSize(n)[vertical?'height':'width']))
    // 从稳定的成员顺序出发；上次布局的坐标（尤其是切换方向前的列号）不参与破平。
    let cursor=-layer.reduce((sum,n)=>sum+2*half(n),40*(layer.length-1))/2
    for(const n of layer){
      n[vertical?'y':'x']=start+span/2
      n[axis]=cursor+half(n);cursor+=2*half(n)+40
    }
    start+=span+66
  }
  // 在同层交换直属成员（包括不同尺寸的子组）。比较另一端的实际端口顺序，
  // 跨子组的端口使用相对组框的偏移，因此外层也能看见组内分支的上下关系。
  const neighbors=new Map(items.map(n=>[n.id,[]]))
  for(const e of edges){
    neighbors.get(e.source).push({node:byId.get(e.target),offset:e.targetOffset})
    neighbors.get(e.target).push({node:byId.get(e.source),offset:e.sourceOffset})
  }
  function crossingGain(a,b){
    let gain=0
    for(const p of neighbors.get(a.id))for(const q of neighbors.get(b.id)){
      if((levels.get(p.node.id)||0)===(levels.get(q.node.id)||0))
        gain+=Math.sign(p.node[axis]+p.offset-q.node[axis]-q.offset)
    }
    return gain
  }
  for(let sweep=0;sweep<6;sweep++){
    let changed=false
    for(const layer of sweep%2?[...layers].reverse():layers){
      for(let i=1;i<layer.length;i++){
        const a=layer[i-1],b=layer[i]
        if(crossingGain(a,b)<=0)continue
        const low=a[axis]-half(a),high=b[axis]+half(b)
        b[axis]=low+half(b);a[axis]=high-half(a)
        layer[i-1]=b;layer[i]=a;changed=true
      }
    }
    if(!changed)break
  }
  const center=ids=>{
    const nodes=[...ids].map(id=>byId.get(id))
    return (Math.min(...nodes.map(n=>n[axis]-half(n)))+Math.max(...nodes.map(n=>n[axis]+half(n))))/2
  }
  function targets(n){
    const result=[]
    // 多个端口指向同一个元素只计一次；分叉/汇合由整体范围决定中心。
    for(const [links,reverse] of [[parents,outgoing],[outgoing,parents]]){
      const ids=links.get(n.id)
      if(ids.size>1||ids.size===1&&reverse.get([...ids][0]).size===1)result.push(center(ids))
    }
    return result
  }
  function alignLayer(layer,placedNeighbors){
    // 扣除各成员的半宽或半高及净间距后，相邻中心的偏移量必须单调不减。
    const blocks=[],offsets=[]
    let cursor=0
    for(let i=0;i<layer.length;i++){
      const n=layer[i],linked=placedNeighbors.get(n.id)
      const wanted=linked.size?[center(linked)]:targets(n)
      const target=wanted.length?wanted.reduce((a,b)=>a+b,0)/wanted.length:n[axis]
      offsets.push(cursor+half(n))
      cursor+=2*half(n)+40
      blocks.push({start:i,count:1,mean:target-offsets[i]})
      while(blocks.length>1){
        const a=blocks.at(-2),b=blocks.at(-1)
        if(a.mean<=b.mean)break
        a.mean=(a.mean*a.count+b.mean*b.count)/(a.count+b.count)
        a.count+=b.count;blocks.pop()
      }
    }
    for(const {start,count,mean} of blocks){
      for(let i=start;i<start+count;i++)layer[i][axis]=offsets[i]+mean
    }
  }
  // 固定横截面占用最大的层，再逐层向上下游对齐，共享输入和多份报告不会来回推挤。
  const spans=layers.map(layer=>layer.reduce((total,n)=>total+2*half(n)+40,-40))
  const pivot=spans.indexOf(Math.max(...spans))
  for(let i=pivot-1;i>=0;i--)alignLayer(layers[i],outgoing)
  for(let i=pivot+1;i<layers.length;i++)alignLayer(layers[i],parents)
  const centerError=()=>items.reduce((sum,n)=>sum+targets(n).reduce((cost,value)=>cost+(n[axis]-value)**2,0),0)
  const edgeError=()=>edges.reduce((sum,e)=>sum+(byId.get(e.source)[axis]+e.sourceOffset-byId.get(e.target)[axis]-e.targetOffset)**2,0)
  // 等尺寸相邻元素换位不改变占用范围；只有居中误差不变、连线更齐时才采用。
  let primary=centerError(),secondary=edgeError()
  for(const layer of layers)for(let pass=0;pass<layer.length;pass++){
    let changed=false
    for(let i=1;i<layer.length;i++){
      const a=layer[i-1],b=layer[i]
      if(half(a)!==half(b)||crossingGain(a,b)<0)continue
      ;[a[axis],b[axis]]=[b[axis],a[axis]]
      const nextPrimary=centerError(),nextSecondary=edgeError()
      if(nextPrimary<=primary+1e-7&&nextSecondary<secondary-1e-7){
        primary=nextPrimary;secondary=nextSecondary;[layer[i-1],layer[i]]=[b,a];changed=true
      }else [a[axis],b[axis]]=[b[axis],a[axis]]
    }
    if(!changed)break
  }
  for(const n of items)n[axis]=Math.round(n[axis]*1e6)/1e6
}

export function arrangeNodes(graph,catalog,direction){
  const groups=graph.groups||[], all=[...graph.nodes,...groups]
  const byId=new Map(all.map(item=>[item.id,item])),parent=new Map()
  for(const group of groups)for(const id of group.children){
    if(!byId.has(id)||parent.has(id))continue
    let ancestor=group.id
    while(ancestor!==undefined&&ancestor!==id)ancestor=parent.get(ancestor)
    if(ancestor!==id)parent.set(id,group.id)
  }
  const children=new Map()
  for(const item of all){
    const container=parent.get(item.id)
    if(!children.has(container))children.set(container,[])
    children.get(container).push(item)
  }
  // 嵌套成员的端口换算为相对直属组框中心的位置，跨组连线也能对齐。
  function anchorOffset(id,owner,side,port){
    const node=byId.get(id),axis=direction==='TB'?'x':'y'
    const ports=side==='in'?inputPorts(node,catalog,graph):outputPorts(node,catalog,graph)
    const index=ports.findIndex(p=>p.id===(port||(side==='in'?'in':'out')))
    let offset=index<0?0:portPosition({...node,...nodeSize(node),x:0,y:0},side,index,ports.length,direction)[axis]
    while(id!==owner){offset+=byId.get(id)[axis];id=parent.get(id)}
    return offset
  }
  // 每层只在直属成员之间投影连线。嵌套组先确定尺寸，再参与父层的排布。
  function layout(container){
    const items=children.get(container)||[],owner=new Map()
    for(const item of items){
      owner.set(item.id,item.id)
      if(children.has(item.id))for(const id of layout(item.id))owner.set(id,item.id)
    }
    const edges=[]
    for(const edge of graph.edges){
      const source=owner.get(edge.source),target=owner.get(edge.target)
      if(source!==undefined&&target!==undefined&&source!==target)edges.push({source,target,
        sourceOffset:anchorOffset(edge.source,source,'out',edge.source_port),targetOffset:anchorOffset(edge.target,target,'in',edge.target_port)})
    }
    arrangeSiblings(items,edges,direction)
    if(container!==undefined&&items.length){
      const bounds=groupBounds(items),group=byId.get(container)
      group.width=Math.max(bounds.width,Array.from(group.title||'分组').length*13+24);group.height=bounds.height
      for(const item of items){item.x-=bounds.x;item.y-=bounds.y}
    }
    return owner.keys()
  }
  layout(undefined)
  function place(container,x,y){
    for(const item of children.get(container)||[]){
      item.x+=x;item.y+=y
      place(item.id,item.x,item.y)
    }
  }
  place(undefined,0,0)
  return new Map(all.map(item=>[item.id,{...item,...nodeSize(item)}]))
}
export function connectionError(graph,catalog,source,target,sourcePort='out',targetPort='in',slots){
  const from=graph.nodes.find(n=>n.id===source), to=graph.nodes.find(n=>n.id===target)
  const port=from && outputPorts(from,catalog,graph).find(p=>p.id===sourcePort)
  const slot=to && (slots||inputPorts(to,catalog,graph)).find(p=>p.id===targetPort)
  if(!port||!slot||!(slot.types||catalog[to.op].inputs).includes(port.type))return '该节点不能接收这种输出'
  const family=catalog[to.op]?.family||to.op
  if(targetPort==='labels'&&['train_model','train_regression'].includes(family)&&
    (from.params.task_type==='regression')!==(family==='train_regression'))return '标签定义与模型任务类型不符'
  if(['train_model','train_regression'].includes(family)){
    const links=graph.edges.filter(e=>e.target===target)
    if(['samples','pipeline','regression_samples','split_pair'].includes(port.type)&&links.some(e=>e.target_port==='test'))return '建模样本已含评估分区，请先移除独立评估集连线'
    if(targetPort==='test'&&links.some(e=>{
      if(!['in','train','samples'].includes(e.target_port||'in'))return false
      const parent=graph.nodes.find(n=>n.id===e.source)
      return parent&&outputPorts(parent,catalog,graph).some(p=>p.id===(e.source_port||'out')&&p.type!=='frame')
    }))return '已连接的建模样本中包含评估分区'
  }
  if(!slot.multiple&&graph.edges.some(e=>e.target===target&&(e.target_port||'in')===targetPort))return '请先移除已有的输入连线'
  if((slot.multiple||catalog[to.op]?.repeat_inputs)&&graph.edges.some(e=>e.target===target&&e.source===source&&(e.source_port||'out')===sourcePort))return '该输出已接入此报告'
  if(frameMethod(to.op)&&graph.edges.some(e=>e.target===target&&e.source===source&&(e.source_port||'out')===sourcePort))return '该数据集已连接'
  if(to.op==='combine_rules'&&graph.edges.some(e=>e.target===target&&e.source===source&&(e.source_port||'out')===sourcePort))return '这组规则已连接到该节点'
  const pending=[target], visited=new Set()
  while(pending.length){
    const id=pending.pop()
    if(id===source)return '这条连线会形成循环'
    if(visited.has(id))continue
    visited.add(id)
    graph.edges.filter(e=>e.source===id).forEach(e=>pending.push(e.target))
  }
  return ''
}
// 数据资产上的“创建图建模流程”绑定当前版本，后续可直接修改节点参数。
export function graphLearningCanvas(asset){
  const steps=[
    ['source','graph_dataset',0,140,{dataset_id:asset.id,revision:asset.revision}],
    ['split','split_graph',250,140,{}],['search','graph_search',250,0,{}],
    ['train',asset.graph.graph_type==='heterogeneous'?'HGT':'GraphSAGE',510,140,{}],
    ['report','graph_report',760,140,{}],
  ]
  return {version:2,direction:'LR',groups:[],nodes:steps.map(([id,op,x,y,params])=>({id,op,x,y,params})),
    edges:[['source','split'],['split','train'],['search','train','tuning'],['train','report']]
      .map(([source,target,target_port='in'])=>({source,target,source_port:'out',target_port}))}
}

// 只给新建节点翻译数据集定义。已有节点的参数是画布快照，不随数据集再次更新。
export function datasetLabelParams(dataset,columns=dataset?.columns){
  const definition=dataset?.target_definition
  if(!definition||dataset.kind==='graph')return null
  const {targets=[],positive_labels={},target,overdue=[],primary_index=0,del_grey=false,handle_missing_target='drop'}=definition
  const common={task_type:'classification',label_mode:'target',del_grey,handle_missing_target}
  let params,sources
  if(definition.label_mode==='overdue'){
    sources=overdue
    params={...common,label_mode:'overdue',overdue,dpds:definition.dpds,overdue_operator:definition.overdue_operator||'>',primary_index}
  }else if(target){
    sources=Object.values(target).map(rule=>rule.field)
    params={...common,target,target_order:definition.target_order||Object.keys(target),primary_index}
  }else{
    const name=targets[primary_index]
    if(!name)return null
    const others=targets.filter(field=>field!==name)
    sources=targets
    params={...common,target:name,positive_label:positive_labels[name]??1,primary_index:0,evaluation_targets:others,
      positive_labels:Object.fromEntries(others.map(field=>[field,positive_labels[field]??1]))}
  }
  // 上游字段集可能已移除部分来源，此时不应偷偷改成另一套标签。
  const available=columns&&new Set(columns.map(c=>c.name))
  return !sources.length||available&&sources.some(name=>!available.has(name))?null:clone(params)
}

// 多输入算子按当前输出端口回溯。合并表、未绑定的来源均不能借用另一条分支的定义。
export function labelSource(graph,catalog,node,port='out'){
  const isSource=n=>catalog[n.op]?.data_source||n.op==='custom_source'
  if(!node){
    const sources=graph.nodes.filter(isSource)
    return sources.length>1?null:sources[0]
  }
  const seen=new Set()
  while(node&&!seen.has(node.id)){
    if(isSource(node))return node
    seen.add(node.id)
    const links=dataLinks(node,graph).filter(e=>e.target_port!=='tuning')
    const edge=frameMethod(node.op)?methodLink(node,graph,port):links.length===1?links[0]:null
    if(!edge)return null
    port=edge.source_port||'out'
    node=graph.nodes.find(n=>n.id===edge.source)
  }
  return null
}

export function nodeParams(op,catalog,dataset={}){
  const p=clone(catalog[op].defaults)
  if(op==='label_definition'||op==='define_labels'){
    const definition=datasetLabelParams(dataset)
    if(definition&&p.task_type!=='regression')return {...p,...definition}
    if(op==='define_labels')p.target=dataset.default_target||dataset.columns?.find(c=>c.unique===2)?.name||null
  }
  if(['read_source','pair_samples'].includes(op)){
    const columns=dataset.columns||[]
    p.target=dataset.default_target||columns.find(c=>c.unique===2)?.name||''
    p.features=(dataset.default_features?.length?dataset.default_features:columns.filter(c=>c.kind==='numeric').map(c=>c.name)).filter(n=>n!==p.target).slice(0,3)
  }
  return p
}
// 示例只从当前目录选取公开算子。历史算子的迁移仍由 normalizeCanvas 负责。
export function exampleSource(graph,catalog,selectedId){
  const isSource=n=>catalog[n.op]?.data_source||n.op==='custom_source'
  const selected=graph.nodes.find(n=>n.id===selectedId)
  const seeds=[selectedId]
  if(selected&&['label_definition','configure_search'].includes(selected.op))
    seeds.push(...graph.edges.filter(e=>e.source===selected.id).map(e=>e.target))
  const visited=new Set()
  function upstream(id,port){
    const key=JSON.stringify([id,port])
    if(visited.has(key))return
    visited.add(key)
    const n=graph.nodes.find(n=>n.id===id)
    if(!n)return
    if(isSource(n))return n
    const data=frameMethod(n.op)&&port?methodLink(n,graph,port):null
    const links=data?[data]:graph.edges.filter(e=>e.target===id&&!['tuning','labels','reference','unlabeled'].includes(e.target_port))
      .sort((a,b)=>Number(a.target_port==='test')-Number(b.target_port==='test'))
    for(const e of links){
      const match=upstream(e.source,e.source_port||'out')
      if(match)return match
    }
  }
  for(const id of seeds){
    const match=upstream(id)
    if(match)return match
  }
  const sources=graph.nodes.filter(isSource)
  return sources.find(n=>n.params.dataset_id)||sources[0]
}

export function templateGraph(kind,catalog,dataset={},source=null,direction='LR',{current={nodes:[],edges:[]},selectedId='',columnsFor}={}){
  if(!['datasets','selection','model','rules'].includes(kind))throw Error('未知的流程示例')
  const graph={version:2,direction,nodes:[],edges:[],groups:[]}
  const byId=new Map(current.nodes.map(n=>[n.id,n])),used=new Map(),taken=new Set([...byId.keys(),...(current.groups||[]).map(g=>g.id)])
  const parents=new Set([selectedId])
  for(const id of parents)for(const e of current.edges)if(e.target===id)parents.add(e.source)
  const isSplitter=n=>catalog[n.op]?.family==='split_dataset'||n.op==='custom_split'
  const publicOp=n=>catalog[n.op]&&!catalog[n.op].legacy&&!catalog[n.op].unavailable
  let serial=0
  function node(op,existing,settings={}){
    if(existing&&used.has(existing.id))return used.get(existing.id)
    if(!publicOp({op}))throw Error('当前算子目录无法使用「'+(catalog[op]?.label||op)+'」')
    let id=existing?.id
    if(!id){do{id='n'+(++serial)}while(taken.has(id));taken.add(id)}
    const spec=catalog[op]
    const params=clone({...spec.defaults,...(existing?.params||settings)})
    // 旧版模型、筛选器的额外目标参数不能带入新版示例。
    if(spec.selector_options||['train_model','train_regression'].includes(spec.family))delete params.target
    const n={id,op,params,x:0,y:0}
    if(existing)Object.assign(n,nodeSize(existing))
    if(existing?.title)n.title=existing.title
    if(existing?.rule_inputs)n.rule_inputs=existing.rule_inputs
    used.set(id,n);graph.nodes.push(n)
    return n
  }
  const output=(n,port='out')=>({source:n.id,source_port:port})
  function wire(from,to,slot='in',order){
    if(catalog[to.op]?.input_ports?.some(p=>p.id===slot&&p.multiple)){
      if(!graph.edges.some(e=>e.target===to.id&&e.target_port===slot&&e.source===from.source&&e.source_port===from.source_port))
        graph.edges.push({...from,target:to.id,target_port:slot,...(order==null?{}:{input_order:order})})
      return
    }
    const old=graph.edges.find(e=>e.target===to.id&&e.target_port===slot)
    if(old){
      if(old.source!==from.source||old.source_port!==from.source_port)throw Error('示例存在冲突的输入连线')
    }else graph.edges.push({...from,target:to.id,target_port:slot})
  }
  function finish(){
    const groups=current.groups||[],included=new Set(used.keys())
    for(let pass=0;pass<groups.length;pass++){
      const count=included.size
      for(const g of groups)if(g.children.some(id=>included.has(id)))included.add(g.id)
      if(count===included.size)break
    }
    graph.groups=groups.filter(g=>included.has(g.id)).map(g=>({...clone(g),children:g.children.filter(id=>included.has(id))}))
    for(const e of graph.edges){
      const from=used.get(e.source),to=used.get(e.target)
      const port=outputPorts(from,catalog,graph).find(p=>p.id===e.source_port)
      const slot=inputPorts(to,catalog,graph).find(p=>p.id===e.target_port)
      if(!port||!slot||!(slot.types||catalog[to.op].inputs).includes(port.type))
        throw Error('示例端口不兼容：'+catalog[from.op].label+' → '+catalog[to.op].label)
    }
    arrangeNodes(graph,catalog,direction)
    return graph
  }
  // 按实际输出端口复制依赖。一个运算节点接了两张表时，只沿本次引用的数据端口回溯。
  const imported=new Set(),boundaries=new Set(),replacements=new Map()
  function importOutput(id,port='out'){
    const key=JSON.stringify([id,port])
    if(replacements.has(key))return replacements.get(key)
    const original=byId.get(id)
    if(!original)throw Error('当前分支缺少上游节点')
    const n=node(original.op,original)
    if(!boundaries.has(id)&&!imported.has(key)){
      imported.add(key)
      let links=current.edges.filter(e=>e.target===id)
      if(frameMethod(n.op))links=links.filter(e=>e===methodLink(original,current,port)||(n.op==='field_set'&&e.target_port==='labels'))
      for(const e of links)wire(importOutput(e.source,e.source_port||'out'),n,e.target_port||'in',e.input_order)
    }
    return output(n,port)
  }

  const origin=node(source?.op||'pandas_frame',source)
  let table=output(origin),splitConfig,projection
  const sources=current.nodes.filter(n=>catalog[n.op]?.data_source||n.op==='custom_source')
  // 允许先搭建运算链再取数。当前来源尚未连线时，从已配置的无数据输入节点接入。
  if(sources.length<=1&&!current.edges.some(e=>e.source===origin.id)){
    const root=current.nodes.filter(n=>publicOp(n)&&(frameMethod(n.op)||isSplitter(n))&&
      !current.edges.some(e=>e.target===n.id&&e.target_port!=='labels')&&
      current.edges.some(e=>(e.source===n.id&&(n.op!=='label_definition'||e.source_port==='data'))||(e.target===n.id&&e.target_port==='labels')))
      .sort((a,b)=>Number(parents.has(b.id))-Number(parents.has(a.id)))[0]
    if(root){
      if(isSplitter(root))splitConfig=root
      else{
        wire(table,node(root.op,root))
        table=importOutput(root.id,methodOutput(root.op,'in'))
        if(root.op==='field_set')projection=root
      }
    }
  }
  const seen=new Set()
  while(!splitConfig&&!seen.has(table.source)){
    seen.add(table.source)
    const links=current.edges.filter(e=>e.source===table.source&&(e.source_port||'out')===table.source_port&&e.target_port!=='labels')
      .sort((a,b)=>Number(parents.has(b.target))-Number(parents.has(a.target)))
    const next=links.find(e=>{
      const n=byId.get(e.target)
      return n&&publicOp(n)&&(frameMethod(n.op)||['merge_frames','concat_frames','custom_feature','custom_merge'].includes(n.op)||isSplitter(n))
    })
    if(!next)break
    const n=byId.get(next.target)
    if(isSplitter(n)){splitConfig=n;break}
    if(n.op==='field_set')projection=n
    table=importOutput(n.id,frameMethod(n.op)?methodOutput(n.op,next.target_port):'out')
  }

  // 优先沿当前分支复用配置；仅有一个来源时，也可使用尚未接线的同类节点。
  const downstream=new Set([splitConfig?.id||table.source])
  for(const id of downstream)for(const e of current.edges)if(e.source===id){
    if(id===table.source&&!splitConfig&&(e.source_port||'out')!==table.source_port)continue
    downstream.add(e.target)
  }
  const rank=new Map([...downstream].map((id,i)=>[id,i]))
  const connected=new Set(current.edges.flatMap(e=>[e.source,e.target]))
  const candidates=current.nodes.filter(n=>publicOp(n)&&(downstream.has(n.id)||sources.length<=1&&!connected.has(n.id)))
    .sort((a,b)=>Number(parents.has(b.id))-Number(parents.has(a.id))||(rank.get(a.id)??Infinity)-(rank.get(b.id)??Infinity))
  const pick=predicate=>candidates.find(n=>!used.has(n.id)&&predicate(n))
  const same=op=>pick(n=>n.op===op)
  splitConfig??=pick(isSplitter)
  const splitRule=current.edges.find(e=>e.target===splitConfig?.id&&e.target_port==='labels')
  let regression=false,primary=''
  if(kind!=='datasets'){
    const columns=columnsFor?.(table.source,table.source_port)??dataset.columns
    const available=columns?new Set(columns.map(c=>c.name)):null
    const present=name=>name&&(!available||available.has(name))
    let label=splitRule?byId.get(splitRule.source):upstreamLabel(used.get(table.source),graph,new Set(),table.source_port)
    if(!label){
      const ruleEdge=splitRule||current.edges.find(e=>downstream.has(e.target)&&e.target_port==='labels'&&byId.get(e.source)?.op==='label_definition')
      const config=byId.get(ruleEdge?.source)||same('label_definition')
      const upstream=labelSource(graph,catalog,used.get(table.source),table.source_port)
      const sameDataset=upstream&&(!source&&!sources.length||upstream.params.dataset_id===dataset.id&&
        (upstream.params.revision||1)===(dataset.revision||1))
      const target=present(dataset.default_target)?dataset.default_target:columns?.find(c=>c.unique===2&&c.values?.some(v=>v.value===1))?.name||null
      const settings=dataset.target_definition?sameDataset&&datasetLabelParams(dataset,columns):{target}
      label=node('label_definition',config,settings||{})
      if(projection)wire(output(label),projection,'labels')
      else{wire(table,label);table=output(label,'data')}
    }
    regression=label.params.task_type==='regression'
    primary=labelFields(label.params,[]).find(c=>c.primaryLabel)?.name
    if(!projection){
      const date=present(dataset.default_date)?dataset.default_date:'',amount=present(dataset.default_amount)?dataset.default_amount:''
      const excluded=new Set([date,amount,...(dataset.default_overdue||[]),...labelFields(label.params,[]).map(c=>c.name),
        ...(label.params.overdue||[]),...Object.values(typeof label.params.target==='object'&&label.params.target||{}).map(v=>v?.field)])
      const features=(dataset.default_features||[]).filter(c=>present(c)&&!excluded.has(c))
      const fields=features.length?{mode:'keep',fields:features}:{mode:'exclude',fields:(dataset.default_overdue||[]).filter(present)}
      const filter=node('field_set',same('field_set'),{date,amount,...fields})
      wire(table,filter)
      if(splitRule)wire(importOutput(splitRule.source,splitRule.source_port||'out'),filter,'labels')
      table=output(filter)
    }
  }
  const splitOp=splitConfig?.op||(primary&&!regression?'split_stratified':'split_random')
  const split=node(splitOp,splitConfig,splitOp==='split_stratified'?{stratify:primary}:{})
  wire(table,split,split.op==='custom_split'?'frame':'in')
  boundaries.add(split.id)
  if(splitRule)wire(importOutput(splitRule.source,splitRule.source_port||'out'),split,'labels')
  const splitPorts=outputPorts(split,catalog,graph)
  const parts=splitPorts.filter(p=>p.type==='frame')
  if(parts.length<2)throw Error('示例需要至少两个拆分输出分区')
  if(kind==='datasets'){
    let order=parts.map(p=>p.id)
    const prior=same('concat_frames')
    if(parts.length===2&&prior){
      const inputs=['left','right'].map(slot=>current.edges.find(e=>e.target===prior.id&&e.target_port===slot&&e.source===split.id)?.source_port)
      if(new Set(inputs).size===2&&inputs.every(port=>order.includes(port)))order=inputs
    }
    let combined=output(split,order[0])
    for(const port of order.slice(1)){
      const merge=node('concat_frames',same('concat_frames'))
      wire(combined,merge,'left');wire(output(split,port),merge,'right')
      combined=output(merge)
    }
    return finish()
  }

  if(kind==='rules'&&regression)throw Error('规则策略示例需要分类标签，当前分支使用回归标签')
  const family=regression?'train_regression':'train_model'
  const modelConfig=kind==='rules'?null:pick(n=>catalog[n.op].family===family||n.op===(regression?'custom_regressor':'custom_classifier'))
  const modelLinks=current.edges.filter(e=>e.target===modelConfig?.id&&e.source===split.id)
  const originalTrain=modelLinks.find(e=>['in','samples','train'].includes(e.target_port||'in')&&parts.some(p=>p.id===e.source_port))
  const originalTest=modelLinks.find(e=>e.target_port==='test'&&parts.some(p=>p.id===e.source_port))
  const splitFrames=modelConfig?.op==='custom_regressor'||!!(originalTrain&&originalTest)||regression&&kind==='selection'||!splitPorts.some(p=>p.id==='@samples')
  if(splitFrames&&kind==='rules')throw Error('规则策略示例需要建模样本端口，请选用具有两份分区的内置划分节点')
  let train=output(split,splitFrames?(originalTrain?.source_port||parts[0].id):'@samples')
  let test=splitFrames?output(split,originalTest?.source_port||parts[1].id):null
  function auxiliary(config,n,slots){
    for(const e of current.edges.filter(e=>e.target===config?.id&&slots.includes(e.target_port)))
      wire(importOutput(e.source,e.source_port||'out'),n,e.target_port)
  }
  // 已有建模链的分箱、编码、调参、已拟合筛选器和报告都沿用原接线。
  // 拆分端口是复用边界，上面新补的前处理不会被旧连线覆盖。
  const priorReport=same(regression?'regression_report':'evaluate_report')
  function dependsOn(id,ancestor,seen=new Set()){
    if(id===ancestor)return true
    if(seen.has(id))return false
    seen.add(id)
    return current.edges.some(e=>e.target===id&&dependsOn(e.source,ancestor,seen))
  }
  const priorEnd=kind==='rules'?same('combine_rules'):modelConfig
  const hasSelection=priorEnd&&candidates.some(n=>catalog[n.op].selector_options&&dependsOn(priorEnd.id,n.id)&&dependsOn(n.id,split.id))
  function reuseEnd(){
    const reportOp=regression?'regression_report':'evaluate_report'
    const report=candidates.find(n=>n.op===reportOp&&dependsOn(n.id,priorEnd.id))
    if(report)importOutput(report.id)
    else wire(importOutput(priorEnd.id),node(reportOp,priorReport))
    return finish()
  }
  const reuseChain=priorEnd&&dependsOn(priorEnd.id,split.id)
  if(reuseChain&&(kind!=='selection'||hasSelection))return reuseEnd()
  if(kind==='selection'){
    const trainInput=train,testInput=test
    const configured=candidates.filter(n=>catalog[n.op].selector_options&&!used.has(n.id))
    for(const item of configured.length?configured:[{op:'NullSelector'},{op:'VarianceSelector'}]){
      const selector=node(item.op,item.id?item:null)
      wire(train,selector);auxiliary(item,selector,['reference'])
      train=output(selector)
      if(test){
        const apply=node('apply_selection')
        wire(output(selector,'fitted'),apply,'fitted');wire(test,apply,'data')
        test=output(apply)
      }
    }
    if(reuseChain&&(!splitFrames||originalTrain&&originalTest)){
      replacements.set(JSON.stringify([split.id,trainInput.source_port]),train)
      if(testInput)replacements.set(JSON.stringify([split.id,testInput.source_port]),test)
      return reuseEnd()
    }
  }
  let artifact
  if(kind==='rules'){
    const ruleConfig=pick(n=>n.op==='mine_rules'||n.op==='define_rule')
    const rule=node(ruleConfig?.op||'mine_rules',ruleConfig)
    wire(train,rule)
    const strategy=node('combine_rules',same('combine_rules'))
    wire(output(rule),strategy,catalog.combine_rules.input_ports?.some(p=>p.multiple)?'group':'group_1');artifact=strategy
  }else{
    const config=modelConfig
    const model=node(config?.op||(regression?'LinearRegression':'LogisticRegression'),config)
    const slot=regression?'train':catalog[model.op].input_parameters?.samples?'samples':'in'
    wire(train,model,slot)
    if(test)wire(test,model,'test')
    auxiliary(config,model,['tuning','unlabeled'])
    artifact=model
  }
  const report=regression?'regression_report':'evaluate_report'
  wire(output(artifact),node(report,same(report)))
  return finish()
}
