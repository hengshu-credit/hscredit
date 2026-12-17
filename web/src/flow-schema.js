// 从指定的上游端口推导字段。画布提示数据只补足尚未接线的输入。
import {annotatedColumns} from './field-labels.js'
import {frameMethod,labelFields,mergedFields,methodLink,outputPorts,projectedFields} from './flow-graph.js'

function sharedFields(lists){
  const others=lists.slice(1).map(cols=>new Set(cols.map(c=>c.name)))
  return (lists[0]||[]).filter(c=>others.every(names=>names.has(c.name)))
}

export function flowDatasetForNode(current,{graph,catalog,hint,snapshots,legacyBinding,portColumns},forOutput=false,port='out'){
  if(!current)return hint
  const fallback=annotatedColumns(hint)
  const nodes=new Map(graph.nodes.map(n=>[n.id,n])),memo=new Map()
  const isSnapshot=n=>catalog[n.op]?.data_source||n.op==='custom_source'
  function snapshot(n){
    const id=n.params.dataset_id||(n.op==='custom_source'&&legacyBinding?.id)
    const revision=n.params.dataset_id?n.params.revision:legacyBinding?.revision
    return id?snapshots.get(id+'/'+(revision||1))||(id===hint?.id&&revision===hint?.revision?hint:null):hint
  }
  const inputs=n=>graph.edges.filter(e=>e.target===n.id&&!['labels','tuning'].includes(e.target_port))
  const fieldList=edge=>edge?schema(nodes.get(edge.source),edge.source_port||'out'):fallback
  function applyLabels(n,columns){
    const rule=graph.edges.find(e=>e.target===n.id&&e.target_port==='labels')
    return rule?labelFields(nodes.get(rule.source).params,columns):columns
  }
  function schema(n,port){
    if(!n)return []
    const key=JSON.stringify([n.id,port])
    if(memo.has(key))return memo.get(key)
    memo.set(key,[])
    const links=inputs(n),spec=catalog[n.op],p=n.params
    const at=slot=>links.find(e=>(e.target_port||'in')===slot)
    const parent=slot=>applyLabels(n,fieldList(at(slot)))
    const incoming=()=>applyLabels(n,fieldList(links[0]))
    let cols
    if(spec?.custom&&p.output_columns?.length){
      const known=new Map((isSnapshot(n)?annotatedColumns(snapshot(n)):incoming()).map(c=>[c.name,c]))
      cols=p.output_columns.map(name=>known.get(name)||{name})
    }else if(isSnapshot(n))cols=annotatedColumns(snapshot(n))
    else if(frameMethod(n.op)){
      const base=applyLabels(n,fieldList(methodLink(n,graph,port)))
      if(n.op==='label_definition')cols=port==='out'?[]:labelFields(p,base)
      else if(n.op==='field_set')cols=projectedFields(p,base)
      else cols=p.field_name&&!base.some(c=>c.name===p.field_name)?[...base,{name:p.field_name,derived:true}]:base
    }else if(n.op==='define_labels'){
      cols=labelFields(p,at('test')?sharedFields([parent('in'),parent('test')]):parent('in'))
    }else if(n.op==='merge_frames')cols=mergedFields(parent('left'),parent('right'),p)
    else if(n.op==='concat_frames'){
      const left=parent('left'),right=parent('right'),names=new Set(left.map(c=>c.name))
      cols=p.join==='inner'?sharedFields([left,right]):p.join==='left'?left:p.join==='right'?right:[...left,...right.filter(c=>!names.has(c.name))]
    }else if(n.op==='pair_samples'||['train_model','train_regression'].includes(spec?.family||n.op)){
      const slot=at('train')?'train':at('samples')?'samples':'in'
      cols=at('test')?sharedFields([parent(slot),parent('test')]):parent(slot)
    }else if(spec?.selector_options){
      cols=parent('in')
      if(p.features?.length)cols=cols.filter(c=>p.features.includes(c.name)||c.labelField||c.labelSource||c.reportField||c.reportOnly)
    }else if(n.op==='apply_selection'){
      const fit=new Set(parent('fitted').map(c=>c.name))
      cols=parent('data').filter(c=>fit.has(c.name))
    }else cols=incoming()
    const actual=portColumns?.get(key)
    if(actual){
      const flags=new Map(cols.map(c=>[c.name,c]))
      cols=actual.map(c=>({...flags.get(c.name),...c}))
    }
    memo.set(key,cols)
    return cols
  }

  if(catalog[current.op].data_source)return current.params.dataset_id?snapshot(current):null
  if(forOutput)return {columns:schema(current,port)}
  const links=inputs(current)
  const side=slot=>fieldList(links.find(e=>(e.target_port||'in')===slot))
  const joinInputs={left:side('left'),right:side('right')}
  let columns
  if(!links.length)columns=applyLabels(current,current.op==='custom_source'?annotatedColumns(snapshot(current)):fallback)
  else if(frameMethod(current.op)||current.op==='define_labels')columns=sharedFields(links.map(e=>applyLabels(current,fieldList(e))))
  else if(current.op==='merge_frames')columns=sharedFields([joinInputs.left,joinInputs.right])
  else if(current.op==='feature_batch_report')columns=sharedFields(links.map(fieldList))
  else if(current.op==='exploration_report'||catalog[current.op]?.selector_options)columns=side('in')
  else if(catalog[current.op]?.custom&&'output_columns' in current.params)columns=fieldList(links[0])
  else if((catalog[current.op]?.family||current.op)==='calibrate_model')columns=side('calibration')
  else columns=schema(current,port)
  const direct=links.length===1&&nodes.get(links[0].source)
  const context=isSnapshot(current)?snapshot(current):direct&&catalog[direct.op]?.data_source?snapshot(direct):!links.length?hint:null
  return {...context,columns,joinInputs}
}

// 只预览当前输入所依赖的分支。切换参考数据或移动节点不会重算分区。
export function inputFieldRequests(current,graph,catalog){
  if(!current||!graph)return []
  const nodes=new Map(graph.nodes.map(n=>[n.id,n]))
  const requests=[]
  for(const input of graph.edges.filter(e=>e.target===current.id&&!['labels','tuning'].includes(e.target_port))){
    const source=nodes.get(input.source),port=input.source_port||'out'
    if(!source||catalog[source.op].data_source||outputPorts(source,catalog,graph).find(p=>p.id===port)?.type!=='frame')continue
    const needed=new Set(),edges=new Set(),visited=new Set()
    function collect(n,port){
      const key=JSON.stringify([n.id,port])
      if(visited.has(key))return true
      visited.add(key);needed.add(n.id)
      const spec=catalog[n.op]
      if(n.params.label_mode==='python')return false
      if(spec.data_source)return !!n.params.dataset_id
      if(!frameMethod(n.op)&&(spec.family||n.op)!=='split_dataset'&&!['merge_frames','concat_frames'].includes(n.op))return false
      let links=graph.edges.filter(e=>e.target===n.id)
      if(frameMethod(n.op)){
        const data=methodLink(n,graph,port)
        if(!data)return n.op==='label_definition'&&port==='out'
        links=links.filter(e=>e===data||e.target_port==='labels')
      }
      return links.length>0&&links.every(e=>{
        edges.add(e)
        const parent=nodes.get(e.source)
        return parent&&collect(parent,e.source_port||'out')
      })
    }
    if(collect(source,port))requests.push({source:source.id,source_port:port,flow_graph:{
      version:graph.version||1,nodes:graph.nodes.filter(n=>needed.has(n.id)).map(({id,op,params})=>({id,op,params,x:0,y:0})),
      edges:graph.edges.filter(e=>edges.has(e))
    }})
  }
  return requests
}
