import test from 'node:test'
import assert from 'node:assert/strict'
import {starterGraph} from '../src/flow-starters.js'
import {categoryName} from '../src/flow-categories.js'
import {datasetLabelParams,labelSource,nodeParams} from '../src/flow-graph.js'
import {arrangeNodes,canvasFragment,connectionError,graphLearningCanvas,groupingSelection,groupSelection,inputPorts,labelFields,mergedFields,projectedFields,nodeSize,nodeSummary,normalizeCanvas,outputPorts,portPosition,removeCanvasNodes,selectionPositions,exampleSource,templateGraph} from '../src/flow-graph.js'

test('图建模模板按图类型创建独立算子，保留划分、搜索与报告连线',()=>{
  for(const [graph_type,op,kind] of [['homogeneous','GraphSAGE','同构图'],['heterogeneous','HGT','异构图']]){
    const graph=graphLearningCanvas({id:'asset',revision:2,graph:{graph_type}})
    const train=graph.nodes.find(n=>n.id==='train')
    assert.equal(train.op,op)
    assert.ok(!Object.hasOwn(train.params,'learner'))
    const spec={family:'train_graph',fixed:{learner:op},graph_input:{graph_type},defaults:{params:{max_epochs:12}}}
    const node=normalizeCanvas(graph,{[op]:spec}).nodes.find(n=>n.id==='train')
    assert.equal(nodeSummary(node,spec),kind+' · 最多 12 轮')
    assert.deepEqual(graph.edges.filter(e=>e.source==='train'||e.target==='train').map(e=>[e.source,e.target,e.target_port]),
      [['split','train','in'],['search','train','tuning'],['train','report','in']])
  }
})

test('两种时序图起步流程绑定标签表、字段和按时间划分的 GCN 报告',()=>{
  assert.equal(categoryName({group:'分类模型',output:'graph_model'}),'图模型')
  assert.equal(categoryName({group:'分类模型',output:'artifact'}),'分类模型')
  const catalog={...exampleCatalog(),
    temporal_graph:{inputs:['frame'],output:'graph_data',defaults:{target:'',freq:'D'}},
    split_graph:{inputs:['graph_data'],output:'graph_split',defaults:{mode:'auto'}},
    GCN:{inputs:['graph_split'],output:'graph_model',defaults:{params:{max_epochs:2}},family:'train_graph'},
    graph_report:{inputs:['graph_model'],output:'report',defaults:{}}}
  const ds={id:'订单',revision:3}
  for(const kind of ['temporalNode','temporalUser'])for(const objective of ['classification','regression']){
    const user_col=kind==='temporalUser'?'客户':null
    const temporal={time_col:'放款',cutoff_col:'申请',user_col,objective,freq:'6h',max_neighbors:10}
    const graph=starterGraph(kind,catalog,ds,{target:'目标',features:['目标','放款','申请','评分'],positive:0,temporal})
    assert.deepEqual(graph.nodes.map(n=>n.op),['pandas_frame','label_definition','temporal_graph','split_graph','GCN','graph_report'])
    const [,label,builder]=graph.nodes
    assert.equal(label.params.task_type,objective)
    assert.equal(label.params.target,'目标')
    assert.equal(label.params.positive_label,0)
    assert.equal(graph.edges[1].source_port,'data')
    assert.deepEqual(builder.params,{...temporal,target:'',cutoff:null,features:['评分']})
    assert.equal(nodeSummary(builder,catalog.temporal_graph),(user_col?'用户图':'订单节点')+(objective==='regression'?'回归':'分类')+' · 6h')
    for(const edge of graph.edges){
      const rest={...graph,edges:graph.edges.filter(e=>e!==edge)}
      assert.equal(connectionError(rest,catalog,edge.source,edge.target,edge.source_port,edge.target_port),'')
    }
  }
})

test('旧图训练节点按学习器升级，保留自定义参数、标题和接线',()=>{
  const defaults={params:{max_epochs:12,hidden_dim:32}}
  const catalog={train_graph:{legacy:true,defaults:{learner:'GraphSAGE',...defaults}},
    ...Object.fromEntries(['GraphSAGE','GATv2'].map(learner=>[learner,{family:'train_graph',fixed:{learner},defaults}]))}
  const original=graphLearningCanvas({id:'asset',revision:1,graph:{graph_type:'homogeneous'}})
  const train=original.nodes.find(n=>n.id==='train')
  Object.assign(train,{op:'train_graph',title:'候选模型',params:{learner:'GATv2',params:{heads:4}}})
  const upgraded=normalizeCanvas(original,catalog)
  assert.deepEqual(upgraded.nodes.find(n=>n.id==='train'),{...train,op:'GATv2',params:{params:{heads:4}}})
  assert.deepEqual(upgraded.edges,original.edges)
  assert.equal(train.op,'train_graph')
  train.params={}
  assert.equal(normalizeCanvas(original,catalog).nodes.find(n=>n.id==='train').op,'GraphSAGE')
})

test('集合锚点允许多路，拒绝重复输出、错型和环路，历史编号保留',()=>{
  const nodes=[{id:'r',op:'report'},{id:'s',op:'source'},{id:'t',op:'source'},{id:'m',op:'model'}]
  const catalog={source:{output:'frame'},model:{output:'artifact'},report:{inputs:['artifact','frame'],output:'report',input_ports:[
    {id:'in',label:'制品',types:['artifact']},{id:'sample',label:'评估样本',multiple:true,types:['frame']}]}}
  const g=normalizeCanvas({nodes,edges:[{source:'s',target:'r',target_port:'sample_10'},{source:'t',target:'r',target_port:'sample_2'}]},catalog)
  assert.deepEqual(g.edges.map(e=>[e.target_port,e.input_order]),[['sample',10],['sample',2]])
  assert.equal(inputPorts(g.nodes[0],catalog,g).length,2)
  assert.ok(connectionError(g,catalog,'s','r','out','sample'))
  g.edges.pop()
  assert.equal(connectionError(g,catalog,'t','r','out','sample'),'')
  assert.ok(connectionError(g,catalog,'m','r','out','sample'))
  g.edges.push({source:'r',target:'t'})
  assert.ok(connectionError(g,catalog,'t','r','out','sample'))
  g.edges.push({source:'m',target:'r',target_port:'in'})
  assert.ok(connectionError(g,catalog,'m','r','out','in'))
})

test('报告端口可逐项连接，删除前一输入保留后续样本的连线身份',()=>{
  const report={id:'report',op:'comparison_report',params:{}}
  const catalog={comparison_report:{inputs:['artifact','rules','frame'],repeat_inputs:[
    {prefix:'model',label:'评估对象',types:['artifact','rules']},{prefix:'sample',label:'样本',types:['frame']}]},
    source:{output:'frame'},trainer:{output:'artifact'}}
  const graph={nodes:[report,{id:'source',op:'source'},{id:'trainer',op:'trainer'}],
    edges:[{source:'source',target:'report',target_port:'sample_2'}]}
  const slots=inputPorts(report,catalog,graph)
  assert.deepEqual(slots.map(p=>p.id),['model_1','sample_1','sample_2'])
  assert.equal(connectionError(graph,catalog,'trainer','report','out','model_1'), '')
  assert.ok(connectionError(graph,catalog,'trainer','report','out','sample_1'))
  assert.ok(connectionError(graph,catalog,'source','report','out','sample_2'))
  graph.edges.push({source:'source',target:'report',target_port:'sample_1'})
  assert.ok(inputPorts(report,catalog,graph).some(p=>p.id==='sample_3'))
})

test('共同下游的辅助输入与处理节点同层，避免从首层跨列汇入',()=>{
  for(const direction of ['LR','TB'])for(const nested of [false,true]){
    const graph={nodes:['source','apply','labels','fields','split'].map((id,i)=>({id,x:i,y:i,...nodeSize()})),
      edges:[['source','apply'],['apply','fields'],['labels','fields'],['fields','split']].map(([source,target])=>({source,target})),
      groups:nested?[{id:'outer',children:['source','apply','labels','fields','split']}]:[]}
    const edges=structuredClone(graph.edges),boxes=arrangeNodes(graph,{},direction),axis=direction==='LR'?'x':'y'
    assert.equal(boxes.get('apply')[axis],boxes.get('labels')[axis])
    for(const edge of graph.edges)assert.ok(boxes.get(edge.source)[axis]<boxes.get(edge.target)[axis])
    assert.deepEqual(graph.edges,edges)
    assert.deepEqual(arrangeNodes(graph,{},direction),boxes)
    arrangeNodes(graph,{},direction==='LR'?'TB':'LR')
    assert.deepEqual(arrangeNodes(graph,{},direction),boxes)
  }
})

test('不同长度支路按汇合层压缩，独立下游保持紧邻，共用输入不越过依赖',()=>{
  for(const direction of ['LR','TB']){
    const graph={nodes:['source','a','b','merge','side','aux1','aux2'].map(id=>({id,x:0,y:0,...nodeSize()})),
      edges:[['source','a'],['a','b'],['b','merge'],['source','side'],['aux1','aux2'],['aux2','merge'],['source','merge']].map(([source,target])=>({source,target}))}
    const boxes=arrangeNodes(graph,{},direction),axis=direction==='LR'?'x':'y'
    assert.equal(boxes.get('a')[axis],boxes.get('aux1')[axis])
    assert.equal(boxes.get('b')[axis],boxes.get('aux2')[axis])
    assert.equal(boxes.get('side')[axis],boxes.get('a')[axis])
    for(const edge of graph.edges)assert.ok(boxes.get(edge.source)[axis]<boxes.get(edge.target)[axis])
    assert.deepEqual(arrangeNodes(graph,{},direction),boxes)
  }
})

test('节点和子分组共同汇入下游时按同级元素分层，保留组内顺序',()=>{
  for(const direction of ['LR','TB']){
    const graph={nodes:['source','a','b','aux','sink'].map(id=>({id,x:0,y:0,...nodeSize()})),
      groups:[{id:'subgroup',children:['a','b']}],
      edges:[['source','a'],['a','b'],['b','sink'],['aux','sink']].map(([source,target])=>({source,target}))}
    const boxes=arrangeNodes(graph,{},direction),axis=direction==='LR'?'x':'y'
    assert.equal(boxes.get('subgroup')[axis],boxes.get('aux')[axis])
    assert.ok(boxes.get('a')[axis]<boxes.get('b')[axis])
    assert.ok(boxes.get('source')[axis]<boxes.get('subgroup')[axis])
    assert.ok(boxes.get('subgroup')[axis]<boxes.get('sink')[axis])
  }
})

test('解散嵌套组把保留的成员提升至父组，保留业务连线',()=>{
  const graph={nodes:['a','b','c'].map(id=>({id})),edges:[{source:'a',target:'b'},{source:'b',target:'c'}],
    groups:[{id:'outer',children:['inner','c']},{id:'inner',children:['deep','b']},{id:'deep',children:['a']}]}
  removeCanvasNodes(graph,['inner','deep'])
  assert.deepEqual(graph.groups,[{id:'outer',children:['a','b','c']}])
  assert.equal(graph.edges.length,2)
  removeCanvasNodes(graph,['outer','b'])
  assert.deepEqual(graph.groups,[])
  assert.deepEqual(graph.nodes,[{id:'a'},{id:'c'}])
  assert.deepEqual(graph.edges,[])
})

test('已有组框可与同层节点组合，组内再次分组不会重复收纳后代',()=>{
  const graph={nodes:['a','b','c','d'].map((id,i)=>({id,x:120+i*260,y:160,...nodeSize()})),
    edges:[{source:'a',target:'b'}],groups:[]}
  groupSelection(graph,['c','d'],'inner')
  const outer=groupSelection(graph,['a','b','inner','c','d'],'outer')
  assert.deepEqual(outer.children,['a','b','inner'])
  assert.deepEqual(groupingSelection(graph,['c','d']).members.map(n=>n.id),['c','d'])
  assert.equal(groupSelection(graph,['outer','c'],'invalid'),null)
  assert.equal(groupSelection(graph,['a','c'],'mixed'),null)
  const group=groupSelection(graph,['a','b'],'middle')
  assert.deepEqual(outer.children,['inner','middle'])
  assert.deepEqual(group.children,['a','b'])
  assert.equal(new Set(graph.groups.flatMap(g=>g.children)).size,6)
  const copy=canvasFragment(graph,['outer'])
  assert.equal(copy.nodes.length,4)
  assert.equal(copy.groups.length,3)
  assert.deepEqual(copy.edges,graph.edges)
  for(const child of graph.groups.filter(g=>g.id!=='outer')){
    assert.ok(child.x-child.width/2>outer.x-outer.width/2)
    assert.ok(child.y-child.height/2>outer.y-outer.height/2)
    assert.ok(child.x+child.width/2<outer.x+outer.width/2)
    assert.ok(child.y+child.height/2<outer.y+outer.height/2)
  }
})

test('多层组框优先按同级外框居中，重复美化及切换方向不产生漂移',()=>{
  const catalog={source:{output:'frame'},split_dataset:{inputs:['frame'],output:'partitions'},
    pair_samples:{inputs:['frame'],output:'samples',input_parameters:{train:'train',test:'test'}},model:{inputs:['samples'],output:'artifact'},report:{inputs:['artifact']}}
  for(const nested of [false,true])for(const direction of ['LR','TB']){
    const graph={nodes:['source','split_dataset','pair_samples','model','report'].map((op,i)=>({id:String(i),op,x:0,y:i*90,params:{parts:[{id:'train'},{id:'test'}]}})),
      edges:[{source:'0',target:'1'},{source:'1',target:'2',source_port:'train',target_port:'train'},
        {source:'1',target:'2',source_port:'test',target_port:'test'},{source:'2',target:'3'},{source:'3',target:'4'}],
      groups:nested?[{id:'outer',children:['1','2','inner']},{id:'inner',children:['3','4']}]:[{id:'first',children:['1','2']},{id:'second',children:['3','4']}]}
    const boxes=arrangeNodes(graph,catalog,direction)
    const axis=direction==='LR'?'y':'x'
    const pairs=nested?[['0','outer'],['1','2'],['2','inner'],['3','4']]:[['0','first'],['first','second'],['1','2'],['3','4']]
    for(const [a,b] of pairs)assert.equal(boxes.get(a)[axis],boxes.get(b)[axis])
    assert.deepEqual(arrangeNodes(graph,catalog,direction),boxes)
    arrangeNodes(graph,catalog,direction==='LR'?'TB':'LR')
    assert.deepEqual(arrangeNodes(graph,catalog,direction),boxes)
  }
})

test('节点与不同尺寸分组分叉、汇合时以整体外框取中心，不按端口数量加权',()=>{
  for(const direction of ['LR','TB']){
    const graph={nodes:['source','small','a','b','sink'].map(id=>({id,x:0,y:0,...nodeSize()})),
      groups:[{id:'big',children:['a','b']}],
      edges:[['source','small'],['source','a'],['a','b'],['small','sink'],['b','sink'],['b','sink']].map(([source,target])=>({source,target}))}
    const boxes=arrangeNodes(graph,{},direction),axis=direction==='LR'?'y':'x',size=direction==='LR'?'height':'width'
    const nodes=['small','big'].map(id=>boxes.get(id))
    const center=(Math.min(...nodes.map(n=>n[axis]-n[size]/2))+Math.max(...nodes.map(n=>n[axis]+n[size]/2)))/2
    assert.equal(boxes.get('source')[axis],center)
    assert.equal(boxes.get('sink')[axis],center)
    assert.notEqual(center,(nodes[0][axis]+nodes[1][axis])/2)
    assert.deepEqual(arrangeNodes(graph,{},direction),boxes)
  }
})

test('单链端口偏移不改变同级中心；分支排序仅在居中不变时按端口优化',()=>{
  const catalog={source:{output_ports:[{id:'top'},{id:'bottom'}]},step:{input_ports:[{id:'in'}],output:'frame'}}
  for(const direction of ['LR','TB']){
    const axis=direction==='LR'?'y':'x'
    const graph={nodes:['s','a','b'].map((id,i)=>({id,op:i?'step':'source',x:0,y:0})),
      edges:[{source:'s',target:'a',source_port:'bottom'},{source:'s',target:'b',source_port:'top'}]}
    const boxes=arrangeNodes(graph,catalog,direction)
    assert.equal(boxes.get('s')[axis],(boxes.get('a')[axis]+boxes.get('b')[axis])/2)
    assert.ok(boxes.get('b')[axis]<boxes.get('a')[axis])
    assert.deepEqual(arrangeNodes(graph,catalog,direction),boxes)
    graph.nodes=graph.nodes.filter(n=>n.id!=='b');graph.edges=graph.edges.slice(0,1)
    const single=arrangeNodes(graph,catalog,direction)
    assert.equal(single.get('s')[axis],single.get('a')[axis])
  }
})

test('多层分支按直接相连的元素范围居中，不被旁路元素拉偏',()=>{
  for(const direction of ['LR','TB']){
    const graph={nodes:['s','a','b','c','d','e','t'].map((id,i)=>({id,x:i,y:i,...nodeSize()})),
      edges:[['s','a'],['s','b'],['a','c'],['a','d'],['b','e'],['c','t'],['d','t'],['e','t']].map(([source,target])=>({source,target}))}
    const boxes=arrangeNodes(graph,{},direction),axis=direction==='LR'?'y':'x'
    const at=id=>boxes.get(id)[axis]
    for(const [id,neighbors] of [['s',['a','b']],['a',['c','d']],['b',['e']],['t',['c','d','e']]]){
      assert.ok(Math.abs(at(id)-(Math.min(...neighbors.map(at))+Math.max(...neighbors.map(at)))/2)<1e-5)
    }
    assert.deepEqual(arrangeNodes(graph,{},direction),boxes)
  }
})

test('分支以主线居中且留出净间距，空组框保持有限尺寸',()=>{
  const catalog={source:{output:'frame'},step:{inputs:['frame'],output:'frame'}}
  const graph={nodes:['s','a','b','t'].map((id,i)=>({id,op:i?'step':'source',x:0,y:i*10})),
    edges:[['s','a'],['s','b'],['a','t'],['b','t']].map(([source,target])=>({source,target})),groups:[{id:'empty',children:[],x:0,y:0,width:300,height:150}]}
  for(const direction of ['LR','TB']){
    const boxes=arrangeNodes(graph,catalog,direction),axis=direction==='LR'?'y':'x',size=direction==='LR'?'height':'width'
    const a=boxes.get('a'),b=boxes.get('b')
    assert.equal(boxes.get('s')[axis],(a[axis]+b[axis])/2)
    assert.equal(boxes.get('t')[axis],boxes.get('s')[axis])
    assert.ok(b[axis]-a[axis]>=(a[size]+b[size])/2+40)
    assert.ok([...boxes.values()].every(n=>['x','y','width','height'].every(k=>Number.isFinite(n[k]))))
  }
})

test('旧模型节点按已有算法升级并保留参数、布局和连线',()=>{
  const catalog={
    train_model:{legacy:true,defaults:{model:'logistic',params:{},seed:42}},
    RandomForest:{family:'train_model',fixed:{model:'random_forest'},defaults:{params:{},seed:42},class_options:{}},
    woe_encode:{legacy:true,defaults:{regularization:1}},
    WOEEncoder:{family:'encode_features',fixed:{encoder:'WOEEncoder'},inputs:['samples','pipeline'],defaults:{features:[],options:{}},class_options:{regularization:{}}}
  }
  const old={nodes:[{id:'enc',op:'woe_encode',params:{regularization:2},x:3,y:4},{id:'rf',op:'train_model',params:{model:'random_forest',params:{n_estimators:27}},x:5,y:6}],edges:[{source:'enc',target:'rf'}]}
  const graph=normalizeCanvas(old,catalog)
  assert.deepEqual(graph.nodes[0],{...old.nodes[0],op:'WOEEncoder',params:{features:[],options:{regularization:2}}})
  assert.deepEqual(graph.nodes[1],{...old.nodes[1],op:'RandomForest',params:{params:{n_estimators:27},seed:42}})
  assert.deepEqual(graph.edges,old.edges)
  assert.equal(inputPorts(graph.nodes[0],catalog)[0].id,'in')
  assert.deepEqual(normalizeCanvas(graph,catalog),graph)
})

test('每侧独立平分整条边，单锚点居中，多锚点与两端的间距相等',()=>{
  for(const node of [{x:130,y:75,width:200,height:96},{x:-20,y:48,width:271,height:143}]){
    for(const direction of ['LR','TB'])for(const side of ['in','out'])for(const count of [1,2,3,10,160]){
      const vertical=direction==='TB',axis=vertical?'x':'y',cross=vertical?'y':'x'
      const span=vertical?node.width:node.height,edge=node[cross]+(side==='in'?-1:1)*(vertical?node.height:node.width)/2
      const positions=Array.from({length:count},(_,i)=>portPosition(node,side,i,count,direction))
      positions.forEach((p,i)=>{
        assert.equal(p[cross],edge)
        assert.ok(Math.abs(p[axis]-(node[axis]-span/2+(i+1)*span/(count+1)))<1e-8)
      })
    }
  }
})

test('自定义节点按目录中的具名端口与内置节点互连',()=>{
  const catalog={
    custom_split:{inputs:['frame'],output:'partitions',output_ports:[{id:'train',type:'frame'},{id:'test',type:'frame'}]},
    custom_calibration:{inputs:['artifact','frame'],output:'artifact',input_ports:[{id:'artifact',types:['artifact']},{id:'calibration',types:['frame']}]},
    pair_samples:{inputs:['frame'],output:'samples',input_parameters:{train:'train',test:'test'}},train_model:{inputs:['samples'],output:'artifact'}
  }
  const graph={nodes:Object.keys(catalog).map(op=>({id:op,op})),edges:[]}
  for(const port of ['train','test'])assert.equal(connectionError(graph,catalog,'custom_split','pair_samples',port,port),'')
  assert.notEqual(connectionError(graph,catalog,'custom_split','pair_samples','out','train'),'')
  assert.equal(connectionError(graph,catalog,'custom_split','custom_calibration','test','calibration'),'')
  assert.notEqual(connectionError(graph,catalog,'custom_split','custom_calibration','test','artifact'),'')
  assert.equal(connectionError(graph,catalog,'train_model','custom_calibration','out','artifact'),'')
})

test('节点摘要显示绑定数据或当前参数，分类信息由目录单独提供',()=>{
  assert.equal(nodeSummary({op:'pandas_frame',params:{dataset_id:'sample',revision:3}},{data_source:true},'训练样本'),'训练样本 · v3')
  assert.equal(nodeSummary({op:'pandas_frame',params:{dataset_id:'',revision:1}},{data_source:true}),'待配置数据来源')
  assert.equal(nodeSummary({op:'split_dataset',params:{method:'random',parts:[{},{}]}},{}),'随机拆分 · 2 份数据集')
  assert.equal(nodeSummary({op:'train_model',params:{model:'logistic'}},{},null,{logistic:{name:'逻辑回归'}}),'逻辑回归')
  assert.equal(nodeSummary({op:'IVSelector',params:{options:{threshold:0.1}}},{selector_options:{threshold:{default:0.02}}}),'阈值 0.1')
  assert.equal(nodeSummary({op:'custom_feature'},{custom:true,signature:'def run(frame):'}),'Python · run(frame)')
})

test('校准模型和校准集分别连接对应端口，回归制品只进入回归评估',()=>{
  const catalog={
    pandas_frame:{inputs:[],output:'frame'},train_model:{inputs:['samples'],output:'artifact'},
    calibrate_model:{inputs:['artifact','frame'],output:'artifact',input_ports:[{id:'artifact',types:['artifact']},{id:'calibration',types:['frame']}]},
    train_regression:{inputs:['frame'],output:'regression_artifact',input_ports:[{id:'train'},{id:'test'}]},
    regression_report:{inputs:['regression_artifact'],output:'report'}
  }
  const graph={nodes:Object.keys(catalog).map(op=>({id:op,op})),edges:[]}
  const validate=(from,to,port='in')=>connectionError(graph,catalog,from,to,'out',port)
  assert.equal(validate('pandas_frame','calibrate_model','calibration'),'')
  assert.equal(validate('train_model','calibrate_model','artifact'),'')
  assert.notEqual(validate('pandas_frame','calibrate_model','artifact'),'')
  assert.notEqual(validate('train_regression','calibrate_model','artifact'),'')
  assert.equal(validate('train_regression','regression_report'),'')
  assert.deepEqual(inputPorts('train_regression',catalog).map(p=>p.id),['train','test'])
})

test('同一选区按节点实际边界对齐或等距分布',()=>{
  const nodes=[{id:'a',x:100,y:100,...nodeSize()},{id:'b',x:420,y:350,width:300,height:160},{id:'c',x:820,y:700,...nodeSize()}]
  for(const [command,axis,size,side] of [['left','x','width',-1],['centerX','x','width',0],['right','x','width',1],['top','y','height',-1],['centerY','y','height',0],['bottom','y','height',1]]){
    const other=axis==='x'?'y':'x',positions=selectionPositions(nodes,command)
    const limits=nodes.flatMap(n=>[n[axis]-n[size]/2,n[axis]+n[size]/2])
    const target=side<0?Math.min(...limits):side>0?Math.max(...limits):(Math.min(...limits)+Math.max(...limits))/2
    positions.forEach((p,i)=>{
      assert.equal(p[axis]+side*nodes[i][size]/2,target)
      assert.equal(p[other],nodes[i][other])
    })
  }
  for(const [command,axis,size] of [['distributeX','x','width'],['distributeY','y','height']]){
    const [a,b,c]=selectionPositions([...nodes].reverse(),command)
    assert.equal(a[axis],nodes[0][axis]);assert.equal(c[axis],nodes[2][axis])
    assert.equal(b[axis]-a[axis]-(nodes[0][size]+nodes[1][size])/2,c[axis]-b[axis]-(nodes[1][size]+nodes[2][size])/2)
    assert.deepEqual(selectionPositions(nodes.slice(0,2),command),[])
    const stacked=selectionPositions(nodes.map(n=>({...n,[axis]:0})),command)
    assert.ok(stacked[1][axis]-stacked[0][axis]>(nodes[0][size]+nodes[1][size])/2)
  }
})

test('复制分组时保留嵌套成员和内部具名端口，独立保存节点参数',()=>{
  const graph={
    nodes:['source','split','merge'].map(id=>({id,params:{label:id}})),
    groups:[{id:'outer',children:['split','inner']},{id:'inner',children:['merge']}],
    edges:[{source:'source',target:'split'},
      {source:'split',source_port:'train',target:'merge',target_port:'left'},
      {source:'split',source_port:'test',target:'merge',target_port:'right'}]
  }
  const copy=canvasFragment(graph,['outer','merge'])
  assert.deepEqual(copy.nodes.map(n=>n.id),['split','merge'])
  assert.deepEqual(copy.groups,graph.groups)
  assert.deepEqual(copy.edges,graph.edges.slice(1))
  copy.nodes[0].params.label='新名称'
  assert.equal(graph.nodes[1].params.label,'split')
})

test('横纵方向按实际节点尺寸排布，端口均匀排列且连线身份不变',()=>{
  const catalog={source:{inputs:[],output:'frame'},split_dataset:{inputs:['frame'],output:'partitions'},concat_frames:{inputs:['frame'],output:'frame'}}
  const parts=Array.from({length:6},(_,i)=>({id:'p'+i,name:'分区 '+i}))
  const nodes=['source','split_dataset','split_dataset','concat_frames'].map((op,i)=>({id:String(i),op,params:{parts},x:0,y:0}))
  const graph={nodes,edges:[{source:'0',target:'1'},{source:'0',target:'2'},{source:'1',source_port:'p5',target:'3',target_port:'left'},{source:'2',source_port:'p0',target:'3',target_port:'right'}]}
  Object.assign(nodes[2],{width:310,height:175})
  const edges=structuredClone(graph.edges)
  for(const direction of ['LR','TB']){
    const boxes=arrangeNodes(graph,catalog,direction)
    const a=boxes.get('1'),b=boxes.get('2'),vertical=direction==='TB'
    assert.deepEqual(nodeSize(a),nodeSize())
    assert.deepEqual(nodeSize(b),{width:310,height:175})
    assert.ok(vertical?Math.abs(a.x-b.x)>a.width:Math.abs(a.y-b.y)>a.height)
    const positions=parts.map((_,i)=>portPosition(a,'out',i,parts.length,direction))
    assert.equal(new Set(positions.map(p=>vertical?p.x:p.y)).size,6)
    assert.ok(positions.every(p=>vertical?p.y===a.y+a.height/2:p.x===a.x+a.width/2))
    assert.deepEqual(graph.edges,edges)
  }
})

test('美化先排嵌套组内成员，再将组框与外部节点按依赖排布',()=>{
  const graph={
    nodes:['source','a','b','c','d','sink','side'].map(id=>({id,x:0,y:0,...nodeSize()})),
    edges:[['source','a'],['a','b'],['b','c'],['c','d'],['d','sink'],['source','side'],['side','sink']].map(([source,target])=>({source,target})),
    groups:[{id:'outer',title:'训练',children:['inner','c']},{id:'inner',title:'处理',children:['a','b']}]
  }
  graph.nodes[2].width=320
  const connections=structuredClone(graph.edges)
  for(const direction of ['LR','TB']){
    const boxes=arrangeNodes(graph,{},direction)
    const start=(b,axis)=>b[axis]-b[axis==='x'?'width':'height']/2
    const end=(b,axis)=>b[axis]+b[axis==='x'?'width':'height']/2
    for(const group of graph.groups)for(const id of group.children)for(const axis of ['x','y']){
      assert.ok(start(group,axis)<start(boxes.get(id),axis))
      assert.ok(end(group,axis)>end(boxes.get(id),axis))
    }
    const axis=direction==='LR'?'x':'y',cross=direction==='LR'?'y':'x'
    for(const [from,to] of [['a','b'],['inner','c'],['source','outer'],['outer','d'],['d','sink']]){
      assert.ok(end(boxes.get(from),axis)<start(boxes.get(to),axis))
    }
    const side=boxes.get('side'),outer=boxes.get('outer')
    assert.equal(side[axis],boxes.get('d')[axis])
    assert.ok(['x','y'].some(key=>end(side,key)<start(outer,key)||end(outer,key)<start(side,key)))
    assert.ok(end(side,cross)<start(boxes.get('d'),cross)||end(boxes.get('d'),cross)<start(side,cross))
    assert.deepEqual(arrangeNodes(graph,{},direction),boxes)
    assert.deepEqual(graph.edges,connections)
    assert.deepEqual(graph.groups.map(g=>g.title),['训练','处理'])
  }
})

test('同一条流程离开组框后可再次进入，美化保留回连并紧凑排列组框',()=>{
  const graph={
    nodes:['source','split','train','model','report'].map(id=>({id,x:0,y:0,...nodeSize()})),
    edges:[['source','split'],['split','train'],['train','model'],['model','report']].map(([source,target])=>({source,target})),
    groups:[{id:'group',children:['split','report']}]
  }
  const boxes=arrangeNodes(graph,{},'LR'),group=boxes.get('group')
  assert.equal(group.width,244)
  assert.ok(boxes.get('source').x+100<group.x-group.width/2)
  assert.ok(group.x+group.width/2<boxes.get('train').x-100)
  assert.ok(boxes.get('train').x<boxes.get('model').x)
  assert.deepEqual(graph.edges.at(-1),{source:'model',target:'report'})
})

test('旧规则组合保留原顺序，每个输入独占一个锚点',()=>{
  const catalog={combine_rules:{inputs:['rules'],output:'artifact'},source:{inputs:[],output:'rules'}}
  const nodes=[{id:'a',op:'source'},{id:'b',op:'source'},{id:'c',op:'combine_rules'}]
  const g=normalizeCanvas({nodes,edges:[{source:'b',target:'c'},{source:'a',target:'c',target_port:'in'}]})
  assert.deepEqual(g.edges.map(e=>e.target_port),['group_1','group_2'])
  assert.deepEqual(inputPorts(g.nodes[2],catalog).map(p=>p.binding),['groups[0]','groups[1]'])
  assert.equal(nodes[2].rule_inputs,undefined)
  assert.match(connectionError(g,catalog,'a','c','out','group_2'),/已有/)
})

test('筛选链沿用分区或样本类型，已拟合端口只可接到应用节点的筛选器输入',()=>{
  const catalog={source:{inputs:[],output:'samples'},pick:{inputs:['frame','samples','pipeline'],output:'selected'},
    frame:{inputs:[],output:'frame'},apply_selection:{inputs:['frame','fitted'],output:'frame',input_ports:[{id:'data',types:['frame']},{id:'fitted',types:['fitted']}]}}
  const graph={nodes:['source','pick','pick','frame','apply_selection'].map((op,i)=>({op,id:String(i)})),
    edges:[{source:'0',target:'1'},{source:'1',target:'2'}]}
  assert.deepEqual(outputPorts(graph.nodes[2],catalog,graph).map(p=>p.type),['samples','fitted'])
  assert.equal(connectionError(graph,catalog,'2','4','fitted','fitted'),'')
  assert.match(connectionError(graph,catalog,'2','4','fitted','data'),/不能接收/)
  assert.match(connectionError(graph,catalog,'2','4','out','data'),/不能接收/)
  graph.edges[0].source='3'
  assert.equal(connectionError(graph,catalog,'2','4','out','data'),'')
})

test('拆分的两份输出可以独立连到同一个合并节点的左右端口',()=>{
  const catalog={split_dataset:{output:'partitions',inputs:['frame']},concat_frames:{output:'frame',inputs:['frame'],input_parameters:{left:'left',right:'right'}}}
  const g={nodes:[{id:'s',op:'split_dataset',params:{parts:[{id:'p1',name:'测试'},{id:'p2',name:'训练'}]}},{id:'c',op:'concat_frames'}],
    edges:[{source:'s',source_port:'p1',target:'c',target_port:'right'}]}
  assert.equal(connectionError(g,catalog,'s','c','p2','left'),'')
  assert.match(connectionError(g,catalog,'s','c','p2','right'),/已有/)
  assert.match(connectionError(g,catalog,'s','c','无此端口','left'),/不能接收/)
})

test('画布允许兼容分支，拦截类型不符、重复输入和循环',()=>{
  const catalog={source:{inputs:[],output:'data'},step:{inputs:['data'],output:'data'},report:{inputs:['model'],output:'report'}}
  const graph={nodes:[{id:'a',op:'source'},{id:'b',op:'step'},{id:'c',op:'step'},{id:'d',op:'report'}],edges:[{source:'b',target:'c'}]}
  assert.equal(connectionError(graph,catalog,'a','b'),'')
  assert.match(connectionError(graph,catalog,'a','c'),/已有/)
  assert.match(connectionError(graph,catalog,'c','b'),/循环/)
  assert.match(connectionError(graph,catalog,'a','d'),/不能接收/)
})
test('分层抽样的分区可接横向拼接，复合键只合并配对同名字段',()=>{
  const catalog={split_stratified:{family:'split_dataset',output:'partitions',inputs:['frame']},merge_frames:{inputs:['frame','frame'],output:'frame',input_parameters:{left:'left',right:'right'}}}
  const g={nodes:[{id:'s',op:'split_stratified',params:{parts:[{id:'hold',name:'留出集'}]}},{id:'m',op:'merge_frames'}],edges:[]}
  assert.equal(connectionError(g,catalog,'s','m','hold','right'),'')
  assert.equal(outputPorts(g.nodes[0],catalog)[0].binding,'["hold"]')
  const fields=(...names)=>names.map(name=>({name}))
  assert.deepEqual(mergedFields(fields('客户','月份','金额'),fields('编码','月份','金额'),{left_on:['客户','月份'],right_on:['编码','月份']}),
    fields('客户','月份','金额_x','编码','金额_y'))
})

function exampleCatalog(){
  const op=(output,inputs=[],defaults={})=>({output,inputs,defaults})
  const split={...op('partitions',['frame'],{parts:[{id:'build',ratio:.65},{id:'hold',ratio:.35}],seed:9}),family:'split_dataset'}
  return {pandas_frame:{...op('frame',[],{dataset_id:'',revision:1,acquisition:{}}),data_source:true},
    load_pickle:{...op('frame'),data_source:true},label_definition:op('label_config',['frame']),field_set:{...op('frame',['frame','label_config'],{fields:[]}),input_ports:[{id:'labels',types:['label_config']}]},
    split_random:split,split_stratified:split,concat_frames:{...op('frame',['frame']),input_ports:[{id:'left'},{id:'right'}]},derive_feature:op('frame',['frame']),
    LogisticRegression:{...op('artifact',['samples','frame']),family:'train_model'},
    LinearRegression:{...op('regression_artifact',['regression_samples','frame']),family:'train_regression',
      input_ports:[{id:'train',types:['frame','regression_samples']},{id:'test',types:['frame']}]},
    NullSelector:{...op('selected',['samples','frame','pipeline']),selector_options:{}},
    VarianceSelector:{...op('selected',['samples','frame','pipeline']),selector_options:{}},
    apply_selection:{...op('frame',['frame','fitted']),input_ports:[{id:'data',types:['frame']},{id:'fitted',types:['fitted']}]},regression_report:op('report',['regression_artifact']),
    evaluate_report:op('report',['artifact']),mine_rules:op('rules',['samples']),combine_rules:op('artifact',['rules'])}
}
test('数据集配置映射为分类主标签和独立评估标签，保留零与布尔正类',()=>{
  const ds={columns:[{name:'复贷'},{name:'FPD'}],target_definition:{targets:['FPD','复贷'],primary_index:1,positive_labels:{复贷:0,FPD:false},handle_missing_target:'positive'}}
  const p=nodeParams('label_definition',exampleCatalog(),ds)
  assert.equal(p.target,'复贷')
  assert.equal(p.positive_label,0)
  assert.deepEqual(p.evaluation_targets,['FPD'])
  assert.deepEqual(p.positive_labels,{FPD:false})
  assert.equal(p.handle_missing_target,'positive')
  assert.equal(labelFields(p,ds.columns).find(c=>c.primaryLabel).name,'复贷')
  assert.equal(datasetLabelParams(ds,[{name:'FPD'}]),null)
  assert.equal(datasetLabelParams({...ds,kind:'graph'}),null)
})
test('模板与快速入门继承逾期和字典定义，按主标签分层且不将来源列纳入特征',()=>{
  const catalog={...exampleCatalog(),exploration_report:{output:'report',inputs:['frame'],defaults:{}},
    feature_batch_report:{output:'report',inputs:['frame'],defaults:{},input_ports:[{id:'sample',multiple:true,types:['frame']}]}}
  for(const [target_definition,primary] of [
    [{label_mode:'overdue',overdue:['MOB1'],dpds:[7,3],overdue_operator:'>=',del_grey:true,primary_index:1},'MOB1>=3'],
    [{target:{7:{field:'MOB1',operator:'>',value:7},3:{field:'MOB1',operator:'>',value:3}},target_order:['7','3'],primary_index:1},'3']
  ]){
    const ds={id:'样本',revision:3,columns:[{name:'评分'},{name:'MOB1'}],default_features:['MOB1','评分'],target_definition}
    const graphs=[templateGraph('model',catalog,ds),...['model','rules','features','exploration'].map(kind=>starterGraph(kind,catalog,ds,{features:ds.default_features}))]
    for(const graph of graphs){
      const p=graph.nodes.find(n=>n.op==='label_definition').params
      assert.equal(labelFields(p,ds.columns).find(c=>c.primaryLabel).name,primary)
      if(p.overdue)assert.equal(p.del_grey,true)
      const split=graph.nodes.find(n=>n.op==='split_stratified')
      if(split)assert.equal(split.params.stratify,primary)
      assert.deepEqual(graph.nodes.find(n=>n.op==='field_set')?.params.fields||graph.nodes.at(-1).params.features,['评分'])
    }
    const p=graphs[0].nodes.find(n=>n.op==='label_definition').params
    if(p.dpds)p.dpds[0]=0
    else p.target['7'].value=0
    assert.equal(target_definition.dpds?.[0]??target_definition.target['7'].value,7)
    for(const key of ['model','regression']){
      const n=starterGraph(key,catalog,ds,{target:'MOB1',features:['评分'],positive:0}).nodes.find(n=>n.op==='label_definition')
      assert.deepEqual(n.params,{target:'MOB1',task_type:key==='regression'?'regression':'classification',positive_label:0})
    }
    assert.ok(!starterGraph('exploration',catalog,ds,{target:'',features:['评分']}).nodes.some(n=>n.op==='label_definition'))
  }
})
test('多源画布不自动借用另一支的定义，按实际端口读取，保留已有标签和历史版本',()=>{
  const catalog=exampleCatalog()
  const ds={id:'甲',revision:2,columns:[{name:'FPD'}],target_definition:{targets:['FPD'],positive_labels:{FPD:1}}}
  const a={id:'a',op:'pandas_frame',params:{dataset_id:'甲',revision:2}},b={id:'b',op:'pandas_frame',params:{dataset_id:'乙',revision:2}}
  const field={id:'f',op:'field_set',params:{}},merge={id:'m',op:'merge_frames',params:{}}
  const graph={nodes:[a,b,field,merge],edges:[{source:'a',target:'f',target_port:'in'},{source:'b',target:'f',target_port:'in_2'},
    {source:'a',target:'m',target_port:'left'},{source:'b',target:'m',target_port:'right'}]}
  assert.equal(labelSource(graph,catalog),null)
  assert.equal(labelSource(graph,catalog,field,'out'),a)
  assert.equal(labelSource(graph,catalog,field,'out_2'),b)
  assert.equal(labelSource(graph,catalog,merge),null)
  for(const source of [b,{...a,params:{dataset_id:'甲',revision:1}}]){
    const template=templateGraph('model',catalog,ds,source)
    assert.ok(!template.nodes.find(n=>n.op==='label_definition').params.target)
  }
  const label={id:'y',op:'label_definition',params:{target:'自定义',positive_label:'拒绝'}}
  const used=templateGraph('model',catalog,ds,a,'LR',{current:{nodes:[a,label],edges:[{source:'a',target:'y',target_port:'in'}]}})
  assert.deepEqual(used.nodes.find(n=>n.id==='y').params,label.params)
})
test('起步流程只绑定明确选定的版本、目标与字段，训练和分析均包含对应报告',()=>{
  const catalog={...exampleCatalog(),exploration_report:{output:'report',inputs:['frame'],defaults:{}},
    feature_batch_report:{output:'report',inputs:['frame'],defaults:{},input_ports:[{id:'sample',multiple:true,types:['frame']}]}}
  const ds={id:'已选',revision:7,default_target:'其他目标',default_features:['其他字段']}
  for(const [kind,end] of Object.entries({model:'evaluate_report',rules:'evaluate_report',regression:'regression_report',
    exploration:'exploration_report',features:'feature_batch_report'})){
    const graph=starterGraph(kind,catalog,ds,{target:'目标',features:['申请金额'],positive:0})
    assert.equal(graph.nodes[0].params.dataset_id,'已选')
    assert.equal(graph.nodes[0].params.revision,7)
    assert.equal(graph.nodes.at(-1).op,end)
    const label=graph.nodes.find(n=>n.op==='label_definition')
    assert.equal(label.params.target,'目标')
    assert.equal(label.params.positive_label,0)
    assert.equal(label.params.task_type,kind==='regression'?'regression':'classification')
    const field=graph.nodes.find(n=>n.op==='field_set')
    assert.deepEqual(field?field.params.fields:graph.nodes.at(-1).params.features,['申请金额'])
    if(field)assert.equal(new Set(graph.nodes.map(n=>n.y)).size,2)
    for(const e of graph.edges){
      const remaining={...graph,edges:graph.edges.filter(edge=>edge!==e)}
      assert.equal(connectionError(remaining,catalog,e.source,e.target,e.source_port,e.target_port),'',kind)
    }
  }
  const unlabeled=starterGraph('exploration',catalog,ds,{features:['产品']})
  assert.deepEqual(unlabeled.nodes.map(n=>n.op),['pandas_frame','exploration_report'])
  assert.equal(unlabeled.edges[0].source_port,'out')
})
test('四个示例只使用公开节点、当前参数及具名端口，提示数据集不自动绑定',()=>{
  const catalog=exampleCatalog(),ds={id:'提示',revision:3,default_target:'标签',default_features:['标签','甲','乙']}
  for(const kind of ['datasets','model','selection','rules']){
    const a=templateGraph(kind,catalog,ds),b=templateGraph(kind,catalog,ds)
    assert.equal(a.version,2)
    assert.equal(a.nodes[0].params.dataset_id,'')
    const split=a.nodes.find(n=>catalog[n.op].family==='split_dataset')
    assert.equal(split.params.parts[0].ratio,.65)
    split.params.parts[0].ratio=0
    assert.equal(b.nodes.find(n=>n.id===split.id).params.parts[0].ratio,.65)
    if(kind==='datasets'){
      assert.deepEqual(a.edges.slice(1).map(e=>[e.source_port,e.target_port]),[['build','left'],['hold','right']])
    }else{
      assert.deepEqual(a.nodes.find(n=>n.op==='field_set').params.fields,['甲','乙'])
      assert.equal(split.params.stratify,'标签')
      assert.ok(a.edges.some(e=>e.source_port==='@samples'))
    }
    if(kind==='rules')assert.ok(a.edges.some(e=>e.target_port==='group_1'))
  }
  catalog.LogisticRegression.legacy=true
  assert.throws(()=>templateGraph('model',catalog,ds),/当前算子目录/)
})
test('字段集保留标签和报告维度，建模样本可直接接入分类训练',()=>{
  const cols=['MOB6','金额','评分','其他'].map(name=>({name}))
  const labeled=labelFields({label_mode:'overdue',overdue:['MOB6'],dpds:[7,30],overdue_operator:'>'},cols)
  assert.equal(labeled.find(c=>c.primaryLabel).overdueTitle,'MOB6 > 7')
  assert.equal(nodeSummary({op:'label_definition',params:{label_mode:'overdue',overdue:['MOB6'],dpds:[7,30],overdue_operator:'>=',primary_index:1}}),'分类 · MOB6 >= 30（共 2 个口径）')
  const filtered=projectedFields({mode:'keep',fields:['评分','MOB6','金额'],amount:'金额'},labeled)
  assert.deepEqual(filtered.map(c=>c.name),['评分','MOB6','金额','MOB6_7+','MOB6_30+'])
  assert.ok(!projectedFields({mode:'exclude',fields:[]},labeled).some(c=>c.name==='MOB6'))
  assert.equal(filtered.find(c=>c.name==='金额').reportOnly,true)
  const catalog={split_random:{family:'split_dataset'},define_labels:{output:'frame'},field_set:{output:'frame'},model:{inputs:['samples','split_pair']}}
  const nodes=[{id:'s',op:'split_random',params:{parts:[{id:'train',name:'训练'},{id:'test',name:'测试'}]}},{id:'m',op:'model'},
    {id:'y',op:'define_labels',params:{}},{id:'f',op:'field_set',params:{}}]
  const graph={nodes,edges:[{source:'s',source_port:'train',target:'y'},{source:'s',source_port:'test',target:'y',target_port:'test'},
    {source:'y',target:'f'}]}
  assert.equal(outputPorts(nodes[3],catalog,graph)[0].type,'samples')
  assert.equal(connectionError(graph,catalog,'s','m','@samples'),'')
  graph.edges.splice(1,1)
  assert.equal(outputPorts(nodes[3],catalog,graph)[0].type,'frame')
})

test('独立回归标签可提供规则，样本类型由使用规则的节点决定',()=>{
  const catalog={label_definition:{output:'label_config',inputs:['frame']},field_set:{output:'frame',inputs:['frame','label_config']},
    split_random:{family:'split_dataset',output:'partitions'},LinearRegression:{family:'train_regression',inputs:['regression_samples'],
      input_ports:[{id:'train',types:['frame','regression_samples']},{id:'labels',types:['label_config']}]},
    LogisticRegression:{family:'train_model',inputs:['samples'],input_ports:[{id:'labels',types:['label_config']}]}}
  const nodes=[{id:'y',op:'label_definition',params:{task_type:'regression',target:'金额'}},{id:'f',op:'field_set',params:{}},
    {id:'s',op:'split_random',params:{parts:[{id:'a'},{id:'b'}]}},{id:'m',op:'LinearRegression'},{id:'c',op:'LogisticRegression'}]
  const graph={nodes,edges:[{source:'f',target:'s'},{source:'y',target:'f',target_port:'labels'}]}
  assert.deepEqual(inputPorts(nodes[0],catalog).map(p=>p.id),['in'])
  assert.equal(outputPorts(nodes[0],catalog,graph)[0].type,'label_config')
  assert.equal(outputPorts(nodes[2],catalog,graph).at(-1).type,'regression_samples')
  assert.equal(connectionError(graph,catalog,'s','m','@samples','train'),'')
  assert.match(connectionError(graph,catalog,'y','c','out','labels'),/任务类型/)
})

test('根据所选输出分支复用取数版本、前处理、拆分、模型参数和组框',()=>{
  const catalog=exampleCatalog()
  const n=(id,op,params={})=>({id,op,params,x:0,y:0})
  const nodes=[n('s1','pandas_frame',{dataset_id:'另一张表'}),n('s2','load_pickle',{dataset_id:'运行',revision:4,acquisition:{filename:'样本.pkl'}}),
    n('d','derive_feature',{field_name:'平方',expression:'甲*甲'}),n('y','label_definition',{target:'违约'}),
    n('f','field_set',{mode:'keep',fields:['平方']}),n('p','split_random',{seed:22,parts:[{id:'aa',ratio:.8},{id:'bb',ratio:.2}]}),
    n('m','LogisticRegression',{params:{C:2}}),n('r','evaluate_report',{bins:7})]
  const edges=[['s1','y','out','in'],['s2','d'],['d','y','out','in_2'],['y','f','data_2'],['f','p'],['p','m','@samples'],['m','r']]
    .map(([source,target,source_port='out',target_port='in'])=>({source,target,source_port,target_port}))
  const g={nodes,edges,groups:[{id:'g',title:'特征工程',children:['d','y','f']}]}
  const original=structuredClone(g),source=exampleSource(g,catalog,'r')
  assert.equal(source.id,'s2')
  const model=templateGraph('model',catalog,{},source,'TB',{current:g,selectedId:'r'})
  assert.equal(model.direction,'TB')
  assert.ok(!model.nodes.some(n=>n.id==='s1'))
  for(const id of ['s2','d','y','f','p','m','r']){
    const prior=nodes.find(n=>n.id===id)
    assert.deepEqual(model.nodes.find(n=>n.id===id).params,{...catalog[prior.op].defaults,...prior.params})
  }
  assert.deepEqual(model.edges.filter(e=>e.target==='y'),[edges[2]])
  assert.deepEqual(model.groups[0].children,['d','y','f'])
  assert.deepEqual(g,original)
  const data=templateGraph('datasets',catalog,{},source,'LR',{current:g,selectedId:'p'})
  assert.deepEqual(data.edges.filter(e=>e.source==='p').map(e=>e.source_port),['aa','bb'])
  nodes.find(n=>n.id==='y').params.task_type='regression'
  const regression=templateGraph('selection',catalog,{},source,'LR',{current:g,selectedId:'p'})
  assert.equal(regression.nodes.at(-1).op,'regression_report')
  assert.equal(regression.nodes.filter(n=>n.op==='apply_selection').length,2)
  assert.throws(()=>templateGraph('rules',catalog,{},source,'LR',{current:g,selectedId:'p'}),/分类标签/)
})

test('示例接入预先配置的运算链，并使用三个实际分区端口',()=>{
  const catalog=exampleCatalog()
  const n=(id,op,params)=>({id,op,x:0,y:0,params})
  const g={nodes:[n('rule','label_definition',{target:'约定标签',positive_label:'坏'}),
      n('f','field_set',{mode:'keep',fields:['甲']}),n('split','split_random',{parts:['春','夏','秋'].map((name,i)=>({id:'part'+i,name,ratio:[.5,.3,.2][i]}))})],
    edges:[{source:'rule',target:'f',target_port:'labels'},{source:'f',target:'split'}]}
  const result=templateGraph('datasets',catalog,{id:'仅提示'},null,'LR',{current:g})
  assert.equal(result.nodes.find(n=>n.op==='pandas_frame').params.dataset_id,'')
  assert.equal(result.nodes.find(n=>n.id==='rule').params.positive_label,'坏')
  assert.deepEqual(result.edges.filter(e=>e.source==='split').map(e=>e.source_port),['part0','part1','part2'])
  assert.equal(result.nodes.filter(n=>n.op==='concat_frames').length,2)
})
test('运算按输入端口保留数据类型和分支编号',()=>{
  const catalog={src:{output:'frame'},label_definition:{output:'label_config',inputs:['frame']},field_set:{inputs:['frame']},derive_feature:{inputs:['frame']}}
  const nodes=[{id:'a',op:'src'},{id:'b',op:'src'},{id:'y',op:'label_definition'},{id:'f',op:'field_set'},{id:'d',op:'derive_feature'}]
  const graph={nodes,edges:[{source:'a',target:'y'},{source:'b',target:'y',target_port:'in_2'},{source:'y',source_port:'data_2',target:'f',target_port:'in_2'}]}
  assert.deepEqual(outputPorts(nodes[2],catalog,graph).map(p=>p.id),['out','data','data_2'])
  assert.deepEqual(inputPorts(nodes[2],catalog,graph).map(p=>p.id),['in','in_2','in_3'])
  graph.edges.shift()
  assert.deepEqual(outputPorts(nodes[2],catalog,graph).map(p=>p.id),['out','data_2'])
  assert.equal(connectionError(graph,catalog,'f','d','out_2'),'')
})

test('提示数据仅用于未连入数据的端口，换提示数据保留运算字段和分支',async()=>{
  const {flowDatasetForNode,inputFieldRequests}=await import('../src/flow-schema.js')
  const catalog={src:{data_source:true,output:'frame'},derive_feature:{inputs:['frame']},field_set:{inputs:['frame']},merge_frames:{inputs:['frame']},split_group:{family:'split_dataset'}}
  const [src,derive,filter,join,split]=['src','derive_feature','field_set','merge_frames','split_group'].map(op=>({id:op,op,params:{}}))
  src.params={dataset_id:'actual',revision:2}
  derive.params={field_name:'衍生'}
  filter.params={mode:'keep',fields:['衍生']}
  const graph={version:2,nodes:[src,derive,filter,join,split],edges:[]}
  const ctx={catalog,graph,hint:{id:'hint',columns:[{name:'参考'}]},snapshots:new Map([['actual/2',{columns:[{name:'真实'}]}]])}
  assert.equal(connectionError(graph,catalog,derive.id,filter.id),'')
  const describe=n=>flowDatasetForNode(n,ctx)
  const names=cols=>cols.map(c=>c.name)
  assert.deepEqual(names(describe(derive).columns),['参考'])
  assert.deepEqual(names(describe(join).joinInputs.right),['参考'])
  graph.edges.push({source:src.id,target:derive.id},{source:derive.id,target:filter.id},{source:filter.id,target:join.id,target_port:'left'},
    {source:filter.id,target:split.id})
  assert.deepEqual(names(describe(filter).columns),['真实','衍生'])
  assert.deepEqual(names(describe(split).columns),['衍生'])
  assert.deepEqual(names(describe(join).joinInputs.left),['衍生'])
  const request=inputFieldRequests(split,graph,catalog)[0]
  assert.equal(request.source,filter.id)
  assert.equal(request.flow_graph.nodes.length,3)
  ctx.hint=null
  assert.deepEqual(names(describe(split).columns),['衍生'])
  assert.deepEqual(describe(join).joinInputs.right,[])
})
