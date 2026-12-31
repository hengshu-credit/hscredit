import test from 'node:test'
import assert from 'node:assert/strict'
import {readNodeParameters,selectModels,taskConfiguration,taskEditorKeys,taskExecutionKey} from '../src/task-flow-editor.js'

const step=(op,title,params)=>({op,id:op,title,params,x:0,y:0})
const source=step('model_source','样本',{kind:'model',workflow:true,dataset_id:'开发',dataset_revision:2,features:['甲','乙'],model_mode:'experiment',rule_name:'规则集'})
const train=step('model_candidates','训练',{models:['logistic'],threshold:0.31,library_params:{tuner:{sampler:'random'}}})
const report=step('model_evaluation','评估',{library_params:{model_excel:{with_plots:false}}})
const graph={nodes:[source,train,report,step('task_result','结果',{})]}

test('任务画布按节点合并库参数，可选分支的开关随归属节点展示',()=>{
  const config=taskConfiguration(graph)
  assert.deepEqual(config.library_params,{tuner:{sampler:'random'},model_excel:{with_plots:false}})
  assert.deepEqual(taskEditorKeys(source,config),['dataset_id','dataset_revision','features','model_mode'])
  assert.deepEqual(taskEditorKeys(step('model_comparison','模型对比',{model_mode:'compare'}),{...config,model_mode:'compare'}),['model_mode'])
  const explore=step('explore_snapshot','样本',{kind:'explore',workflow:true,dataset_id:'开发',group:null})
  assert.ok(taskEditorKeys(explore,{...explore.params,features:['评分']}).includes('group'))
})

test('移动、改名、参数键换序保留结果，换样本版本、字段顺序、参数或步骤后旧结果失效',()=>{
  const key=taskExecutionKey(graph)
  const moved=structuredClone(graph)
  Object.assign(moved.nodes[0],{title:'新名称',x:390,width:260})
  moved.nodes[1].params=Object.fromEntries(Object.entries(train.params).reverse())
  assert.equal(taskExecutionKey(moved),key)
  for(const change of [
    g=>g.nodes[0].params.dataset_revision++,
    g=>g.nodes[0].params.features.reverse(),
    g=>g.nodes[1].params.threshold=0.51,
    g=>g.nodes[2].params.library_params.model_excel.with_plots=true,
    g=>g.nodes.splice(2,1),
  ]){
    const edited=structuredClone(graph)
    change(edited)
    assert.notEqual(taskExecutionKey(edited),key)
  }
})

test('节点 JSON 保留类型与归属，拒绝重复键和跨节点覆盖',()=>{
  const read=text=>readNodeParameters(text,train,graph)
  assert.deepEqual(read('{"threshold":0.7,"models":["logistic"]}'),{threshold:0.7,models:['logistic']})
  assert.throws(()=>read('[]'),/对象/)
  assert.throws(()=>read('{"models":"logistic"}'),/数组/)
  assert.throws(()=>read('{"models":[],"models":[]}'),/重复/)
  assert.throws(()=>read('{"kind":"flow"}'),/原任务/)
  assert.throws(()=>read('{"dataset_revision":3}'),/样本/)
  assert.throws(()=>read('{"library_params":{"model_excel":{}}}'),/评估/)
})

test('切换候选模型只保留入选模型的构造、拟合和搜索参数',()=>{
  const original={model_params:{a:{C:3},b:{}},model_fit_params:{b:{sample_weight:'金额'}},search_spaces:{a:{C:[1,2]},b:{}}}
  assert.deepEqual(selectModels(original,['a']),{models:['a'],model_params:{a:{C:3}},model_fit_params:{},search_spaces:{a:{C:[1,2]}}})
  assert.ok(original.model_fit_params.b)
})
