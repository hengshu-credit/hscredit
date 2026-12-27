import test from 'node:test'
import assert from 'node:assert/strict'
import {expectedOutput,fileKind,flowNodeStates,outputPaths,resultEntries} from '../src/flow-results.js'

const graph={nodes:[
  {id:'a',op:'model',title:'同名'},{id:'b',op:'model',title:'同名'},
  {id:'c',op:'evaluate_report'},{id:'d',op:'label_definition'}
],edges:[{source:'a',target:'c'}]}
const catalog={
  model:{output:'artifact',group:'分类模型'},
  evaluate_report:{inputs:['artifact','frame'],input_ports:[{id:'in',types:['artifact']},{id:'sample',types:['frame']}],label:'分类与规则评估',output:'report'},
  regression_report:{inputs:['regression_artifact'],output:'report'},
  graph_report:{inputs:['graph_model'],output:'report'},
  comparison_report:{inputs:['artifact','frame','rules'],input_ports:[{id:'model',types:['artifact','rules']},{id:'sample',types:['frame']}]},
  custom_report:{inputs:['artifact'],unavailable:'未安装'},
  combine_rules:{inputs:['rules'],input_ports:[{id:'group',types:['rules']}]}
}

test('编辑和历史画布以实际执行状态区分未连接标签、已完成、失败和未运行',()=>{
  assert.equal(flowNodeStates(graph),undefined)
  assert.deepEqual(flowNodeStates(graph,'失败',{completed:['a'],current:'b'}),{a:'已完成',b:'失败',c:'未运行',d:'未参与'})
  assert.deepEqual(flowNodeStates(graph,'成功'),{a:'已完成',b:'已完成',c:'已完成',d:'未参与'})
})

test('评估建议使用主输入端口，排除已连接及不可用节点',()=>{
  const suggest=node=>outputPaths(node,graph,catalog)[0].suggestions.map(s=>[s.op,s.slot])
  assert.deepEqual(suggest(graph.nodes[0]),[['comparison_report','model']])
  assert.deepEqual(suggest(graph.nodes[1]),[['evaluate_report','in'],['comparison_report','model']])
  for(const [output,expected] of [['graph_model',[['graph_report','in']]],['regression_artifact',[['regression_report','in']]],
    ['rules',[['combine_rules','group'],['comparison_report','model']]]]){
    const n={op:'test',id:'extra'}
    const paths=outputPaths(n,graph,{...catalog,test:{output}})
    assert.deepEqual(paths[0].suggestions.map(s=>[s.op,s.slot]),expected)
  }
  assert.match(expectedOutput(graph.nodes[2],catalog.evaluate_report),/预测明细/)
})

test('结果目录不依赖标题，报告优先且保留中间节点与未分配的流程文件',()=>{
  const outputs={a:{files:[],summary:{行数:20}},b:{files:['model_n5.joblib']},c:{files:['report_n7.xlsx','predictions_n7.csv']}}
  const entries=resultEntries(graph,catalog,{result:{node_outputs:outputs},artifacts:['flow.py',...Object.values(outputs).flatMap(o=>o.files)]})
  assert.deepEqual(entries.map(e=>e.id),['c','b','a',null])
  assert.equal(entries[2].output.summary.行数,20)
  assert.deepEqual(entries[3].output.files,['flow.py'])
  assert.equal(fileKind(entries[1].output.files[0]).publish,true)
  assert.equal(fileKind('graph_n4.pkl').publish,undefined)
  assert.equal(fileKind('report_n5.xlsx').workbook,true)
  assert.equal(resultEntries(graph,catalog,{artifacts:['report.xlsx']})[0].id,null)
})
