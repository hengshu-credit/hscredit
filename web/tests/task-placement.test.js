import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {parse} from 'vue/compiler-sfc'

function template(file){
  const source=readFileSync(new URL('../src/'+file+'.vue',import.meta.url),'utf8')
  const {descriptor,errors}=parse(source)
  assert.deepEqual(errors,[])
  return descriptor.template.ast
}
function elements(node){
  return (node.children||[]).filter(child=>child.tag)
}
function descendants(node){
  return elements(node).flatMap(c=>[c,...descendants(c)])
}
function inOrder(nodes,...tags){
  const found=nodes.filter(n=>tags.includes(n.tag)).map(n=>n.tag)
  assert.deepEqual(found,tags)
}

test('分析页的运行区在设置和预览之后，跟踪和结果按顺序追加',()=>{
  const app=descendants(template('App'))
  const board=app.find(n=>n.tag==='ExploreFieldBoard')
  inOrder(elements(board),'InteractionExplorer','ExploreBinning','ExploreFieldStatistics','TaskRunBar','BatchResultPicker','TaskDetail','WorkbookReport')
  const third=app.find(n=>n.tag==='template'&&elements(n).some(c=>c.tag==='TaskRunBar'))
  inOrder(elements(third),'section','TaskRunBar')
  assert.ok(app.findLast(n=>n.tag==='TaskDetail').loc.start.offset>third.loc.end.offset)
  inOrder(elements(template('components/StrategyWorkbench')),'section','StrategyPreview','TaskRunBar','BatchResultPicker','WorkflowResults')
  inOrder(elements(template('components/ModelWorkbench')),'section','section','TaskRunBar','BatchResultPicker','WorkflowResults')
  inOrder(descendants(template('components/FlowWorkbench')),'FlowCanvas','HeightResizeHandle','TaskRunBar','TaskDetail')
})

test('工作簿在分析结果、下载和历史配置之后，始终是同级最后一个内容块',()=>{
  for(const name of ['WorkflowResults','TaskDetail']){
    const root=template('components/'+name)
    const group=descendants(root).find(n=>elements(n).some(c=>c.tag==='WorkbookReport'))
    assert.equal(elements(group).at(-1).tag,'WorkbookReport')
    inOrder(descendants(root),'TaskOutput','WorkbookReport')
  }
})
