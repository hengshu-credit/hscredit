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

test('数据探索在目标变量下方使用统一的运行参数栏，字段布局不另设入口',()=>{
  const board=descendants(template('App')).find(n=>n.tag==='ExploreFieldBoard')
  const settings=elements(board).find(n=>n.props.some(p=>p.name==='slot'&&p.arg?.content==='settings'))
  inOrder(elements(settings),'TargetConfig','OptionalParameters')
  const parameters=descendants(board).filter(n=>n.tag==='OptionalParameters')
  assert.equal(parameters.length,1)
  assert.ok(parameters[0].props.some(p=>p.name==='context'&&p.value.content==='explore'))
  assert.ok(!parameters[0].props.some(p=>['row-editor','title'].includes(p.name)))
})

test('目标统计只在配置栏展示，探索结果保留图表标签和样本范围选择',()=>{
  inOrder(elements(template('components/TargetConfig')),'TargetStatistics')
  const result=template('components/InteractionExplorer')
  assert.doesNotMatch(result.loc.source,/目标标签概况/)
  const nodes=descendants(result)
  assert.ok(!nodes.some(n=>n.tag==='DataTable'&&n.props.some(p=>p.arg?.content==='rows'&&p.exp?.content==='targetCounts')))
  const choices=nodes.filter(n=>n.tag==='el-select').map(n=>n.props.find(p=>p.name==='model')?.exp.content)
  assert.ok(choices.includes('targetName')&&choices.includes('population'))
})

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

test('桌面、紧凑任务列表及详情都可独立打开只读画布，无需先有报告',()=>{
  const center=descendants(template('components/TaskCenter'))
  const entries=center.filter(n=>n.tag==='el-button'&&n.children.some(c=>c.content==='查看流程画布'))
  assert.equal(entries.length,2)
  for(const entry of entries){
    assert.ok(!entry.props.some(p=>p.name==='if'||p.arg?.content==='disabled'))
    assert.ok(entry.props.some(p=>p.arg?.content==='click'&&p.exp.content.includes('row.id')))
  }
  for(const detail of center.filter(n=>n.tag==='TaskDetail')){
    assert.ok(detail.props.some(p=>p.name==='show-canvas'))
    assert.ok(detail.props.some(p=>p.arg?.content==='view-canvas'))
  }
  const viewer=descendants(template('components/JobFlowViewer'))
  const canvas=viewer.find(n=>n.tag==='FlowCanvas')
  for(const name of ['read-only','inspectable'])assert.ok(canvas.props.some(p=>p.name===name))
  for(const name of ['inspect','results'])assert.ok(canvas.props.some(p=>p.arg?.content===name))
  assert.ok(viewer.some(n=>n.tag==='FlowNodeResult'))
})
