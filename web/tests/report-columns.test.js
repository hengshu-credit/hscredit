import test from 'node:test'
import assert from 'node:assert/strict'
import {reportColumns,featureBinValue} from '../src/report-columns.js'
import {overdueLabels,displayReportLabel} from '../src/field-labels.js'

test('优先沿用报告原始层级，两级名称都可含分隔符，索引列跨行',()=>{
  const row={'模型名称':'逻辑回归','评分 / KS / 测试 / 近期':0.2,'评分 / KS / 开发':0.3}
  const headers={'模型名称':['模型名称',''],'评分 / KS / 测试 / 近期':['评分 / KS','测试 / 近期'],'评分 / KS / 开发':['评分 / KS','开发']}
  const [index,group]=reportColumns([row],undefined,headers)
  assert.deepEqual(index,{key:'模型名称',label:'模型名称'})
  assert.equal(group.label,'评分 / KS')
  assert.deepEqual(group.children.map(c=>c.label),['测试 / 近期','开发'])
})

test('历史模型对比按指标分组，普通斜杠列和无分组的评估表保持原样',()=>{
  const row={模型名称:'决策树',逾期指标:'MOB1_15+','KS / 训练集':0.21,'KS / 测试集 / 近期':0.19,'AUC / 训练集':0.68}
  const columns=reportColumns([row])
  assert.deepEqual(columns.map(c=>c.label),['模型名称','逾期指标','KS','AUC'])
  assert.deepEqual(columns[2].children.map(c=>c.label),['训练集','测试集 / 近期'])
  assert.deepEqual(reportColumns([{'名称 / 含义':'原值','名称 / 备注':'原文'}]),[])
  assert.deepEqual(reportColumns([{统计项:'KS','测试集 / 近期':0.21}]),[])
})

test('树规则、规则集和历史元组列名保留列键及引号',()=>{
  const tree={'分箱详情 / 节点编号':2,'分箱详情 / 规则分类':'二叉树','首笔 / 逾期 / 好样本数':11}
  const rules={'规则详情 / 分箱':'命中','首笔 / 逾期 / 样本占比':0.1}
  const tuple={"('分箱详情', '指标名称')":'age_year',"(\"首笔'逾期\", '分档IV值')":0.1}
  for(const row of [tree,rules,tuple]){
    const columns=reportColumns([row])
    assert.deepEqual(columns.flatMap(c=>c.children.map(child=>child.key)),Object.keys(row))
    assert.equal(columns[1].label,row===tuple?"首笔'逾期":'首笔 / 逾期')
  }
})

test('分箱详情和各逾期口径分组，同名指标仍按原列取值',()=>{
  const row={
    '分箱详情 / 分箱标签':'[6, 773)', '分箱详情 / 样本总数':24,
    'MOB1_15+ / 好样本数':11, 'MOB1_15+ / 坏样本率':0.541667,
    'MOB1_30+ / 好样本数':15, 'MOB1_30+ / 坏样本率':0.375,
  }
  const labels=overdueLabels({overdue:['MOB1'],dpds:[15,30]})
  const columns=reportColumns([row],name=>displayReportLabel(name,labels))
  assert.deepEqual(columns.map(c=>c.label),['分箱详情','MOB1 > 15','MOB1 > 30'])
  assert.deepEqual(columns.map(c=>c.children.map(child=>child.label)),[
    ['分箱标签','样本总数'],['好样本数','坏样本率'],['好样本数','坏样本率'],
  ])
  assert.deepEqual(columns.flatMap(c=>c.children.map(child=>child.key)),Object.keys(row))
  assert.deepEqual(columns.slice(1).map(c=>row[c.children[1].key]),[0.541667,0.375])
})

test('标签自带分隔符或显示名相同时，样本数仍归属各自口径',()=>{
  const row={'分箱详情 / 分箱标签':'缺失','首笔 / 15天 / 样本总数':20,'续借 / 15天 / 样本总数':30}
  const columns=reportColumns([row],name=>name.includes(' / ')?'15天':name)
  assert.deepEqual(columns.map(c=>c.key),['分箱详情','首笔 / 15天','续借 / 15天'])
  assert.deepEqual(columns.map(c=>c.label),['分箱详情','15天','15天'])
  assert.deepEqual(columns.map(c=>c.children[0].label),['分箱标签','样本总数','样本总数'])
})

test('单标签和长表保留分箱信息、行标签和指标，空表无列',()=>{
  assert.deepEqual(reportColumns([]),[])
  for(const extra of [{},{逾期标签:'MOB1_15+'}]){
    const row={指标名称:'age_year',...extra,分箱标签:'[25, 30)',样本总数:20,好样本数:19,样本占比:0.2,坏样本率:0.05}
    const [details,metrics]=reportColumns([row])
    assert.deepEqual(details.children.map(c=>c.key),['指标名称',...Object.keys(extra),'分箱标签','样本总数','样本占比'])
    assert.deepEqual(metrics.children.map(c=>c.key),['好样本数','坏样本率'])
  }
})

test('分箱指标按子列格式化，占比和坏率与规则表一致，保留微小 IV',()=>{
  assert.equal(featureBinValue('坏样本率',0.541667),'54.17%')
  assert.equal(featureBinValue('好样本占比',0.001541),'0.15%')
  assert.equal(featureBinValue('风险拒绝比',-.162),'-16.20%')
  assert.equal(featureBinValue('累计风险拒绝比',1.25),'125.00%')
  assert.equal(featureBinValue('累积风险拒绝比',null),'—')
  assert.equal(featureBinValue('分档IV值',0.000045),'0.000045')
  assert.equal(featureBinValue('LIFT值',2.003),'2.0030')
  assert.equal(featureBinValue('分档KS值',null),'—')
  assert.equal(featureBinValue('分箱标签','[6, 773)'),'[6, 773)')
})
