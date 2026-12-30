import assert from 'node:assert/strict'
import test from 'node:test'
import {nodeDistributions,nodeStatistics,nodeTableRows,statisticValue} from '../src/tree-statistics.js'

const metrics=['样本总数','样本占比','好样本数','坏样本数','坏样本率','LIFT值','坏账改善','风险拒绝比']
const resultRow=(id,good,bad)=>({
  节点编号:id,样本总数:good+bad,样本占比:0,好样本数:good,坏样本数:bad,
  坏样本率:bad/(good+bad)||0,LIFT值:0,坏账改善:0,风险拒绝比:null,
})
function sample(){
  // 模拟筛选后编号不连续、返回顺序不同，以及某个标签下缺失全部样本的分支。
  return {
    node_primary_label:'MOB1_7+',
    nodes:[{...resultRow(3,90,10),是否叶子:'是',是否调整:'否',指标含义:'评分 ≤ 500'},
      {...resultRow(8,10,10),是否叶子:'是',是否调整:'是',指标含义:'评分 > 500'}],
    amount_nodes:[resultRow(8,1200.75,0),resultRow(3,72.5,27.5)],
    node_labels:[{label:'MOB1_3+',nodes:[resultRow(8,4,12),resultRow(3,60,20)],
      amount_nodes:[resultRow(3,0,0),resultRow(8,100,300)]}],
  }
}

test('多标签按节点编号对齐两种口径，前四列独立，其余子列按标签分组',()=>{
  const data=sample(),stats=nodeStatistics(data,'',label=>label.replace(/_(\d+)\+/,' > $1'))
  assert.deepEqual(stats.labels,['MOB1 > 7','MOB1 > 3'])
  assert.deepEqual(stats.panes.map(p=>p.label),['订单口径','金额口径'])
  const keys=new Set()
  for(const pane of stats.panes){
    const columns=pane.columns
    assert.deepEqual(columns.slice(0,4).map(c=>c.label),['节点编号','是否叶子','是否调整','节点条件'])
    assert.deepEqual(columns.slice(4).map(c=>c.label),stats.labels)
    for(const group of columns.slice(4)){
      assert.deepEqual(group.children.map(c=>c.label),metrics)
      for(const child of group.children)keys.add(child.key)
    }
  }
  assert.equal(keys.size,32)
  const [orders,amounts]=stats.panes
  assert.deepEqual(orders.columns[4].children.map(c=>c.minWidth),amounts.columns[4].children.map(c=>c.minWidth))
  assert.equal(stats.rows[0][orders.columns[4].children[0].key],100)
  assert.equal(stats.rows[1][amounts.columns[4].children[0].key],1200.75)
  assert.equal(stats.rows[1][orders.columns[5].children[3].key],12)
  assert.equal(stats.rows[0][amounts.columns[5].children[0].key],0)
  assert.deepEqual(data,sample())
})

test('图表切换标签时按相同节点顺序展示实际金额和订单，金额为零时断开坏率曲线',()=>{
  const stats=nodeStatistics(sample())
  const [order,amount]=nodeDistributions(stats,0,'multiway').map(p=>p.chart)
  assert.deepEqual(order.xAxis.data,['节点 3','节点 8'])
  assert.deepEqual(amount.xAxis.data,order.xAxis.data)
  assert.deepEqual(order.series.map(s=>s.data),[[90,10],[10,10],[10,50]])
  assert.deepEqual(amount.series.map(s=>s.data),[[72.5,1200.75],[27.5,0],[27.5,0]])
  assert.equal(amount.yAxis[1].max,order.yAxis[1].max)
  assert.equal(amount.series[0].tooltip.valueFormatter(1200.75),'1,200.75')
  assert.equal(order.series[0].tooltip.valueFormatter(1200),'1,200')
  const secondary=nodeDistributions(stats,1,'binary')
  assert.deepEqual(secondary[0].chart.series[2].data,[25,75])
  assert.deepEqual(secondary[1].chart.series[2].data,[null,75])
  assert.equal(secondary[1].chart.series[2].tooltip.valueFormatter(null),'—')
})

test('两表共享当前排序和搜索，重名标签不覆盖，不用格式化后的字符串排序',()=>{
  const stats=nodeStatistics(sample(),'',()=> '同名标签 / >7.5')
  const [orders,amounts]=stats.panes
  const ids=(prop,order)=>nodeTableRows(stats,stats.panes,'',{prop,order}).map(row=>row.节点编号)
  assert.deepEqual(ids(orders.columns[4].children[0].key,'ascending'),[8,3])
  assert.deepEqual(ids(amounts.columns[4].children[0].key,'ascending'),[3,8])
  assert.deepEqual(ids(amounts.columns[5].children[3].key,'descending'),[8,3])
  assert.deepEqual(nodeTableRows(stats,stats.panes,'1,200.75',null),[stats.rows[1]])
  assert.deepEqual(nodeTableRows(stats,stats.panes,'评分 ≤',null),[stats.rows[0]])
  assert.deepEqual(nodeTableRows(stats,[orders],'1,200.75',null),[])
  assert.deepEqual(stats.rows.map(row=>row.节点编号),[3,8])
})

test('风险拒绝比各标签都显示百分数，搜索匹配显示值，排序保留原始精度',()=>{
  const data=sample()
  data.nodes[0].风险拒绝比=-.5680583
  data.node_labels[0].amount_nodes[0].风险拒绝比=.123442
  data.node_labels[0].amount_nodes[1].风险拒绝比=.123441
  const stats=nodeStatistics(data)
  const [order,amount]=stats.panes
  const metric=amount.columns[5].children.at(-1)
  assert.equal(order.format(metric.label,stats.rows[0][order.columns[4].children.at(-1).key]),'-56.81%')
  assert.deepEqual(stats.rows.map(row=>amount.format(metric.label,row[metric.key])),['12.34%','12.34%'])
  assert.deepEqual(nodeTableRows(stats,stats.panes,'-56.81%',null).map(row=>row.节点编号),[3])
  assert.deepEqual(nodeTableRows(stats,stats.panes,'',{prop:metric.key,order:'ascending'}).map(row=>row.节点编号),[8,3])
})

test('单目标使用平铺表头，未传金额只输出订单，百分比、比值和空值保持原口径',()=>{
  const {nodes}=sample()
  const stats=nodeStatistics({nodes},'主标签')
  assert.equal(stats.panes.length,1)
  assert.deepEqual(stats.panes[0].columns.slice(4).map(col=>col.label),metrics)
  assert.equal(statisticValue('坏账改善',-.125),'-12.50%')
  assert.equal(statisticValue('风险拒绝比',null),'—')
  assert.equal(statisticValue('风险拒绝比',-.162),'-16.20%')
  assert.equal(statisticValue('风险拒绝比',1.234567,true),'123.46%')
  assert.equal(statisticValue('风险拒绝比',0,true),'0.00%')
  assert.equal(statisticValue('LIFT值',1.25,true),'1.2500')
  assert.equal(statisticValue('样本总数',125000,true),'125,000.00')
  assert.equal(statisticValue('节点编号',1024),'1024')
  assert.equal(statisticValue('样本占比',.321),'32.10%')
})
