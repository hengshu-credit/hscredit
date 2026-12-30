import test from 'node:test'
import assert from 'node:assert/strict'
import {binValue,gridRows,jointDistribution,mergedBins,pairMatrix,pairViews} from '../src/pair-binning.js'

test('二维分箱默认展示六图，切换单图保留对应网格、合并轮廓和独立色阶',()=>{
  const rows=gridRows([
    {分箱:0,二维分箱:0,特征1分箱:0,特征2分箱:0,样本总数:100,坏样本率:.25,样本占比:1,LIFT值:1,坏账改善:0,风险拒绝比:-1.2},
    {分箱:1,二维分箱:0,特征1分箱:0,特征2分箱:-1,样本总数:0,坏样本率:0,样本占比:0,LIFT值:0},
    {分箱:-2,二维分箱:-2,特征1分箱:-2,特征2分箱:-2,样本总数:200},
  ])
  const all=pairViews(rows)
  assert.equal(all.active,'全部')
  assert.deepEqual(all.charts.map(c=>c.key),['坏样本率','样本占比','样本总数','LIFT值','坏账改善','风险拒绝比'])
  assert.deepEqual(all.charts.map(c=>c.bound),[.25,1,100,1,0,1.2])
  for(const chart of all.charts){
    assert.deepEqual(pairViews(rows,chart.key).charts,[chart])
    assert.equal(chart.matrix[0][0].edges.right,false)
    assert.equal(chart.matrix[0][1].value,null)
  }
  assert.deepEqual(pairViews(rows,'全部'),all)
})

test('旧版二维结果只展示可用指标，失效的单图选择回到全部',()=>{
  const rows=[{分箱:0,二维分箱:0,特征1分箱:0,特征2分箱:0,样本总数:10,坏样本率:0,风险拒绝比:null}]
  const view=pairViews(rows,'风险拒绝比')
  assert.equal(view.active,'全部')
  assert.deepEqual(view.metrics,['坏样本率','样本总数'])
  assert.equal(view.charts.length,2)
})

test('二维矩阵按箱号排轴，缺失放在最后，L 型区域只描外轮廓',()=>{
  const cells=[]
  for(const [i,x] of [0,1,-1].entries())for(const [j,y] of [0,1,-1].entries()){
    const count=i===2&&j===2?0:10
    cells.push({分箱:i*3+j,二维分箱:[[0,0,2],[0,1,2],[3,3,-3]][i][j],
      特征1分箱:x,特征1标签:i===2?'缺失值':'近似值',特征2分箱:y,特征2标签:String(y),
      样本总数:count,好样本数:count-i*(count>0),坏样本数:i*(count>0),坏样本率:count?i/10:0})
  }
  const detail=gridRows(cells.toReversed())
  const {x,y,matrix}=pairMatrix(detail,'坏样本率')
  assert.deepEqual(x.map(c=>c.id),[0,1,-1])
  assert.deepEqual(y.map(c=>c.id),[0,1,-1])
  assert.equal(matrix[0][0].value,0)
  assert.equal(matrix[2][2].value,null)
  assert.deepEqual(matrix[0][0].edges,{top:true,bottom:false,left:true,right:false})
  assert.equal(matrix[1][0].edges.right,true)
  assert.equal(matrix[0][1].edges.bottom,true)
  assert.equal(matrix.flat().filter(c=>c.first).length,4)
  assert.equal(binValue('二维分箱',-3),'未分配')
  assert.equal(binValue('坏样本率',null),'—')
  assert.equal(mergedBins(detail).length,4)
})

test('任一轴特殊值单列统计，不虚构额外行列',()=>{
  const rows=[{分箱:0,二维分箱:0,特征1分箱:0,特征2分箱:0,样本总数:4,好样本数:3,坏样本数:1},
    {分箱:-2,二维分箱:-2,特征1分箱:-2,特征2分箱:-2,样本总数:1,好样本数:0,坏样本数:1}]
  assert.deepEqual(mergedBins(rows).map(r=>r.样本占比),[.8,.2])
  assert.equal(pairMatrix(rows,'样本总数').matrix.flat().length,1)
})

test('联合分布沿用二维分箱的行列和逐格样本数，保留缺失轴且不重复特殊值',()=>{
  const rows=[
    {分箱:0,特征1分箱:0,特征1标签:'低',特征2分箱:0,特征2标签:'甲',样本总数:2},
    {分箱:1,特征1分箱:0,特征1标签:'低',特征2分箱:1,特征2标签:'乙',样本总数:3},
    {分箱:2,特征1分箱:-1,特征1标签:'缺失值',特征2分箱:0,特征2标签:'甲',样本总数:4},
    {分箱:3,特征1分箱:-1,特征1标签:'缺失值',特征2分箱:1,特征2标签:'乙',样本总数:0},
    {分箱:-2,特征1分箱:-2,特征2分箱:-2,样本总数:5},
  ]
  const chart=jointDistribution(rows.toReversed())
  assert.deepEqual(chart.xAxis.data,['甲','乙'])
  assert.deepEqual(chart.series.map(s=>s.data),[[2,3],[4,0]])
  assert.equal(chart.series[1].name,'-1 · 缺失值')
  assert.equal(chart.series[0].stack,chart.series[1].stack)
})
