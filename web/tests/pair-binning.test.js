import test from 'node:test'
import assert from 'node:assert/strict'
import {binValue,gridRows,jointDistribution,mergedBins,pairMatrix} from '../src/pair-binning.js'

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
