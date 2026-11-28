import test from 'node:test'
import assert from 'node:assert/strict'
import {chosenFormat,crossCounts,distributionRows,fieldChart,fieldChoices,pairChart,pairChoices} from '../src/explore-formats.js'

test('切换目标后分布图与表格使用各区间的好坏样本数',()=>{
  const dist={feature:'金额',kind:'numeric',distribution:[{区间:'低',样本数:4,坏样本:1},{区间:'高',样本数:2,坏样本:2}],
    target_boxes:{好样本:[1,1,2,2,3],坏样本:[1,3,4,5,6]}}
  assert.deepEqual(fieldChart(dist,'bar').series.map(({name,data})=>[name,data]),[['好样本',[3,0]],['坏样本',[1,2]]])
  assert.deepEqual(distributionRows(dist).map(r=>r['坏样本率（%）']),[25,100])
  const box=fieldChart(dist,'box',{horizontal:true})
  assert.deepEqual(box.yAxis.data,['好样本','坏样本'])
  assert.deepEqual(box.series[0].data,Object.values(dist.target_boxes))
})

test('字段图形独立按类型选择，分布表和累计曲线采用相同全量频数',()=>{
  const dist={feature:'金额',kind:'numeric',distribution:[{区间:'低',样本数:1},{区间:'高',样本数:3}],five_number:[1,2,4,6,20]}
  assert.equal(chosenFormat(fieldChoices('category'),'box'),'rank')
  assert.equal(chosenFormat(fieldChoices('boolean'),undefined),'pie')
  assert.deepEqual(distributionRows(dist).map(r=>r['占比（%）']),[25,75])
  assert.deepEqual(fieldChart(dist,'cumulative').series[0].data,[25,100])
  assert.deepEqual(fieldChart(dist,'box').series[0].data,[[1,2,4,6,20]])
})

test('交叉图按类型推荐，频数表和热图按所选分组合并同一格',()=>{
  assert.equal(pairChoices(['date','numeric'])[0][0],'means')
  assert.equal(pairChoices(['numeric','numeric'])[0][0],'scatter')
  assert.equal(pairChoices(['category','boolean'])[0][0],'stack')
  const axes=[{name:'渠道',categories:['门店']},{name:'状态',categories:['是']}]
  const pair={indices:[0,1],order:[['门店'],['是']],density:[{x:'门店',y:'是',标签:'甲',样本数:2},{x:'门店',y:'是',标签:'乙',样本数:3}]}
  assert.deepEqual(crossCounts(pair,null),[{x:'门店',y:'是',count:5}])
  assert.deepEqual(pairChart(pair,axes,'density','乙').series[0].data,[[0,0,3]])
  assert.deepEqual(pairChart(pair,axes,'stack').series[0].data,[5])
})

test('历史直方图、累计曲线和分布表使用完整十进制区间，类别名称保留原文',()=>{
  const dist={kind:'numeric',distribution:[{区间:'9600 ~ 1.015e+04',样本数:5},{区间:'-2.5e-10 ~ 1e-8',样本数:2}]}
  const labels=['9600 ~ 10150','-0.00000000025 ~ 0.00000001']
  for(const format of ['bar','cumulative']){
    const option=fieldChart(dist,format)
    assert.deepEqual(option.xAxis.data,labels)
    assert.equal(option.xAxis.axisLabel.overflow,'truncate')
    const slider=option.dataZoom[1]
    assert.ok(option.grid.bottom-option.xAxis.axisLabel.margin-20>slider.bottom+slider.height)
  }
  assert.deepEqual(distributionRows(dist).map(row=>row.区间),labels)
  assert.equal(fieldChart({...dist,kind:'category'},'rank').yAxis.data[0],dist.distribution[0].区间)
})
