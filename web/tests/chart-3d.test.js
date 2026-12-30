import assert from 'node:assert/strict'
import test from 'node:test'
import {format} from 'echarts'
import {jointAxes,pointText} from '../src/chart-3d.js'

test('同前缀的长字段使用可区分的三维轴标识，完整字段名、别名和单位保留在图外',()=>{
  const prefix='SEON.email_details.account_aggregates.registered_accounts.'
  const axes=jointAxes([
    {name:prefix+'social',kind:'numeric'},
    {name:prefix+'business',kind:'numeric'},
    {name:'备注',kind:'text',unit:'字符数'},
  ],name=>name==='备注'?'备注（客户说明）':name)
  assert.deepEqual(axes.map(a=>a.option.name),['X','Y','Z'])
  assert.deepEqual(axes.map(a=>a.title),[prefix+'social',prefix+'business','备注（客户说明）（字符数）'])
})

test('三维类别刻度限制纹理宽度，悬浮提示还原原始类别、UTC 日期与小数',()=>{
  const category='商品类别'.repeat(15)+'\n末尾'
  const axes=jointAxes([
    {name:'商品',kind:'category',categories:['其他',category]},
    {name:'日期',kind:'date'},
    {name:'金额',kind:'numeric'},
  ],name=>name)
  const tick=axes[0].option.axisLabel.formatter
  assert.equal(tick('其他'),'其他')
  assert.ok(format.getTextRect(tick(category),'12px sans-serif').width<128)
  assert.doesNotMatch(tick(category),/\n/)
  assert.deepEqual(axes[0].option.data,['其他',category])
  assert.equal(axes[1].option.axisLabel.formatter(86400000),'1970-01-02')
  const tip=pointText(axes,{seriesName:'样本组',value:[1,86400000,1e-7]})
  for(const label of ['样本组',category,'1970-01-02','0.0000001'])assert.ok(tip.includes(label),label)
})

test('共用起点的 X 和 Z 刻度错开，缩小图表后减少刻度且保留各轴的原始取值',()=>{
  const axes=[{name:'评分'},{name:'商品',categories:['甲','乙','丙','丁','戊','己']},{name:'金额'}]
  const regular=jointAxes(axes,name=>name)
  const compact=jointAxes(axes,name=>name,true)
  for(const layout of [regular,compact]){
    assert.ok(layout[0].option.axisLabel.margin>layout[2].option.axisLabel.margin)
    assert.equal(layout[1].valueLabel(4),'戊')
  }
  assert.ok(compact[0].option.splitNumber<regular[0].option.splitNumber)
  assert.ok(compact[1].option.axisLabel.interval>regular[1].option.axisLabel.interval)
})

test('空样本的类别轴使用有效的刻度间隔',()=>{
  const [axis]=jointAxes([{name:'类别',categories:[]}],name=>name)
  assert.ok(axis.option.axisLabel.interval>=0)
})
