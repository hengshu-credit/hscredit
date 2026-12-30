import test from 'node:test'
import assert from 'node:assert/strict'
import {hasQuantileValues,profileValue} from '../src/column-profile.js'
import {isFeatureSummary,isKsMetric,ksColumns,ksStyle} from '../src/report-format.js'
import {reportColumns} from '../src/report-columns.js'
import {headerOptions,searchOptions} from '../src/header-filters.js'

test('特征摘要按指标格式化，分位数的百分号不改变值的单位',()=>{
  const keys=['特征名','字段类型','样本数','缺失率','IV','KS']
  assert.ok(isFeatureSummary(keys))
  assert.ok(isFeatureSummary(keys.map(k=>'统计详情 / '+k)))
  assert.equal(isFeatureSummary(['样本数','KS']),false)
  for(const [name,value,text] of [
    ['统计详情 / 字段类型','numerical','数值'],['样本数',12345,'12,345'],['零值率',0,'0.00%'],
    ['众数占比',0.123456,'12.35%'],['MOB1 / KS',0.321234,'32.12%'],['MOB1 / 趋势','peak','峰形'],
    ['IV',0.004567,'0.0046'],['AUC',1,'1.0000'],['PSI',null,'—'],['平均值',1234.56789,'1,234.5679'],
    ['25%',0.25,'0.2500'],['模型重要性',0.03,'0.0300'],['最小值','2026-01-01','2026-01-01'],
  ])assert.equal(profileValue(name,value),text)
})

test('新版摘要将 Q 列显示为分位值、百分号列显示为占比，历史摘要保留原数值',()=>{
  const current=hasQuantileValues(['分布详情 / Q0.5','分布详情 / 0.5%','分布详情 / 100%'])
  assert.equal(current,true)
  assert.equal(profileValue('分布详情 / Q0.5',2.34567,current),'2.3457')
  assert.equal(profileValue('分布详情 / 0.5%',0.0123,current),'1.23%')
  assert.equal(profileValue('100%',0.9877,current),'98.77%')
  assert.equal(profileValue('Q25','甲',true),'甲')
  assert.equal(profileValue('25%',0.25,hasQuantileValues(['25%','25%样本占比'])),'0.2500')
})

test('KS 识别覆盖分档、行形统计、带权重的指标及两种方向的多级表头',()=>{
  for(const metric of ['KS','分档KS值','KS（加权）','宏平均KS','标签 / KS'])assert.ok(isKsMetric(metric))
  for(const other of ['tasks','WLKS','KS分箱','KS曲线','预测值',null])assert.equal(isKsMetric(other),false)
  const model={模型名称:'模型一','KS / 训练':0.123,'KS / 验证':0.1,'AUC / 训练':0.7}
  assert.deepEqual([...ksColumns(reportColumns([model]))],['KS / 训练','KS / 验证'])
  assert.deepEqual([...ksColumns(Object.keys(model).map(key=>({key})))],['KS / 训练','KS / 验证'])
  const groups=['标签A','标签B','KS'].map(label=>({label,children:['KS','IV'].map(metric=>({key:label+' / '+metric,label:metric}))}))
  assert.deepEqual([...ksColumns(groups)],['标签A / KS','标签B / KS','KS / KS'])
})

test('KS 数据条不依赖本页极值，空值不画条，百分比检索保留精确原值',()=>{
  for(const value of [null,undefined,'',NaN,Infinity,'0.25'])assert.equal(ksStyle(value),undefined)
  for(const [value,width] of [[0,0],[0.123456,12.346],[0.7,70],[1,100]]){
    assert.ok(ksStyle(value).backgroundImage.includes(width+'%'))
  }
  const col={key:'标签A / KS',label:'KS'}
  const data=[0.123451,0.123452].map(value=>({[col.key]:value}))
  const options=headerOptions(data,[col],[],col,(v,c)=>profileValue(c.label,v))
  assert.deepEqual(searchOptions(options,'12.35%').map(item=>item.value),[0.123451,0.123452])
})
