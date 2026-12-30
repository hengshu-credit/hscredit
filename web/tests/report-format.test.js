import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {hasQuantileValues,profileValue} from '../src/column-profile.js'
import {isFeatureSummary,isKsMetric,ksColumns,metricColor,metricFill,metricStyles} from '../src/report-format.js'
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

test('KS 固定标尺按数值着色，空值不着色，百分比检索保留精确原值',()=>{
  const ksStyle=value=>metricFill(metricColor('KS'),value)
  for(const value of [null,undefined,'',NaN,Infinity,'0.25'])assert.equal(ksStyle(value),undefined)
  for(const [value,intensity] of [[0,0],[0.123456,12.346],[0.7,70],[1,100]]){
    assert.ok(ksStyle(value).backgroundColor.includes(intensity+'%'))
    assert.equal(ksStyle(value).backgroundImage,undefined)
  }
  const col={key:'标签A / KS',label:'KS'}
  const data=[0.123451,0.123452].map(value=>({[col.key]:value}))
  const options=headerOptions(data,[col],[],col,(v,c)=>profileValue(c.label,v))
  assert.deepEqual(searchOptions(options,'12.35%').map(item=>item.value),[0.123451,0.123452])
})

test('比率按指标使用品牌色卡，分位值、历史分位列与非比例列不着色',()=>{
  const svg=readFileSync(new URL('../../docs/assets/brand/hscredit-color-card.svg',import.meta.url),'utf8')
  const palette=new Set([...svg.matchAll(/data-swatch="(#[\dA-F]{6})"/g)].map(match=>match[1]))
  const names=['KS','缺失率','零值率','负值率','重复率','众数占比','坏样本率','25%','覆盖率']
  const colors=names.map(name=>metricColor(name,true))
  assert.equal(new Set(colors).size,names.length)
  for(const color of colors)assert.ok(palette.has(color))
  assert.equal(metricColor('分档KS值'),'#E52DD0')
  assert.equal(metricColor('坏样本率（%）'),'#F76E6C')
  assert.equal(metricColor('缺失率'),'#EC2D59')
  for(const label of ['0.5%','25%','100%']){
    assert.equal(metricColor(label,true),'#BADC58')
    assert.equal(metricColor(label,false),undefined)
  }
  for(const label of ['Q25','Q0.5','IV','PSI','AUC','样本数','tasks','字典 / 备注','通过率变化'])assert.equal(metricColor(label,true),undefined)
})

test('整列取界不受排序、筛选和合计影响，保留多级标签、百分数单位和横排统计项',()=>{
  const columns=[{key:'分箱标签',label:'分箱标签'},{key:'KS',children:[{key:'train',label:'训练'}]},
    {key:'分布详情',children:[{key:'q',label:'Q25'},{key:'p',label:'25%'}]},{key:'标签 / 缺失率'},{key:'坏样本率（%）'}]
  const rows=[{train:.1,p:.2},{train:.2,p:.4,'标签 / 缺失率':.01,'坏样本率（%）':25,q:85},{train:.3,p:.6},{train:null,p:NaN},{分箱标签:'合计',train:1,p:1}]
  const style=metricStyles(columns,rows,{hasQuantiles:true})
  assert.deepEqual(style(rows[1],'train'),metricFill('#E52DD0',.5))
  assert.deepEqual(style(rows[1],'p'),metricFill('#BADC58',.5))
  assert.deepEqual(style(rows[1],'标签 / 缺失率'),metricFill('#EC2D59',.01))
  assert.deepEqual(style(rows[1],'坏样本率（%）'),metricFill('#F76E6C',.25))
  assert.equal(style(rows[1],'q'),undefined)
  for(const row of rows.slice(-2))for(const key of ['train','p'])assert.equal(style(row,key),undefined)
  assert.deepEqual(style({统计项:'KS',测试:.12},'测试'),metricFill('#E52DD0',.12))
  assert.deepEqual(style({指标:'逾期率',测试:.15},'测试'),metricFill('#F76E6C',.15))
  const fixed=metricStyles(columns,rows,{fixed:true,hasQuantiles:true})
  assert.deepEqual(fixed(rows[1],'p'),metricFill('#BADC58',.4))
})

test('同一摘要的分位占比共用色阶，分位值和旧格式百分号列不着色',()=>{
  const columns=['Q25','25%','50%','100%'].map(key=>({key}))
  const rows=[{Q25:22,'25%':.5,'50%':0,'100%':.5},{Q25:31,'25%':.25,'50%':.5,'100%':.25}]
  const style=metricStyles(columns,rows,{hasQuantiles:true})
  assert.deepEqual(style(rows[0],'25%'),style(rows[1],'50%'))
  assert.deepEqual(style(rows[1],'100%'),metricFill('#BADC58',.5))
  assert.equal(style(rows[0],'Q25'),undefined)
  assert.equal(metricStyles(columns.slice(1),rows)(rows[0],'25%'),undefined)
})
