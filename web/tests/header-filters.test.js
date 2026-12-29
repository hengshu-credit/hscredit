import test from 'node:test'
import assert from 'node:assert/strict'
import {headerOptions,searchOptions,sortHeaderRows} from '../src/header-filters.js'
import {filterRows,summaryFields} from '../src/table-filters.js'
import {profileValue} from '../src/column-profile.js'

const field={key:'字段',label:'字段'}
const group={key:'分组标签',label:'审批时间'}
const missing={key:'统计详情 / 缺失率',label:'缺失率'}
const ks1={key:'标签 A / KS',label:'KS'}
const ks2={key:'标签 B / KS',label:'KS'}
const columns=[field,group,{label:'统计详情',children:[missing]},{label:'标签 A',children:[ks1]},{label:'标签 B',children:[ks2]}]
const fields=summaryFields(columns)
const format=(value,col)=>col.key==='字段'&&value==='score'?'score（评分）':profileValue(col.label,value)
const rows=[
  {字段:'score',分组标签:'九月',[ks1.key]:0.5,[ks2.key]:0.7,[missing.key]:0.0245},
  {字段:'score',分组标签:'十月',[ks1.key]:0.5,[ks2.key]:0.3,[missing.key]:0},
  {字段:'score',分组标签:'合计',[ks1.key]:0.6,[ks2.key]:0.6,[missing.key]:0.0123},
  {字段:'其它',分组标签:'九月',[ks1.key]:0.2,[ks2.key]:0.7,[missing.key]:null},
]

test('分组、字段和同名二级指标联动过滤，当前列保留其他候选及已选项',()=>{
  const conditions=[{key:field.key,values:['score']},{key:group.key,values:['九月','十月']},{key:ks2.key,values:[0.7]}]
  assert.deepEqual(filterRows(rows,fields,conditions),[rows[0]])
  const options=column=>headerOptions(rows,fields,conditions,column,format)
  assert.deepEqual(options(ks1).map(x=>x.value),[0.5])
  assert.deepEqual(options(ks2).map(x=>x.value),[0.7,0.3])
  assert.deepEqual(options(group),[{value:'九月',label:'九月',count:1},{value:'十月',label:'十月',count:0}])
  assert.deepEqual(headerOptions(rows,fields,[],group,format).find(x=>x.value==='合计'),{value:'合计',label:'合计',count:1})
})

test('候选可检索字典名、原值与列格式化后的百分比，按未格式化的值筛选',()=>{
  const options=column=>headerOptions(rows,fields,[],column,format)
  assert.deepEqual(searchOptions(options(field),'评分'),[{value:'score',label:'score（评分）',count:3}])
  assert.deepEqual(searchOptions(options(field),'SCORE').map(x=>x.value),['score'])
  assert.deepEqual(searchOptions(options(missing),'2.45%').map(x=>x.value),[0.0245])
  assert.deepEqual(searchOptions(options(missing),'0.0245').map(x=>x.value),[0.0245])
})

test('空字符串、缺失、零以及同名文字互相独立',()=>{
  const data=[null,undefined,'',0,'0','空字符串','缺失值'].map(v=>({字段:v}))
  const options=headerOptions(data,fields,[],field,format)
  assert.deepEqual(options.map(x=>x.value),[null,'',0,'0','空字符串','缺失值'])
  assert.deepEqual(options.slice(0,2),[{value:null,label:'缺失值',count:2},{value:'',label:'空字符串',count:1}])
  assert.deepEqual(options.slice(-2).map(x=>x.label),['「空字符串」','「缺失值」'])
  assert.deepEqual(filterRows(data,fields,[{key:field.key,values:[null,0]}]),[data[0],data[1],data[3]])
})

test('跨页筛选并按数值排序，末组和空值可查，取消排序保留原顺序',()=>{
  const data=Array.from({length:51200},(_,i)=>({分组标签:String(Math.floor(i/100)),样本数:i%100}))
  const list=headerOptions(data,fields,[],group,format)
  assert.equal(list.length,512)
  assert.equal(list[511].count,100)
  const subset=filterRows(data,fields,[{key:group.key,values:['511']}])
  const descending=sortHeaderRows(subset,{prop:'样本数',order:'descending'})
  assert.deepEqual(descending.slice(0,3).map(row=>row['样本数']),[99,98,97])
  assert.equal(subset[0]['样本数'],0)
  assert.equal(sortHeaderRows(subset,null),subset)
  assert.equal(sortHeaderRows(rows,{prop:missing.key,order:'ascending'}).at(-1),rows[3])
})
