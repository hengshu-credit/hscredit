import test from 'node:test'
import assert from 'node:assert/strict'
import {fieldAliases,displayField,displayCondition,filterColumns,reportBinding,isFieldReference,overdueLabels,displayReportLabel} from '../src/field-labels.js'
import {fieldNameIndex,matchFieldNames,suggestedFieldNames} from '../src/field-selection.js'
import {flowDatasetForNode} from '../src/flow-schema.js'
import {pythonSuggestions} from '../src/python-suggestions.js'
import {expressionSuggestions} from '../src/expression-suggestions.js'

test('逾期统计、目标、规则和历史报告共用同一个标签，保留原始标识和无关文本',()=>{
  const labels=overdueLabels({label_mode:'overdue',overdue:['MOB1','MOB3'],dpds:[7,30]})
  for(const key of ['MOB1@7','MOB1_7+','MOB1 7+','MOB1>7','MOB1 > 7']){
    assert.equal(displayReportLabel(key,labels),'MOB1 > 7')
  }
  assert.equal(displayReportLabel('跨样本指标 / 验证 / MOB3_30+',labels),'跨样本指标 / 验证 / MOB3 > 30')
  assert.equal(displayReportLabel('MOB1_7+、MOB3_7+',labels),'MOB1 > 7、MOB3 > 7')
  assert.equal(displayReportLabel('树图标签：MOB1_7+。按有效样本计算。',labels),'树图标签：MOB1 > 7。按有效样本计算。')
  assert.equal(displayReportLabel("('MOB1@7', 'IV')",labels),'MOB1 > 7 / IV')
  for(const name of ['MOB1','MOB10@7','MOB1@77','用户MOB1_7+','MOB1_7+备注',null,7]){
    assert.equal(displayReportLabel(name,labels),name)
  }
  assert.equal(overdueLabels({label_mode:'target',target:{'MOB1_7+':{}},overdue:['MOB1'],dpds:[7]}).size,0)
})

test('按实际运算符、字段和阈值显示口径，保留别名，避免不同条件互相覆盖',()=>{
  for(const operator of ['>=','<','<=']){
    const labels=overdueLabels({tag:'期数_1',operator,dpd:[0,7.5,0.00001]},new Map([['期数_1','首期']]))
    assert.equal(labels.get('期数_1'+operator+'7.5'),'期数_1（首期） '+operator+' 7.5')
    assert.equal(labels.get('期数_1'+operator+'0'),'期数_1（首期） '+operator+' 0')
    assert.equal(labels.get('期数_1'+operator+'1e-05'),'期数_1（首期） '+operator+' 0.00001')
    assert.equal(labels.has('期数_1@7.5'),false)
  }
  const labels=overdueLabels({flow_graph:{nodes:[{params:{label_mode:'overdue',overdue:['MOB3'],dpds:[7]}}]}})
  assert.equal(labels.get('MOB3_7+'),'MOB3 > 7')
})

const source={
  id:'train',revision:1,
  columns:[{name:'age_year'},{name:'loan_amt'},{name:'city'},{name:'MOB1'}],
  dictionary:[{field:'age_year',name:'授信年龄'},{field:'loan_amt',name:'审批额度'},{field:'MOB1',name:'首期逾期'}],
}
const aliases=fieldAliases(source)

test('只为已映射字段显示中文名，字段名、中文名及片段可定位同一列',()=>{
  assert.equal(displayField('age_year',aliases),'age_year（授信年龄）')
  assert.equal(displayField('city',aliases),'city')
  assert.equal(displayField('city',new Map([['city','city']])),'city')
  assert.equal(displayCondition('MOB1 > 7 天',aliases),'MOB1（首期逾期） > 7 天')
  assert.equal(displayCondition('city = 1',aliases),'city = 1')
  for(const query of ['AGE_', ' 年龄 ','age_year（授信年龄）'])assert.deepEqual(filterColumns(source.columns,query,aliases),[source.columns[0]])
  assert.equal(isFieldReference('特征名'),true)
  assert.equal(isFieldReference('分箱标签'),false)
  assert.equal(isFieldReference('样本量'),false)
})

test('手工粘贴、同名候选和限选只返回当前范围内的原始字段，重名不猜测',()=>{
  const index=fieldNameIndex(['city','age_year','loan_amt'],aliases)
  assert.deepEqual(suggestedFieldNames('额度',index),['loan_amt'])
  assert.deepEqual(suggestedFieldNames('逾期',index),[])
  assert.deepEqual(matchFieldNames('授信年龄，CITY\n审批额度，age_year（授信年龄）',index).matched,['age_year','city','loan_amt'])
  const conflict=fieldNameIndex(['A','B','姓名'],new Map([['A','评级'],['B','评级'],['姓名','真实姓名']]))
  assert.deepEqual(matchFieldNames('评级',conflict),{matched:[],unknown:[],ambiguous:['评级']})
  assert.deepEqual(suggestedFieldNames('评级',conflict),['A','B'])
  assert.deepEqual(matchFieldNames('姓名',fieldNameIndex(['A','姓名'],new Map([['A','姓名']]))).matched,['姓名'])
  assert.deepEqual(matchFieldNames('金额，含税',fieldNameIndex(['x'],new Map([['x','金额，含税']]))).matched,['x'])
})

test('关联两侧同名字段保留各自的字典，后缀、衍生列和实际端口列不串用提示数据',()=>{
  const catalog={src:{data_source:true},merge_frames:{},derive_feature:{},field_set:{}}
  const a={id:'a',op:'src',params:{dataset_id:'train',revision:1}}
  const b={id:'b',op:'src',params:{dataset_id:'test',revision:2}}
  const join={id:'join',op:'merge_frames',params:{on:['city']}}
  const derive={id:'derive',op:'derive_feature',params:{field_name:'new_field'}}
  const next={id:'next',op:'field_set',params:{}}
  const graph={version:2,nodes:[a,b,join,derive,next],edges:[
    {source:'a',target:'join',target_port:'left'},{source:'b',target:'join',target_port:'right'},
    {source:'join',target:'derive'},{source:'derive',target:'next'}
  ]}
  const right={...source,id:'test',revision:2,dictionary:[{field:'age_year',name:'申请年龄'}]}
  const ctx={catalog,graph,hint:{columns:[{name:'city'}],dictionary:[{field:'city',name:'不应出现'}]},
    snapshots:new Map([['train/1',source],['test/2',right]]),
    portColumns:new Map([['["join","out"]',[{name:'age_year_x',kind:'numeric'},{name:'age_year_y'},{name:'loan_amt_y'},{name:'city'}]]])}
  const side=flowDatasetForNode(join,ctx).joinInputs
  assert.equal(fieldAliases(null,side.left).get('age_year'),'授信年龄')
  assert.equal(fieldAliases(null,side.right).get('age_year'),'申请年龄')
  const result=flowDatasetForNode(next,ctx)
  assert.deepEqual([...fieldAliases(result)],[['age_year_x','授信年龄'],['age_year_y','申请年龄']])
  assert.ok(result.columns.some(c=>c.name==='new_field'))
  assert.equal(source.columns[0].dictionaryName,undefined)
})

test('任务报表按样本角色与提交版本绑定字典',()=>{
  const job={dataset_id:'train',dataset_revision:4,config:{test_dataset:{id:'test',revision:2},evaluation_datasets:[{id:'other',revision:3}]}}
  assert.deepEqual(reportBinding(job),{id:'train',revision:4})
  assert.equal(reportBinding(job,'测试集 · 样本'),job.config.test_dataset)
  assert.equal(reportBinding(job,'评估集1 · 样本'),job.config.evaluation_datasets[0])
  assert.equal(reportBinding(job,'评估集2 · 样本'),null)
})

test('表达式与 Python 字段提示能按中文检索，插入内容始终是原名',()=>{
  const fields=[{name:'age_year',dictionaryName:'授信年龄'}]
  const raw='df["年龄'
  const candidate=pythonSuggestions(raw,raw.length,{}, {fields}).items[0]
  assert.equal(candidate.detail,'授信年龄')
  assert.equal(candidate.insert,'age_year')
  const item=expressionSuggestions('年龄',2,{fields}).items[0]
  assert.match(item.filterText,/授信年龄/)
  assert.equal(item.insertText,'age_year')
})

