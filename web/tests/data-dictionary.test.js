import test from 'node:test'
import assert from 'node:assert/strict'
import {dictionaryRows,dictionaryEntries,mappingState,checkMapping,dictionaryExport} from '../src/data-dictionary.js'

function sample(){
  return dictionaryRows({
    columns:[{name:'loan_amt',kind:'numeric',dtype:'float64'},{name:'province',kind:'category',dtype:'object'},{name:'授信时间',kind:'date'}],
    dictionary:[{field:'loan_amt',name:'审批额度',description:'授信时审批的额度',unit:'元'}],
  })
}

test('只有配置了中文名称的字段写入字典，空白行和原始字段保留',()=>{
  const rows=sample()
  assert.deepEqual(rows.map(row=>row.name),['审批额度','',''])
  assert.equal(rows[2].type,'日期时间')
  assert.deepEqual(dictionaryEntries(rows),[{field:'loan_amt',name:'审批额度',description:'授信时审批的额度',unit:'元'}])
})

test('导出字典包含未保存和未填写名称的草稿，模板只请求当前版本的原始字段',()=>{
  const rows=sample()
  rows[0].name='最新额度'
  rows[1].description='=1+1'
  assert.deepEqual(dictionaryExport(rows,3),{revision:3,entries:[
    {field:'loan_amt',name:'最新额度',description:'授信时审批的额度',unit:'元'},
    {field:'province',name:'',description:'=1+1',unit:''},
  ]})
  assert.deepEqual(dictionaryExport(rows,3,true),{revision:3,template:true})
  assert.deepEqual(dictionaryExport(rows.slice(2),3),{revision:3,entries:[]})
})

test('按列名识别来源，仅补空缺不会覆盖旧值，更新时保留未提供的说明',()=>{
  const items=sample()
  const table=mappingState({headers:['cn_name','field_name','单位'],rows:[['授信额度','loan_amt',''],['户籍省份','province','代码'],['未知','other','']]},'字典')
  assert.deepEqual(table.columns,[1,0,-1,2])
  assert.deepEqual(checkMapping(table,items).rows.map(r=>r.status),['保留原值','新增','未匹配'])
  table.replace=true
  table.overrides[2]='授信时间'
  const preview=checkMapping(table,items)
  assert.deepEqual(preview.rows.map(r=>r.status),['更新','新增','新增'])
  assert.equal(items[0].name,'审批额度')
  assert.deepEqual(preview.rows[0].patch,{name:'授信额度',unit:'元',description:'授信时审批的额度'})
})

test('重复行及手工改列造成的冲突不能覆盖，跳过一项后可继续',()=>{
  const table=mappingState({headers:['原字段名','中文名称'],rows:[['province','省份'],['province','省'],['授信时间',''],['loan_amt','新'.repeat(121)]]})
  assert.deepEqual(checkMapping(table,sample()).rows.map(r=>r.status),['重复','重复','空白行','内容过长'])
  table.skip=[0]
  assert.equal(checkMapping(table,sample()).rows[1].ready,true)
  table.columns[1]=0
  assert.match(checkMapping(table,sample()).error,/重复/)
  table.columns[1]=-1
  assert.match(checkMapping(table,sample()).error,/请选择/)
})

