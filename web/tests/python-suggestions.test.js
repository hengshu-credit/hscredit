import test from 'node:test'
import assert from 'node:assert/strict'
import {pythonSuggestions} from '../src/python-suggestions.js'

const api={flow:{field_set:{signature:'(data, *, mode, fields)',params:['data','mode','fields'],callable:true},derive_feature:{params:['frame','expression'],callable:true}},
  DataFrame:{head:{params:['n'],callable:true}},Series:{gt:{params:['other'],callable:true}}}
const context={fields:[{name:'参考字段'}],frames:{n1:['金额','金额档']}}
const result=(code,offset=code.length)=>pythonSuggestions(code,offset,api,context)
const items=code=>result(code)?.items||[]

test('Python 成员、别名与多行函数关键字参数自动补全',()=>{
  assert.deepEqual(items('flow.fi').map(i=>i.label),['field_set'])
  assert.deepEqual(items('from hscredit.web import flow_operators as ops\nops.de').map(i=>i.label),['derive_feature'])
  const call='flow.field_set(\n    data=n1,\n    mode="keep",\n    fi'
  assert.equal(items(call)[0].insert,'fields=')
  assert.ok(!items('flow.field_set(data=n1, ').some(i=>i.insert==='data='))
  assert.equal(items('n1.head')[0].kind,'Method')
  assert.equal(items('n1["金额"].g')[0].label,'gt')
})
test('字段补全按变量或当前数据集取值，保留成对的引号',()=>{
  const code='n1["金额档"]'
  const value=result(code,code.indexOf('额'))
  assert.deepEqual(value.items.map(i=>i.label),['金额','金额档'])
  assert.equal(code.slice(0,value.start)+value.items[0].insert+code.slice(value.end),'n1["金额"]')
  assert.equal(items('df["参')[0].label,'参考字段')
  assert.equal(items('flow.field_set(data=n1, fields=["金')[0].label,'金额')
})
test('注释、无关字符串及未知对象不弹出流程方法',()=>{
  for(const code of ['# flow.fi','x = "flow.fi','unknown.fi','d = {"fi'])assert.deepEqual(items(code),[])
  assert.equal(items('def calculate(x):\n    return x\ncal')[0].label,'calculate')
})

test('导入语句给出可用模块和 API 成员',()=>{
  assert.deepEqual(items('import pan').map(i=>i.label),['pandas'])
  assert.deepEqual(items('from hscredit.web import flow_o').map(i=>i.label),['flow_operators'])
  assert.deepEqual(items('from hscredit.web.flow_operators import field').map(i=>i.label),['field_set'])
})

test('原生类的导入、别名和构造参数使用后端真实签名',()=>{
  const native={...api,'hscredit.core.binning':{OptimalBinning:{params:['method','max_n_bins'],callable:true}}}
  const suggestions=source=>pythonSuggestions(source,source.length,native).items
  assert.equal(suggestions('from hscredit.core.binning import Opt')[0].label,'OptimalBinning')
  const source='from hscredit.core.binning import OptimalBinning as Binner\nsamples.then(Binner(method="tree", max'
  assert.equal(suggestions(source)[0].insert,'max_n_bins=')
})
