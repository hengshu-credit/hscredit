import test from 'node:test'
import assert from 'node:assert/strict'
import {dictionaryCode} from '../src/flow-target-code.js'
import {labelFields} from '../src/flow-graph.js'

test('历史标签字典复制为原生 Python，保留顺序、缺失值和字面量',()=>{
  const config={target:{原值:{field:'旧标'},条件:{field:'状态',operator:'==',value:'坏'},向量:[true,false,null]},target_order:['条件','原值','向量']}
  assert.equal(dictionaryCode(config),'{\n    "条件": lambda df: (df["状态"] == "坏").astype(float).where(df["状态"].notna()),\n    "原值": lambda df: df["旧标"],\n    "向量": [True, False, None],\n}')
  const code='{\n  "七天": lambda df: df["MOB6"] > 7,\n}'
  assert.equal(dictionaryCode({label_mode:'python',target_code:code}),code)
})
test('下游字段提示识别主标签和动态方法的输入范围',()=>{
  const p={label_mode:'python',target_order:['首逾','七天'],primary_index:1,inferred_sources:['MOB6'],opaque_sources:true}
  const cols=['MOB6','原标','特征'].map(name=>({name}))
  assert.equal(labelFields(p,cols).find(c=>c.name==='特征').labelSource,true)
  const result=labelFields({...p,source_fields:['原标']},cols)
  assert.equal(result.find(c=>c.name==='七天').primaryLabel,true)
  assert.ok(!result.find(c=>c.name==='特征').labelSource)
})