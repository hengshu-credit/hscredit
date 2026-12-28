import test from 'node:test'
import assert from 'node:assert/strict'
import {effectScope,nextTick,ref} from 'vue'
import {dataKey,dataReference,useAssistantData} from '../src/assistant-data.js'

test('分析工具不自动选取首个数据集，切换业务数据、更新版本或移除数据不会改用其他快照',async t=>{
  const scope=effectScope(),rows=ref([])
  t.after(()=>scope.stop())
  const {selection,dataset}=scope.run(()=>useAssistantData(()=>rows.value))
  const a={id:'A',name:'甲'},b={id:'B',revision:3,name:'乙'}
  rows.value=[a,b]
  assert.equal(dataset.value,undefined)
  selection.value=dataKey(b)
  rows.value=[{...b,name:'乙改名'},a]
  assert.equal(dataset.value.name,'乙改名')
  rows.value[0].revision++
  await nextTick()
  assert.equal(dataset.value,undefined)
  assert.equal(selection.value,'')
  rows.value=[a,b]
  assert.equal(dataset.value,undefined)
  selection.value=dataKey(a)
  assert.equal(dataset.value.id,a.id)
  rows.value=[b]
  await nextTick()
  assert.equal(selection.value,'')
})

test('原生草稿只收到指定版本的临时引用，引用失败时不会退回真实编号',async()=>{
  const row={id:'a'.repeat(32),name:'客户信息',kind:'graph',revision:2,columns:[{name:'敏感字段'}]}
  const reference='b'.repeat(32)
  const quote=await dataReference(row,async(path,options)=>{
    assert.equal(path,'/assistant/reference')
    assert.equal(options.method,'POST')
    assert.deepEqual(JSON.parse(options.body),{dataset_id:row.id,revision:2})
    return {reference}
  })
  assert.equal(quote,'图数据 · 版本 2\n【数据引用：'+reference+'】')
  await assert.rejects(dataReference(row,async()=>({reference:'非法内容'})),/引用无效/)
})
