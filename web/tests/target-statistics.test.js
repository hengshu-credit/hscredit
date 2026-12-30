import assert from 'node:assert/strict'
import test from 'node:test'
import {effectScope,nextTick,ref} from 'vue'
import {targetPreviewRequest,targetStatisticsRows,useTargetStatistics} from '../src/target-statistics.js'

const dataset={id:'sample',revision:3}
const overdue={purpose:'training',draft:{mode:'overdue'},primaryIndex:1,
  payload:{label_mode:'overdue',overdue:['MOB1'],dpds:[7,3],overdue_operator:'>',primary_index:1,del_grey:true,handle_missing_target:'positive'}}

test('预览仅请求有效的数据版本和标签，保留逾期比较符、灰样本及缺失设置',()=>{
  const req=targetPreviewRequest(dataset,overdue)
  assert.equal(req.path,'/datasets/sample/target-preview?revision=3')
  assert.deepEqual(JSON.parse(req.body),{label_mode:'overdue',overdue:['MOB1'],dpds:[7,3],overdue_operator:'>',del_grey:true,handle_missing_target:'positive'})
  assert.equal(overdue.payload.primary_index,1)
  assert.equal(targetPreviewRequest(dataset,{...overdue,draft:{mode:'none'}}),null)
  assert.equal(targetPreviewRequest(dataset,{...overdue,error:'请选择目标'}),null)
  assert.equal(targetPreviewRequest({flowFields:true},overdue),null)
})

test('现有标签预览将训练主标签放回列表，保留数值零、布尔值和各评估标签的取值',()=>{
  const config={purpose:'training',draft:{mode:'target'},primaryIndex:1,
    payload:{target:'乙',positive_label:0,evaluation_targets:['甲'],positive_labels:{甲:false}}}
  const req=targetPreviewRequest(dataset,config)
  assert.deepEqual(JSON.parse(req.body),{targets:['乙','甲'],positive_labels:{乙:0,甲:false}})
  const rows=targetStatisticsRows([{标签:'乙',有效样本:4,坏样本:0,好样本:4,剔除样本:1,坏样本率:0},{标签:'甲',有效样本:5,剔除样本:0}],config,true)
  assert.deepEqual(rows.map(row=>row.primary),[true,false])
  assert.equal(rows[0].总样本数,5)
  assert.equal(rows[0].坏样本率,0)
  assert.equal(rows[0].缺失样本数,undefined)
})

test('多口径按原定义顺序标记主标签，不将原始缺失和灰样本直接相加当成剔除数',()=>{
  const item={标签:'MOB1_3+',总样本数:100,有效样本数:84,缺失样本数:12,灰样本数:16,剔除样本数:16,好样本数:64,坏样本数:20,坏样本率:20/84}
  const preview=[{...item,标签:'MOB1_7+'},item]
  assert.deepEqual(targetStatisticsRows(preview,overdue,true)[1],{...item,primary:true})
  assert.ok(!targetStatisticsRows(preview,overdue,false).some(row=>row.primary))
  const dictionary={purpose:'training',draft:{mode:'dict'},primaryIndex:1,
    payload:{target:{甲:{field:'评分'},乙:{field:'评分',operator:'>',value:30}},target_order:['乙','甲'],primary_index:1}}
  const params=JSON.parse(targetPreviewRequest(dataset,dictionary).body)
  assert.deepEqual(params.target_order,['乙','甲'])
  assert.deepEqual(params.target,dictionary.payload.target)
  assert.deepEqual(targetStatisticsRows([{标签:'乙'},{标签:'甲'}],dictionary,true).map(row=>row.primary),[false,true])
})

test('自动刷新只采用最新响应，弹窗复用当前版本的统计，失败可重试，离开取消请求',async t=>{
  const scope=effectScope(),request=ref(null),calls=[],cache={}
  t.after(()=>scope.stop())
  const api=(path,options)=>new Promise((resolve,reject)=>calls.push({path,...options,resolve,reject}))
  const mount=()=>scope.run(()=>useTargetStatistics(()=>request.value,api,cache,0))
  const tick=async()=>{await nextTick();await new Promise(resolve=>setTimeout(resolve,10))}
  const state=mount()
  request.value=targetPreviewRequest(dataset,overdue)
  await tick()
  assert.equal(calls.length,1)
  request.value=targetPreviewRequest({...dataset,revision:4},overdue)
  await tick()
  assert.equal(calls.length,2)
  assert.ok(calls[0].signal.aborted)
  const rows=[{标签:'MOB1_7+'}]
  calls[1].resolve(rows)
  calls[0].resolve([{标签:'旧版'}])
  await tick()
  assert.deepEqual(state.preview.value,rows)
  const dialog=mount()
  await tick()
  assert.deepEqual(dialog.preview.value,rows)
  assert.equal(calls.length,2)
  dialog.refresh()
  await tick()
  calls[2].reject(Error('预览失败'))
  await tick()
  assert.equal(dialog.error.value,'预览失败')
  dialog.refresh()
  await tick()
  assert.equal(dialog.error.value,'')
  scope.stop()
  assert.ok(calls[3].signal.aborted)
})
