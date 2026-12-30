import test from 'node:test'
import assert from 'node:assert/strict'
import {effectScope,ref} from 'vue'
import {datasetTargetDefinition,useTargetConfig} from '../src/target-config.js'

const fields=[{name:'FPD',unique:2,values:[{value:0},{value:1}],kind:'numeric'},
  {name:'复贷',unique:2,values:[{value:'是'},{value:'否'}],kind:'category'},
  {name:'天数',unique:30,kind:'numeric'}]
const loan={id:'a',revision:1,columns:fields,default_target:'FPD'}
const overdue={label_mode:'overdue',overdue:['天数'],dpds:[7,3,0],primary_index:1,del_grey:true,overdue_operator:'>=',handle_missing_target:'negative'}
const labels={label_mode:'target',targets:['FPD','复贷'],positive_labels:{FPD:0,复贷:'否'},primary_index:1,handle_missing_target:'drop'}
const dictionary={label_mode:'target',target:{首期:{field:'FPD'},逾期:{field:'天数',operator:'>',value:0}},target_order:['逾期','首期'],primary_index:1,del_grey:true,handle_missing_target:'positive'}
function setup(t,dataset){
  const scope=effectScope()
  t.after(()=>scope.stop())
  const source=ref(dataset)
  return {source,page:purpose=>scope.run(()=>useTargetConfig(()=>source.value,purpose,{page:true}))}
}

test('订单标签、逾期口径和字典支持跨页面回填，保留字段顺序、零值及主标签',t=>{
  const {source,page}=setup(t,{...loan,target_definition:labels})
  const training=page('training'),explore=page('explore'),report=page('report')
  assert.deepEqual(datasetTargetDefinition(training),labels)
  assert.equal(training.payload.target,'复贷')
  assert.equal(training.payload.positive_label,'否')
  assert.deepEqual(training.payload.positive_labels,{FPD:0})
  assert.deepEqual(explore.payload.targets,labels.targets)
  assert.equal(report.payload.target,'FPD')
  assert.equal(training.error,'')
  source.value={...loan,target_definition:overdue}
  for(const config of [training,report,explore]){
    assert.equal(config.primary,'天数 >= 3')
    assert.deepEqual(config.payload.dpds,[7,3,0])
    assert.equal(config.payload.del_grey,true)
    assert.equal(config.payload.handle_missing_target,'negative')
    assert.deepEqual(datasetTargetDefinition(config),overdue)
  }
  source.value={...loan,target_definition:dictionary}
  assert.deepEqual(datasetTargetDefinition(training),dictionary)
  assert.equal(training.primary,'首期')
  assert.equal(explore.draft.entries[0].value,0)
  training.draft.entries[0].value=90
  assert.equal(source.value.target_definition.target.逾期.value,0)
  assert.equal(report.draft.entries[0].value,0)
})

test('业务页覆盖仅保存在当前数据版本，刷新和切换默认后保留，恢复后继续跟随',t=>{
  const {source,page}=setup(t,{...loan,target_definition:overdue})
  const strategy=page('training')
  const automatic=JSON.parse(JSON.stringify(strategy.saved))
  strategy.draft.text='45,60'
  strategy.markCustom()
  const manual=JSON.parse(JSON.stringify(strategy.saved))
  source.value={...loan,target_definition:labels}
  assert.equal(strategy.draft.text,'45,60')
  const model=page('training'),reload=page('training')
  model.restore(automatic)
  reload.restore(manual)
  assert.equal(model.payload.target,'复贷')
  assert.deepEqual(reload.payload.dpds,[45,60])
  assert.equal(reload.custom,true)
  reload.resetDefault()
  assert.equal(reload.custom,false)
  assert.equal(reload.payload.target,'复贷')
  source.value={...loan,target_definition:dictionary}
  assert.deepEqual(reload.payload.target_order,['逾期','首期'])
  source.value={...loan,id:'b'}
  assert.equal(strategy.custom,false)
  assert.equal(strategy.payload.target,'FPD')
  assert.equal(strategy.hasDefault,false)
})

test('历史自动草稿不遮挡新默认，旧独立修改即使缺少隐藏字段也可恢复',t=>{
  const {page}=setup(t,{...loan,target_definition:dictionary})
  const config=page('training')
  config.restore({mode:'target',fields:['FPD'],positives:{FPD:1},primary:'',missing:'drop'})
  assert.equal(config.draft.mode,'dict')
  config.restore({mode:'overdue',overdue:['天数'],operator:'>',text:'10 12'})
  assert.equal(config.custom,true)
  assert.deepEqual(config.payload.dpds,[10,12])
  config.draft.mode='target'
  config.draft.fields=['FPD']
  assert.equal(config.payload.positive_label,1)
  const explore=page('explore')
  explore.restore({mode:'none',fields:[],positives:{}})
  assert.equal(explore.draft.mode,'dict')
  explore.draft.mode='none'
  explore.markCustom()
  const restored=page('explore')
  restored.restore(explore.saved)
  assert.deepEqual(restored.payload,{targets:[],positive_labels:{}})
})

test('子集只保留一类或全部为空仍可按父定义统计，字段不存在时提示重新配置',t=>{
  const definition={targets:['FPD'],positive_labels:{FPD:1}}
  const {source,page}=setup(t,{...loan,target_definition:definition,columns:[{name:'FPD',unique:1,values:[{value:0}]}]})
  const current=page('training')
  assert.equal(current.error,'')
  assert.deepEqual(current.values('FPD'),[0,1])
  source.value={...loan,target_definition:definition,columns:[{name:'FPD',unique:0,values:[{value:null}]}]}
  assert.equal(current.error,'')
  assert.equal(current.payload.positive_label,1)
  source.value={...loan,target_definition:definition,columns:[]}
  assert.match(current.error,/不存在/)
})
