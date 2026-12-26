import test from 'node:test'
import assert from 'node:assert/strict'
import {assistantSource,businessHash} from '../src/assistant-navigation.js'
import {flowReportUrl} from '../src/task-center.js'

const id='abcdef01'.repeat(4)

test('工作台刷新后仍返回此前的业务页和具体任务，不跨标签页取值',()=>{
  const store=new Map()
  const session={getItem:key=>store.get(key),setItem:(key,value)=>store.set(key,value)}
  assert.equal(assistantSource('#ai',session),'#datasets')
  for(const hash of [
    '#datasets','#model','#compare','#strategy','#third_party','#explore','#tasks/model','#services',
    '#flow','#flow/library','#flow/editor','#flow/new','#flow/'+id,'#flow/saved/'+id,
    '#flow/new?graph='+id+'&revision=2',flowReportUrl(id,'#flow/saved/'+id),
    '#services/'+id+'/model_logistic.joblib','#tasks/third_party/'+id,
  ]){
    assert.equal(assistantSource(hash,session),hash)
    assert.equal(assistantSource('#ai',session),hash)
  }
  assert.equal(assistantSource('#ai',{getItem:()=>null}),'#datasets')
})

test('返回入口不保留令牌、站外地址和无效的任务或流程标识',()=>{
  for(const hash of [
    null,'#ai','#token=private','#model?token=private','#tasks/constructor','#tasks/model/../../a',
    'https://example.org/','#flow/new?graph=123&revision=1','#flow/undefined','#services/'+id+'/../../file',
  ]){
    assert.equal(businessHash(hash),'')
    assert.equal(assistantSource('#ai',{getItem:()=>hash}),'#datasets')
  }
  assert.equal(businessHash('#flow/report/'+id+'?from=%23token%3Dprivate'),flowReportUrl(id,'#flow'))
  assert.equal(businessHash('#flow/new?graph='+id+'&revision=2&token=private'),'#flow/new?graph='+id+'&revision=2')
  assert.equal(assistantSource('#model',{setItem(){throw Error('无法写入')}}),'#model')
})
