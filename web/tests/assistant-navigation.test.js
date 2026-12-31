import test from 'node:test'
import assert from 'node:assert/strict'
import {assistantSource,businessHash,contextQuote,referencePages,referenceTabs} from '../src/assistant-navigation.js'
import {flowReportUrl} from '../src/task-center.js'

const id='abcdef01'.repeat(4)

test('点选和引用按当前、最近、常用排列，只保留菜单内的业务页面',()=>{
  const menus=['datasets','tasks','model','flow','ai'].map(id=>({id,name:id}))
  const source='#tasks/model/'+id
  const groups=referencePages(menus,source,['#tasks/flow','#flow/saved/'+id,'#ai','#model?token=private','https://example.org'])
  assert.deepEqual(groups.map(group=>group.items.map(item=>item.hash)),[[source,'#flow/saved/'+id],['#datasets','#model']])
  assert.equal(groups[0].items[0].current,true)
  assert.equal(groups[0].items[0].detail,'模型构建')
  assert.equal(groups[0].items[1].current,false)
  assert.ok(!JSON.stringify(groups).includes('private'))
})

test('页签选择限于宿主提供的模块，优先当前模块且不携带任务编号或查询参数',()=>{
  const menus=['ai','model','tasks','services','strategy','flow','constructor','datasets'].map(id=>({id,name:id}))
  const groups=referenceTabs(menus,'#tasks/model/'+id)
  assert.deepEqual(groups.map(group=>group.name),['tasks','model','services','strategy','flow'])
  assert.deepEqual(groups[0].items.map(row=>row.hash),['#tasks/flow','#tasks/explore','#tasks/strategy','#tasks/model','#tasks/third_party'])
  assert.deepEqual(groups[1].items.map(row=>row.tab),['experiment','compare'])
  assert.deepEqual(groups[2].items.map(row=>row.tab),['test','docs'])
  assert.deepEqual(groups[3].items.map(row=>row.tab),['single','pair','tree','ruleset'])
  assert.deepEqual(groups[4].items.map(row=>row.hash),['#flow/library','#flow/editor'])
  for(const group of groups)for(const item of group.items)assert.equal(item.hash,businessHash(item.hash))
  assert.ok(!JSON.stringify(groups).includes(id))
  const subset=referenceTabs(menus.slice(0,2),'#flow/new?token=private')
  assert.equal(subset.length,1)
  assert.ok(!JSON.stringify(subset).includes('private'))
})

test('原生引用区分整页与控件，正文能无损恢复为静态预览',()=>{
  for(const selection of [[],[{label:'导入数据集',html:'<button>导入数据集</button>'}]]){
    const data={application:'hscredit',page:{title:'数据管理'},selection,truncated:false}
    const {summary,text}=contextQuote(data)
    assert.equal(summary,selection.length?'导入数据集':'数据管理')
    assert.deepEqual(JSON.parse(text.split('\n')[2]),data)
    assert.equal(text.split('\n')[0],'衡枢业务上下文')
  }
})

test('工作台刷新后仍返回此前的业务页和具体任务，不跨标签页取值',()=>{
  const store=new Map()
  const session={getItem:key=>store.get(key),setItem:(key,value)=>store.set(key,value)}
  assert.equal(assistantSource('#ai',session),'#datasets')
  for(const hash of [
    '#datasets','#model','#compare','#strategy','#third_party','#explore','#jupyter','#tasks/model','#services',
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
