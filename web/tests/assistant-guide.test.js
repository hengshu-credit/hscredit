import test from 'node:test'
import assert from 'node:assert/strict'
import {effectScope,nextTick,ref} from 'vue'
import {guidePage,guidePrompt,useAssistantGuide} from '../src/assistant-guide.js'
import {useAssistant} from '../src/assistant.js'
import {guideContext} from '../../hscredit/resources/assistant/plugin/index.js'

const id='a'.repeat(32)
const entry={id:'binning',page:'explore',title:'分箱',demo:'比较各箱坏样本率。',python:'不应写进草稿的代码'}

test('首轮只提供匹配主题，限定英文缩写边界，按需附一份示例或画布说明',()=>{
  const index=[
    {terms:['hscredit','web'],reference:{名称:'产品入门'}},
    {terms:['目标变量','fpd'],reference:{名称:'目标变量'}},
    {terms:['分箱'],reference:{名称:'分箱'},python:'示例代码'},
    {terms:['ks','iv'],reference:{名称:'指标'}},
    {terms:['画布'],reference:{名称:'流程画布'},canvas:'节点接线说明'},
  ]
  assert.equal(guideContext(index,'active tasks'), '')
  const demo=guideContext(index,guidePrompt(entry,'探索'))
  assert.match(demo,/分箱/)
  assert.doesNotMatch(demo,/流程画布|示例代码/)
  const question=guideContext(index,'hscredit 用 Python 演示分箱，目标变量是 FPD，私有信息')
  assert.match(question,/目标变量.*\n.*分箱.*\n示例代码/)
  assert.match(question,/hscredit_guide.*工作区外/)
  assert.doesNotMatch(guideContext(index,'分箱是什么'),/工作区外/)
  assert.doesNotMatch(question,/产品入门|私有信息/)
  const snapshot=['衡枢业务上下文','```json',JSON.stringify({html:'分箱'.repeat(900)}),'```'].map(line=>'> '+line).join('\n')
  assert.equal(guideContext(index,snapshot+'\n\nＫＳ 的含义'),guideContext(index,'ＫＳ 的含义'))
  assert.match(guideContext(index,'ＫＳ 的含义'),/指标/)
  assert.match(guideContext(index,'怎么搭建画布'),/节点接线说明/)
  assert.doesNotMatch(guideContext(index,'什么是画布'),/节点接线说明/)
})

test('指南只接收白名单模块，草稿只含所选主题的演示要求',()=>{
  for(const source of ['#flow/saved/'+id,'#flow/new?graph='+id+'&revision=2&token=private','#flow/report/'+id+'?from=secret']){
    assert.equal(guidePage(source),'flow')
  }
  assert.equal(guidePage('#services/'+id+'/model.joblib'),'services')
  assert.equal(guidePage('#tasks/model/'+id),'tasks')
  assert.equal(guidePage('#model','compare'),'compare')
  assert.equal(guidePage('#compare','experiment'),'model')
  assert.equal(guidePage('#explore','compare'),'explore')
  for(const source of ['#token=secret','#model?token=x','https://example.org','#private',null])assert.equal(guidePage(source),'ai')
  const prompt=guidePrompt({...entry,password:'机密'},'数据探索')
  assert.match(prompt,/数据探索.*分箱.*是什么、为什么.*分步演示/)
  assert.match(prompt,/比较各箱坏样本率。/)
  assert.match(prompt,/仅演示，不读取我的数据，不保存画布或提交任务/)
  assert.doesNotMatch(prompt,/机密|代码/)
})

test('指南按来源页加载并切换主题，失败可重试，旧页面响应和卸载后的结果不会覆盖当前内容',async t=>{
  const scope=effectScope(),source=ref('#tasks/model/'+id),pending=[]
  t.after(()=>scope.stop())
  const state=scope.run(()=>useAssistantGuide(()=>source.value,(path,{signal})=>new Promise((resolve,reject)=>{
    pending.push({path,signal,resolve,reject})
  })))
  assert.equal(pending[0].path,'/assistant/guide?page=tasks&query=')
  source.value='#explore'
  await nextTick()
  assert.equal(pending[0].signal.aborted,true)
  assert.equal(pending[1].path,'/assistant/guide?page=explore&query=')
  pending[1].reject(new Error('请求失败'))
  await nextTick()
  assert.equal(state.error.value,'请求失败')
  state.refresh()
  await nextTick()
  const entries=[entry,{...entry,id:'metrics',title:'模型指标'}]
  pending[2].resolve({pages:{explore:'数据探索'},items:entries})
  await nextTick()
  assert.deepEqual(state.topic.value,entry)
  state.selected.value='metrics'
  pending[0].resolve({items:[],pages:{}})
  await nextTick()
  assert.equal(state.topic.value.title,'模型指标')
  assert.equal(state.loading.value,false)
  state.refresh()
  await nextTick()
  scope.stop()
  assert.equal(pending[3].signal.aborted,true)
  pending[3].resolve({items:[],pages:{}})
  await nextTick()
  assert.equal(state.topic.value.title,'模型指标')
})

test('指南搜索合并连续输入，按字面量传递关键词并限制长度，空结果不残留旧主题',async t=>{
  const scope=effectScope(),paths=[]
  t.after(()=>scope.stop())
  const {promise,resolve}=Promise.withResolvers()
  const state=scope.run(()=>useAssistantGuide(()=>'#model',async path=>{
    paths.push(path)
    if(paths.length===2)resolve()
    return {items:paths.length===1?[entry]:[],pages:{}}
  }))
  await nextTick()
  assert.deepEqual(state.topic.value,entry)
  state.query.value='评分'
  await nextTick()
  const query='评分&+?'.repeat(30)
  state.query.value=query
  await promise
  await nextTick()
  assert.equal(paths.length,2)
  assert.equal(paths[1],'/assistant/guide?'+new URLSearchParams({page:'model',query:query.slice(0,100)}))
  assert.equal(state.topic.value,undefined)
})

test('未绑定会话可以查询平台目录、指南和算子，禁止直接调用版本工具，切换数据后隔离草稿与历史',async t=>{
  const scope=effectScope(),data=ref(null),sent=[]
  t.after(()=>scope.stop())
  const state=scope.run(()=>useAssistant(()=>data.value,async payload=>{
    sent.push(payload)
    return new Response('{"type":"delta","text":"示例"}\n{"type":"done"}').body
  }))
  const guide={name:'hscredit_guide',arguments:{query:'分箱'}}
  await state.send('怎么分箱')
  assert.deepEqual(sent[0],{messages:[{role:'user',content:'怎么分箱'}]})
  await state.send('查指南',guide)
  assert.deepEqual(sent[1],{tool:guide})
  for(const name of ['hscredit_flow_catalog','hscredit_flow_operator'])await state.send('查算子',{name,arguments:{}})
  for(const name of ['hscredit_datasets','hscredit_recent_jobs','hscredit_skills']){
    const tool={name,arguments:{}}
    await state.send('查目录',tool)
    assert.deepEqual(sent.at(-1),{tool})
  }
  for(const name of ['hscredit_fields','hscredit_binning','hscredit_profile','hscredit_trend','hscredit_rule_compare',
    'hscredit_plan_job','hscredit_submit_job','hscredit_jobs','hscredit_job','hscredit_flow_save','hscredit_flow_run',
    'hscredit_run_skill','hscredit_export_skill','hscredit_export_workbook']){
    await state.send('不应执行',{name,arguments:{}})
  }
  assert.equal(sent.length,7)
  state.current.value.draft='未选数据的草稿'
  data.value={id,revision:2,kind:'graph'}
  assert.equal(state.current.value.draft,'')
  await state.send('不可跨版本查数据集',{name:'hscredit_datasets',arguments:{}})
  await state.send('图数据指南',guide)
  assert.deepEqual(sent[7],{dataset_id:id,revision:2,tool:guide})
  data.value={id,revision:3}
  await state.send('不可跨版本查任务',{name:'hscredit_recent_jobs',arguments:{}})
  await state.send('旧版会话不能直接写入工作区',{name:'hscredit_export_skill',arguments:{}})
  await state.send('旧版会话不能直接导出目录',{name:'hscredit_export_workbook',arguments:{blocks:[{type:'catalog'}]}})
  await state.send('表格数据')
  assert.deepEqual(sent[8].messages,[{role:'user',content:'表格数据'}])
  data.value=null
  assert.equal(state.current.value.draft,'未选数据的草稿')
  assert.equal(state.current.value.turns.length,7)
})
