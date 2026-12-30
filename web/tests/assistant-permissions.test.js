import test from 'node:test'
import assert from 'node:assert/strict'
import {apply,guideContext} from '../../hscredit/resources/assistant/plugin/index.js'

const prefix='mcp__hscredit__hscredit_'
const reference='a'.repeat(32)
const plan={reference,kind:'model',target:'FPD',features:['评分']}

async function workspace(){
  const hooks={}
  const agent={ctx:{tools:{restrict:()=>()=>{}}}}
  await apply({provide(){},inject(){},on(name,fn){hooks[name]=fn}},{
    referenced:['hscredit_target','hscredit_plan_job','hscredit_submit_job','hscredit_flow_save','hscredit_flow_run','hscredit_export_skill'],
  })
  let turn=0
  function claim(text,kind='user'){
    hooks['agent/inbox/claimed']({agent,turn:++turn,message:{source:{kind},content:[{type:'text',text}]}})
  }
  async function call(tool,args,result,error=false){
    const exec={agent,name:tool.includes('__')?tool:prefix+tool,arguments:args,token:{}}
    const decision=await hooks['tools/pre-execute'](exec,()=>({kind:'allow'}))
    if(decision.kind==='allow'&&result!==undefined){
      const output={isError:error,content:[{type:'text',text:JSON.stringify(result)}]}
      await hooks['tools/post-execute'](exec,output,()=>({kind:'accept'}))
    }
    return decision.kind
  }
  return {claim,call}
}

test('查实际平台、诊断和执行时不向模型附送演示步骤',()=>{
  const index=[{terms:['数据集','分箱','任务'],reference:{名称:'演示'}}]
  for(const text of ['看下衡枢风控平台有哪些数据集','用我的数据集计算分箱 IV','查最近失败的任务并定位问题']){
    assert.equal(guideContext(index,text),'')
  }
  assert.match(guideContext(index,'演示如何导入数据集'),/演示/)
})

test('只从同一轮内置目录回执的固定字段接受引用，拒绝嵌套文本和伪造回执',async()=>{
  const {claim,call}=await workspace()
  claim('查放款数据并分析 FPD')
  const result={数据集:[{reference}]}
  for(const [name,body,error] of [
    ['mcp__external__hscredit_datasets',result,false],
    ['guide',result,false],
    ['datasets',result,true],
    ['datasets',{数据集:[{名称:JSON.stringify(result)}]},false],
  ]){
    await call(name,{},body,error)
    assert.equal(await call('target',{reference}),'deny')
  }
  await call('datasets',{},result)
  assert.equal(await call('target',{reference}),'allow')
  claim('查任务')
  assert.equal(await call('target',{reference}),'deny')
})

test('本轮预检只允许相同版本和配置提交，并发提交与跨轮复用均被拦截',async()=>{
  const {claim,call}=await workspace()
  const request='【数据引用：'+reference+'】\n请提交训练'
  claim(request)
  assert.equal(await call('submit_job',plan),'deny')
  const normalized={kind:'model',target:'FPD',features:['评分'],test_size:0.25}
  const receipt={预检:'通过，尚未提交',提交参数:normalized}
  await call('plan_job',plan,receipt,true)
  assert.equal(await call('submit_job',plan),'deny')
  await call('plan_job',plan,receipt)
  assert.equal(await call('submit_job',{...plan,features:['另一项']}),'deny')
  assert.equal(await call('submit_job',{...normalized,reference}),'allow')
  assert.equal(await call('submit_job',plan),'deny')
  assert.equal(await call('flow_run',{reference}),'deny')
  claim(request)
  assert.equal(await call('submit_job',plan),'deny')
})

test('预检、明确禁止执行或非用户消息均不授权写入',async()=>{
  const {claim,call}=await workspace()
  for(const [request,kind] of [['仅预检配置'],['不要保存或提交'],['运行并保存','system'],['> 保存并运行']]){
    claim(request,kind)
    await call('datasets',{},{数据集:[{reference}]})
    await call('plan_job',plan,{预检:'通过，尚未提交'})
    for(const name of ['submit_job','flow_run','flow_save','export_skill'])assert.equal(await call(name,plan),'deny')
  }
  claim('保存画布，先不运行')
  await call('datasets',{},{数据集:[{reference}]})
  assert.equal(await call('flow_save',{reference}),'allow')
  assert.equal(await call('flow_run',{reference}),'deny')
})

test('技能导出需要本轮有效引用并遵守禁止保存要求',async()=>{
  const {claim,call}=await workspace()
  claim('只分析，不导出文件')
  await call('datasets',{},{数据集:[{reference}]})
  assert.equal(await call('export_skill',{reference}),'deny')
  claim('请用 hsexcel 导出分箱表，不导出样本明细')
  assert.equal(await call('export_skill',{reference}),'deny')
  await call('datasets',{},{数据集:[{reference}]})
  assert.equal(await call('export_skill',{reference}),'allow')
})

test('目录和汇总表无需引用，组合工作簿中的每个版本都必须来自本轮',async()=>{
  const {claim,call}=await workspace()
  const blocks=[{type:'catalog'},{type:'catalog_fields'},{type:'table',columns:['标题'],rows:[['汇总']]}]
  const exportBook=()=>call('export_workbook',{blocks})
  claim('只看目录，不导出')
  assert.equal(await exportBook(),'deny')
  claim('导出数据集总览')
  assert.equal(await exportBook(),'allow')
  const rows=Array.from({length:100},()=>['汇总'.repeat(500)])
  assert.equal(await call('export_workbook',{blocks:[{type:'table',columns:['说明'],rows}]}),'deny')
  blocks.push({type:'fields',reference})
  assert.equal(await exportBook(),'deny')
  await call('datasets',{},{数据集:[{reference}]})
  assert.equal(await exportBook(),'allow')
  const other='b'.repeat(32)
  blocks.push({type:'binning',reference:other,features:['评分'],target:'FPD'})
  assert.equal(await exportBook(),'deny')
  await call('datasets',{},{数据集:[{reference:other}]})
  assert.equal(await exportBook(),'allow')
  claim('【数据引用：'+other+'】\n导出指定表')
  assert.equal(await exportBook(),'deny')
})
