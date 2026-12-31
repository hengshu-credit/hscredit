import test from 'node:test'
import assert from 'node:assert/strict'
import {taskPrompt,workspaceActions} from '../src/assistant-actions.js'

const backend={
  tools:['guide','flow_catalog','flow_run','job','fields','datasets','profile','trend','rule_compare','plan_job',
    'submit_job','jobs','recent_jobs'].map(key=>({name:'hscredit_'+key,description:'工具描述'})),
  skills:['hsguide','hsflow','hsselect'].map(name=>({name})),
}
const list=dataset=>workspaceActions(backend,dataset).flatMap(([,items])=>items)
const table={id:'a'.repeat(32),name:'私有数据',columns:[{name:'用户编号'}],revision:3}

const dataSkills=['hsbin','hsselect','hsmodel','hsrule','hsviz','hsreport','hsexcel']
const builtins=['hscredit',...dataSkills,'hswriter']
const full={
  tools:[...backend.tools,{name:'hscredit_skills'},{name:'hscredit_run_skill'},{name:'hscredit_export_skill'}],
  skills:['hsguide','hsflow',...builtins].reverse().map(name=>({name,description:'后端说明 '+name})),
}
const skills=dataset=>new Map(workspaceActions(full,dataset)).get('内嵌技能')

test('九个内嵌技能按业务顺序展示，技能目录不要求选择数据，也不把工具名当成技能',()=>{
  const entries=skills(null)
  assert.deepEqual(entries.map(item=>item.name),builtins)
  for(const item of entries){
    assert.equal(item.description,'后端说明 '+item.name)
    assert.equal(item.withData,false)
    assert.ok(item.prompt.includes(item.name))
    if(dataSkills.includes(item.name))assert.match(item.prompt,/先查平台目录.*多个候选/)
  }
  assert.match(entries[0].prompt,/hscredit_skills.*技能/)
  assert.doesNotMatch(entries[0].prompt,/先查平台目录/)
  const limited=workspaceActions({tools:[{name:'hsmodel'}],skills:[{name:'hscredit'}]},table)
  assert.deepEqual(limited.flatMap(([,items])=>items.map(item=>item.name)),['hscredit'])
  const all=workspaceActions(full,null).flatMap(([,items])=>items)
  assert.equal(new Set(all.map(item=>item.name)).size,all.length)
  assert.ok(all.find(item=>item.name==='hscredit_skills'&&!item.withData))
  assert.deepEqual(all.filter(item=>['hsflow','hsguide'].includes(item.name)).map(item=>item.name),['hsflow','hsguide'])
})

test('技能草稿核对表格版本，建模和报告先预检，图表和 Excel 只输出汇总到工作区',()=>{
  const entries=skills(table)
  assert.deepEqual(entries.filter(item=>item.withData).map(item=>item.name),dataSkills)
  const requests=Object.fromEntries(entries.map(item=>[item.name,item.prompt]))
  for(const name of ['hsmodel','hsreport']){
    assert.match(requests[name],/预检.*不提交.*确认.*提交/)
    assert.match(requests[name],/任务编号/)
  }
  assert.match(requests.hsmodel,/模型|建模/)
  assert.match(requests.hsreport,/报告/)
  assert.match(requests.hsviz,/一个数值特征.*hscredit_export_skill.*PNG 分箱图.*工作区/)
  assert.match(requests.hsviz,/直方图.*相关性热力图.*评分方向/)
  assert.match(requests.hsbin,/数值和类别.*按页/)
  assert.match(requests.hsselect,/缺失率.*全样本.*IV.*KS/)
  assert.match(requests.hsrule,/组合方式.*独立和增量/)
  assert.match(requests.hsreport,/dpds/)
  assert.match(requests.hsexcel,/一个数值特征.*hscredit_export_skill.*Excel.*工作区.*不导出样本明细/)
  assert.ok(entries.every(item=>!item.prompt.includes(table.id)&&!/先查平台目录|私有数据|用户编号/.test(item.prompt)))
  assert.deepEqual(skills({...table,kind:'graph'}).map(item=>item.name),['hscredit','hswriter'])
})

test('公众号写作仅使用用户提供的材料，不隐式引入当前表格或图数据',()=>{
  for(const data of [null,table,{...table,kind:'graph'}]){
    const writer=skills(data).find(item=>item.name==='hswriter')
    assert.equal(writer.withData,false)
    assert.match(writer.prompt,/hswriter.*公众号.*楷体红/)
    assert.doesNotMatch(writer.prompt,/先查平台目录|私有数据|用户编号/)
  }
})

test('工作簿入口按是否选表导出全量目录或当前表的字段和分箱，无需为目录选一个数据集',()=>{
  const config={...full,tools:[...full.tools,{name:'hscredit_export_workbook'}]}
  const action=data=>workspaceActions(config,data).flatMap(([,items])=>items).find(item=>item.name==='hsexcel')
  const catalog=action(null)
  assert.equal(catalog.withData,false)
  assert.match(catalog.prompt,/hscredit_export_workbook.*catalog.*catalog_fields.*工作表/)
  assert.doesNotMatch(catalog.prompt,/先查平台目录|让我选择|标签|reference/)
  const target=action(table)
  assert.equal(target.withData,true)
  assert.match(target.prompt,/hscredit_export_workbook.*fields.*binning/)
  assert.doesNotMatch(target.prompt,/catalog|私有数据|用户编号|一个数值特征/)
  for(const item of [catalog,target]){
    assert.match(item.prompt,/Excel.*工作区.*不导出样本明细/)
    assert.equal(item.prompt.includes(table.id),false)
  }
})

test('未选数据时优先展示平台查询和分析操作，按需查目录，不拼接历史引用或自动绑定首项',()=>{
  assert.deepEqual(workspaceActions(null,null),[])
  const actions=list(null)
  assert.deepEqual(actions.slice(0,4).map(item=>item.name),['hscredit_datasets','hscredit_profile','hscredit_trend','hscredit_fields'])
  assert.deepEqual(actions.slice(-2).map(item=>item.name),['hsguide','hscredit_guide'])
  assert.ok(actions.every(item=>!item.withData&&!item.prompt.includes('【数据引用')))
  assert.match(actions[0].prompt,/hscredit_datasets.*只查目录/)
  assert.match(actions[1].prompt,/先查平台目录.*多个候选.*hscredit_profile/)
  assert.match(actions.find(item=>item.name==='hscredit_plan_job').prompt,/预检.*不提交任务/)
  assert.match(actions.find(item=>item.name==='hscredit_submit_job').prompt,/已确认.*只提交一次/)
  assert.equal(actions.length,backend.tools.length+backend.skills.length)
  const legacy=workspaceActions({tools:backend.tools.filter(tool=>tool.name!=='hscredit_datasets')},null)
  assert.deepEqual(legacy.flatMap(([,items])=>items.map(item=>item.name)),['hscredit_recent_jobs','hscredit_flow_catalog','hscredit_guide'])
})

test('选中表格时分析操作引用指定快照，图版本仅保留画布和通用操作，答疑不附带数据',()=>{
  const actions=list(table)
  const common=['hscredit_datasets','hscredit_recent_jobs','hscredit_flow_catalog','hsguide','hscredit_guide']
  assert.deepEqual(actions.filter(item=>!item.withData).map(item=>item.name),common)
  assert.ok(actions.every(item=>!item.prompt.includes(table.id)&&!/先查平台目录|私有数据|用户编号/.test(item.prompt)))
  const graph=list({...table,kind:'graph'})
  assert.deepEqual(graph.filter(item=>item.withData).map(item=>item.name),['hsflow','hscredit_flow_run'])
  assert.deepEqual(graph.filter(item=>!item.withData).map(item=>item.name),common)
})

test('任务分析草稿使用对应任务工具，只携带合法编号，不复制日志、配置或样本',()=>{
  const job={id:'f'.repeat(32),message:'失败日志',config:{key:'密钥'},samples:['客户姓名']}
  assert.match(taskPrompt(job),/hscredit_job.*job_id=f{32}.*失败时排查原因.*不要重跑/)
  assert.match(taskPrompt({...job,kind:'flow'}),/hscredit_flow_result.*job_id=f{32}/)
  assert.doesNotMatch(taskPrompt(job),/失败日志|密钥|客户姓名/)
  assert.throws(()=>taskPrompt({id:'无效编号'}),/任务编号无效/)
})
