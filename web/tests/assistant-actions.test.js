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
