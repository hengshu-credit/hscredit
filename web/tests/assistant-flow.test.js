import test from 'node:test'
import assert from 'node:assert/strict'
import {effectScope,ref} from 'vue'
import {canvasPrompt,canvasUrl,flowExamples,matchingFlows,sourceCanvas,assistantJobUrl,useAssistantFlows} from '../src/assistant-flow.js'
import {chatHistory,useAssistant} from '../src/assistant.js'
import {flowReportUrl} from '../src/task-center.js'

const id='a'.repeat(32),jobId='b'.repeat(32),data={id:'c'.repeat(32),revision:3}
const row={id,revision:11,source:data,name:'仅本地显示',script_draft:'未保存脚本',graph:{nodes:[{params:{password:'机密'}}]}}

test('画布目录只显示当前数据版本，画布自身的保存版本独立核对',()=>{
  const rows=[row,{...row,id:'d'.repeat(32),source:{...data,revision:4}},
    {...row,source:{...data,id:jobId}},{...row,source:null},{...row,id:'非法'}, {...row,revision:0}]
  assert.deepEqual(matchingFlows(rows,data),[row])
  assert.deepEqual(matchingFlows(rows,null),[])
  const prompt=canvasPrompt(row)
  assert.ok(prompt.includes('hscredit_flow_get'))
  assert.ok(prompt.includes('flow_id="'+id+'"'))
  assert.ok(prompt.includes('expected_revision=11'))
  assert.doesNotMatch(prompt,/未保存脚本|机密|password|仅本地显示/)
  assert.throws(()=>canvasPrompt({...row,revision:'11'}),/画布编号或版本/)
})

test('已保存画布可打开编辑器，流程任务进入报告页，并返回关联画布',()=>{
  assert.equal(sourceCanvas('#flow/saved/'+id),id)
  for(const hash of ['#flow/editor','#flow/new','#flow/saved/'+id+'?token=x','#flow/'+id,'#flow/report/'+id])
    assert.equal(sourceCanvas(hash),'')
  assert.equal(canvasUrl(id),'#flow/saved/'+id)
  assert.equal(canvasUrl('../'+id),'')
  assert.equal(assistantJobUrl({kind:'flow',id:jobId},id),flowReportUrl(jobId,'#flow/saved/'+id))
  assert.equal(assistantJobUrl({kind:'flow',id:jobId}),flowReportUrl(jobId,'#flow'))
  assert.equal(assistantJobUrl({kind:'flow',id:'不是任务编号'}),'')
  assert.equal(assistantJobUrl({kind:'model',id:jobId}),'#tasks/model/'+jobId)
})

test('图数据只提供图学习模板，表格模板提示先确认标签与决策时点特征',()=>{
  const graph=flowExamples(true),table=flowExamples(false)
  assert.deepEqual(graph.map(item=>item.kind),['graph'])
  assert.deepEqual(table.map(item=>item.kind),['classification','scorecard','compare','selection','tuning','woe','strategy','tree','exploration','feature_report','regression'])
  for(const item of [...graph,...table]){
    assert.ok(item.prompt.includes('kind="'+item.kind+'"'))
    assert.match(item.prompt,/hscredit_flow_template.*hscredit_flow_validate.*确认方案后.*hscredit_flow_save/)
  }
  assert.ok(table.every(item=>item.prompt.includes('决策时可用的特征')))
})

test('画布目录切换数据集、手动刷新及卸载时取消旧请求，迟到的摘要不能污染新数据版',async t=>{
  const pending=[],dataset=ref(data),scope=effectScope()
  t.after(()=>scope.stop())
  const state=scope.run(()=>useAssistantFlows(()=>dataset.value,(path,{signal})=>new Promise(resolve=>{
    assert.equal(path,'/flows')
    pending.push({signal,resolve})
  })))
  dataset.value={...data,revision:4}
  assert.equal(pending[0].signal.aborted,true)
  const latest={...row,source:dataset.value,revision:12}
  pending[1].resolve([row,latest])
  await Promise.resolve()
  assert.deepEqual(state.rows.value,[latest])
  pending[0].resolve([row])
  await Promise.resolve()
  assert.deepEqual(state.rows.value,[latest])
  state.refresh()
  dataset.value=null
  assert.equal(pending[2].signal.aborted,true)
  assert.deepEqual(state.rows.value,[])
  assert.equal(state.loading.value,false)
  dataset.value=data
  scope.stop()
  assert.equal(pending[3].signal.aborted,true)
})

test('图会话能使用画布工具，阻止表格快捷操作；只将已保存画布编号与版本带入下一轮',async t=>{
  const requests=[],scope=effectScope()
  t.after(()=>scope.stop())
  const state=scope.run(()=>useAssistant(()=>({...data,kind:'graph'}),async payload=>{
    requests.push(payload)
    const result={flow_id:id,revision:11,graph:row.graph}
    return new Response([JSON.stringify({type:'tool_result',name:'hscredit_flow_save',result}),'{"type":"done"}'].join('\n')).body
  }))
  await state.send('表格工具',{name:'hscredit_binning',arguments:{}})
  assert.equal(requests.length,0)
  await state.send('请另存图学习流程')
  assert.equal(requests[0].dataset_id,data.id)
  const history=chatHistory(state.current.value.turns,'检查连线')
  assert.equal(history[1].content,'已保存画布 '+id+' v11')
  assert.doesNotMatch(JSON.stringify(history),/password|机密/)
})
