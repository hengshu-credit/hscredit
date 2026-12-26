import test from 'node:test'
import assert from 'node:assert/strict'
import {effectScope,ref} from 'vue'
import {useWorkflowOutput} from '../src/workflow-parameters.js'

const tick=()=>new Promise(resolve=>setImmediate(resolve))
function setup(t){
  const page=globalThis.document=new EventTarget()
  const scope=effectScope(), calls=[], errors=[], settled=[]
  t.after(()=>{scope.stop();delete globalThis.document})
  const job=ref(null)
  const api=(path,{signal})=>new Promise((resolve,reject)=>calls.push({path,signal,resolve,reject}))
  const tracker=scope.run(()=>useWorkflowOutput(job,api,message=>errors.push(message),record=>settled.push(record)))
  return {...tracker,job,calls,errors,settled,scope,page,refresh:()=>page.dispatchEvent(new Event('visibilitychange'))}
}

test('工作台仅跟踪当前任务的增量，终态详情读取失败后从原游标续读，保留提交配置和报告',async t=>{
  const {job,calls,output,page,refresh,settled}=setup(t)
  job.value={id:'a',status:'排队中',config:{threshold:0.25},dataset_revision:3}
  const config=job.value.config
  assert.equal(calls[0].path,'/jobs/a/progress?offset=0&preview_version=')
  calls[0].resolve({status:'运行中',progress:25,started_at:'2026-12-26T09:00:00',output:{
    text:'开始\r\n',offset:8,preview_version:'1',preview:{title:'测试',rows:[{结果:1}]},
  }})
  await tick()
  assert.equal(job.value.config,config)
  assert.equal(job.value.dataset_revision,3)
  assert.equal(job.value.progress,25)
  assert.equal(job.value.started_at,'2026-12-26T09:00:00')
  assert.equal(output.preview.title,'测试')
  page.hidden=true;refresh()
  assert.equal(calls.length,1)
  page.hidden=false;refresh()
  assert.equal(calls[1].path,'/jobs/a/progress?offset=8&preview_version=1')
  const end={status:'成功',output:{text:'完成',offset:14}}
  calls[1].resolve(end)
  await tick()
  refresh()
  assert.equal(calls.length,3)
  assert.equal(calls[2].path,'/jobs/a')
  calls[2].reject(new Error('网络中断'))
  await tick()
  assert.equal(job.value.status,'运行中')
  assert.equal(output.outputText,'开始\n')
  assert.match(output.outputError,/网络中断/)
  refresh()
  assert.equal(calls[3].path,calls[1].path)
  calls[3].resolve(end)
  await tick()
  calls[4].resolve({id:'a',status:'成功',config,result:{tables:{对比:[{分数:1}]}}})
  await tick()
  assert.equal(output.outputText,'开始\n完成')
  assert.equal(output.preview,null)
  assert.equal(output.outputError,'')
  assert.equal(job.value.result.tables.对比[0].分数,1)
  assert.deepEqual(settled,[{id:'a',status:'成功',config}])
  refresh()
  assert.equal(calls.length,5)
})

test('工作台按任务隔离迟到的详情、停止请求及输出，历史报告不会启动轮询',async t=>{
  const {job,calls,errors,output,stop,stopping,scope,refresh,settled}=setup(t)
  job.value={id:'history',status:'成功'}
  assert.equal(calls.length,0)
  job.value={id:'a',status:'运行中'}
  calls[0].resolve({status:'失败',output:{text:'甲'}})
  await tick()
  assert.equal(calls[1].path,'/jobs/a')
  const pending=stop()
  assert.equal(calls[2].path,'/jobs/a/stop')
  assert.equal(stopping.value,true)
  job.value={id:'b',status:'运行中'}
  assert.equal(calls[1].signal.aborted,true)
  assert.equal(stopping.value,false)
  calls[1].resolve({id:'a',status:'失败'})
  calls[2].reject(new Error('已结束'))
  calls[3].resolve({id:'b',status:'运行中',output:{text:'乙'}})
  await pending
  await tick()
  assert.equal(job.value.id,'b')
  assert.deepEqual(errors,[])
  assert.deepEqual(settled,[])
  assert.equal(output.outputText,'乙')
  refresh()
  scope.stop()
  assert.equal(calls[4].signal.aborted,true)
  calls[4].resolve({status:'成功'})
  await tick()
  assert.equal(calls.length,5)
})

test('停止期间丢弃已过期的运行状态，继续读取日志直到任务终止',async t=>{
  const {job,calls,output,stop,refresh}=setup(t)
  job.value={id:'a',status:'运行中'}
  const pending=stop()
  await stop()
  assert.equal(calls.length,2)
  calls[1].resolve({id:'a',status:'停止中',message:'正在停止'})
  await pending
  calls[0].resolve({status:'运行中',message:'正计算',output:{text:'已计算'}})
  await tick()
  assert.equal(job.value.status,'停止中')
  assert.equal(job.value.message,'正在停止')
  assert.equal(output.outputText,'已计算')
  refresh()
  calls[2].resolve({status:'已停止',output:{text:'，已停止'}})
  await tick()
  calls[3].resolve({id:'a',status:'已停止',finished_at:'2026-12-26T09:02:00'})
  await tick()
  assert.equal(job.value.status,'已停止')
  assert.equal(output.outputText,'已计算，已停止')
  refresh()
  assert.equal(calls.length,4)
})
