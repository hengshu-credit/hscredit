import test from 'node:test'
import assert from 'node:assert/strict'
import {appendOutput, followOutput} from '../src/task-output.js'
import * as logs from '../src/task-output.js'
import * as tasks from '../src/task-center.js'

const tick = () => new Promise(resolve=>setImmediate(resolve))

test('报告图名保留原字段名和已有中文标题',()=>{
  assert.equal(tasks.chartTitle('feature_bins_plot_CURRENT_DPD'),'分箱图 · CURRENT_DPD')
  assert.equal(tasks.chartTitle('feature_ks_plot_青云24'),'KS 曲线 · 青云24')
  assert.equal(tasks.chartTitle('sample_time_distribution'),'样本时间分布')
  assert.equal(tasks.chartTitle('逻辑回归 / ROC'),'逻辑回归 / ROC')
})

test('历史任务区分单字段探索和组合探索，展示实际产物并保留失败说明',()=>{
  const config={workflow:true,features:['青云24']}
  assert.equal(tasks.taskName({kind:'explore',config}),'单变量探索')
  config.features.push('占信V3')
  assert.equal(tasks.taskName({kind:'explore',config}),'组合变量探索')
  const job={status:'成功',message:'任务完成',artifacts:['a.xlsx','b.xlsx','c.png','d.joblib']}
  assert.equal(tasks.taskSummary(job),'2 份报告 · 1 张图表 · 1 个其他产物')
  assert.equal(tasks.taskSummary({...job,status:'失败',message:'标签缺失'}),'标签缺失')
  assert.equal(tasks.taskSummary({...job,message:'部分章节生成失败'}),'部分章节生成失败')
})

test('按任务、数据集和编号查找，快捷状态筛选覆盖停止中和已停止',()=>{
  const jobs=[
    {id:'ab12',kind:'model',status:'停止中',dataset_name:'分组 A'},
    {id:'cd34',kind:'model',status:'成功',dataset_name:'乙',config:{model_mode:'compare'}},
    {id:'ef56',kind:'model',status:'已停止',dataset_name:'乙'},
  ]
  const label=row=>'样本 / '+row.dataset_name
  assert.deepEqual(tasks.findTasks(jobs,'active',' 样本 / 分组 a ',label),[jobs[0]])
  assert.deepEqual(tasks.findTasks(jobs,'成功','对比',label),[jobs[1]])
  assert.deepEqual(tasks.findTasks(jobs,'已停止','EF56',label),[jobs[2]])
  assert.deepEqual(tasks.findTasks(jobs,'','#cd34',label),[jobs[1]])
  assert.equal(tasks.findTasks(jobs,'','',label),jobs)
})

test('按实际起止时间计算执行耗时，排队和历史缺失记录单独处理',()=>{
  const created_at='2026-12-26T08:00:00Z',started_at='2026-12-26T08:00:03Z'
  const now=Date.parse('2026-12-26T08:01:08Z')
  assert.equal(tasks.taskElapsed({status:'排队中',created_at},now),'已排队 1 分 8 秒')
  assert.equal(tasks.taskElapsed({status:'运行中',created_at,started_at},now),'已运行 1 分 5 秒')
  assert.equal(tasks.taskElapsed({status:'成功',started_at,finished_at:'2026-12-26T10:00:04Z'},now),'耗时 2 小时 0 分 1 秒')
  assert.equal(tasks.taskElapsed({status:'成功',created_at},now),'')
  assert.equal(tasks.taskElapsed({status:'失败',started_at,finished_at:started_at},now),'耗时不足 1 秒')
})

test('运行日志按整行筛选，字面检索支持中文、百分比及正则特殊字符',()=>{
  const text='[12:00:01] 20%  字段 Age[0]\n警告：年龄\n[12:00:02] 40%  字段二\n'
  assert.equal(logs.filterOutput(text,' AGE['),'[12:00:01] 20%  字段 Age[0]')
  assert.equal(logs.filterOutput(text,'字段'),'[12:00:01] 20%  字段 Age[0]\n[12:00:02] 40%  字段二')
  assert.equal(logs.filterOutput(text,'未出现'),'')
  assert.equal(logs.filterOutput(text,''),text)
})

test('等待异步处理终态，取结果失败时允许续读重试',async t=>{
  const page=globalThis.document=new EventTarget()
  const controller=new AbortController()
  t.after(()=>{controller.abort();delete globalThis.document})
  const calls=[],errors=[]
  followOutput('task',async path=>{calls.push(path);return {status:'成功',output:{offset:42}}},controller.signal,
    ()=>{if(calls.length===1)throw new Error('取结果失败')},error=>errors.push(error))
  await tick()
  assert.equal(errors.at(-1),'取结果失败')
  page.dispatchEvent(new Event('visibilitychange'))
  await tick()
  assert.equal(calls.length,2)
  assert.equal(calls[0],calls[1])
  assert.equal(errors.at(-1),'')
})

test('按字节游标和预览版本续读，后台暂停，完成后停止请求', async t=>{
  const page = globalThis.document = new EventTarget()
  const controller = new AbortController()
  t.after(()=>{controller.abort();delete globalThis.document})
  const calls = [], states = [], errors = []
  const request = path=>new Promise((resolve,reject)=>calls.push({path,resolve,reject}))
  const refresh = ()=>page.dispatchEvent(new Event('visibilitychange'))
  let text = ''
  followOutput('one', request, controller.signal, (state, output)=>{
    text = appendOutput(text,output)
    states.push(state)
  }, error=>errors.push(error))
  assert.equal(calls[0].path, '/jobs/one/progress?offset=0&preview_version=')
  refresh()
  assert.equal(calls.length,1)
  calls[0].resolve({status:'运行中',output:{offset:6,text:'完成',preview_version:'1234567890123456789'}})
  await tick()
  page.hidden=true
  refresh()
  assert.equal(calls.length,1)
  page.hidden=false
  refresh()
  assert.equal(calls[1].path,'/jobs/one/progress?offset=6&preview_version=1234567890123456789')
  calls[1].reject(new Error('连接中断'))
  await tick()
  assert.equal(errors.at(-1),'连接中断')
  refresh()
  assert.equal(calls[2].path,calls[1].path)
  calls[2].resolve({status:'成功',output:{text:'报告'}})
  await tick()
  refresh()
  assert.equal(calls.length,3)
  assert.deepEqual(states,[{status:'运行中'},{status:'成功'}])
  assert.equal(text,'完成报告')
  assert.equal(errors.at(-1),'')
})

test('切换任务后丢弃迟到的输出，长日志只保留末段', async t=>{
  globalThis.document=new EventTarget()
  t.after(()=>{delete globalThis.document})
  const controller=new AbortController()
  const updates=[]
  followOutput('old', async()=>({status:'运行中',output:{text:'旧任务'}}), controller.signal, (...args)=>updates.push(args), error=>updates.push(error))
  controller.abort()
  await tick()
  assert.deepEqual(updates,[])
  const text=appendOutput('旧内容',{reset:true,text:'\x1b[32m最新\x1b[0m\r\n'})
  assert.ok(!text.includes('旧内容') && text.endsWith('最新\n'))
  const long=appendOutput(text,{text:'新'.repeat(100000)})
  assert.ok(long.length<33000 && long.endsWith('新'))
})
