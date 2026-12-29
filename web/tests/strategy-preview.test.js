import assert from 'node:assert/strict'
import test from 'node:test'
import {effectScope,nextTick,ref} from 'vue'
import {matchesStrategyJob,strategyChart,useStrategyPreview} from '../src/strategy-preview.js'

test('在节点旁应用调整时保留原图，成功后只更新一次，取消或失败不写入草稿',async t=>{
  const scope=effectScope(),calls=[],config=ref({strategy_mode:'multiway',tree_edits:[]})
  t.after(()=>scope.stop())
  const api=(path,options)=>new Promise((resolve,reject)=>calls.push({path,...options,resolve,reject}))
  const preview=scope.run(()=>useStrategyPreview(config,api))
  const wait=()=>new Promise(resolve=>setTimeout(resolve,300))
  await wait()
  const original={tree:{nodes:[{node_id:0},{node_id:5}]}}
  calls[0].resolve(original)
  await nextTick()
  const edit={action:'prune',node:5}
  const apply=controller=>preview.applyTreeEdit(edit,controller.signal,()=>config.value.tree_edits.push(edit))
  const failed=apply(new AbortController())
  assert.equal(preview.result.value,original)
  calls[1].reject(Error('分裂条件无效'))
  await assert.rejects(failed,/分裂条件无效/)
  const cancelled=new AbortController(),ignored=apply(cancelled)
  cancelled.abort()
  calls[2].resolve({tree:{nodes:[{node_id:0}]}})
  await ignored
  assert.equal(preview.result.value,original)
  assert.equal(preview.error.value,'')
  assert.deepEqual(config.value.tree_edits,[])
  const done=apply(new AbortController())
  assert.deepEqual(JSON.parse(calls[3].body).tree_edits,[edit])
  const updated={tree:{nodes:[{node_id:0},{node_id:5,is_leaf:true}]}}
  calls[3].resolve(updated)
  await done
  assert.equal(preview.result.value,updated)
  assert.deepEqual(config.value.tree_edits,[edit])
  await wait()
  assert.equal(calls.length,4)
  const stale=apply(new AbortController())
  config.value={...config.value,features:['新字段']}
  await nextTick()
  calls[4].resolve(original)
  await stale
  assert.deepEqual(config.value.tree_edits,[edit])
  assert.equal(preview.result.value,null)
})

test('策略预览只请求最终配置，旧响应不能覆盖新结果，失败可以重试',async t=>{
  const scope=effectScope(),config=ref(null),calls=[]
  t.after(()=>scope.stop())
  const api=(path,options)=>new Promise((resolve,reject)=>calls.push({path,...options,resolve,reject}))
  const preview=scope.run(()=>useStrategyPreview(config,api))
  const wait=async()=>{await nextTick();await new Promise(resolve=>setTimeout(resolve,290))}
  config.value={features:['金额'],max_n_bins:3}
  await nextTick()
  config.value.features=['评分']
  await wait()
  assert.equal(calls.length,1)
  assert.equal(calls[0].path,'/strategy-preview')
  assert.deepEqual(JSON.parse(calls[0].body).features,['评分'])
  config.value.max_n_bins=5
  await wait()
  assert.ok(calls[0].signal.aborted)
  calls[1].resolve({total:80})
  await nextTick()
  calls[0].resolve({total:60})
  await nextTick()
  assert.equal(preview.result.value.total,80)
  config.value.features=['渠道']
  await wait()
  assert.equal(preview.result.value,null)
  calls[2].reject(new Error('样本不足'))
  await nextTick()
  assert.equal(preview.error.value,'样本不足')
  preview.retry.value++
  await wait()
  assert.equal(preview.error.value,'')
  assert.equal(calls.length,4)
  config.value=null
  await nextTick()
  assert.ok(calls[3].signal.aborted)
  assert.equal(preview.loading.value,false)
})

test('分箱和树节点共用样本计数，坏样本率区分零和空箱',()=>{
  const rows=[{分箱:0,分箱标签:'低',样本总数:5,好样本数:4,坏样本数:1,节点编号:3},
    {分箱:1,分箱标签:'中',样本总数:3,好样本数:3,坏样本数:0,节点编号:4},
    {分箱:2,分箱标签:'高',样本总数:0,好样本数:0,坏样本数:0,节点编号:5}]
  const chart=strategyChart(rows,'single')
  assert.deepEqual(chart.xAxis.data,['低','中','高'])
  assert.deepEqual(chart.series.map(s=>s.data),[[4,3,0],[1,0,0],[20,0,null]])
  assert.equal(chart.series[2].semanticRole,'badRate')
  assert.deepEqual(strategyChart(rows,'binary').xAxis.data,['节点 3','节点 4','节点 5'])
})

test('兼容模式的二维预览保留每格坐标，同时按真实区域号合并，空格不生成候选箱',async t=>{
  const scope=effectScope()
  t.after(()=>scope.stop())
  const config=ref({dataset_id:'d',dataset_revision:1,strategy_mode:'pair',features:['评分','额度'],target:'标签',positive_label:1})
  const grid=[
    {分箱:0,二维分箱:0,二维分箱标签:'低分',特征1分箱:0,特征2分箱:0,样本总数:10,好样本数:7,坏样本数:3},
    {分箱:1,二维分箱:0,二维分箱标签:'低分',特征1分箱:0,特征2分箱:1,样本总数:90,好样本数:89,坏样本数:1},
    {分箱:2,二维分箱:-3,特征1分箱:-1,特征2分箱:-1,样本总数:0,好样本数:0,坏样本数:0},
  ]
  const api=async()=>({target_counts:[{有效样本:100,好样本:96,坏样本:4,剔除样本:0}],binning:{two_d:[{rows:grid}]}})
  const state=scope.run(()=>useStrategyPreview(config,api,()=>true))
  await new Promise(resolve=>setTimeout(resolve,300))
  assert.deepEqual(state.result.value.grid,grid)
  const {rows}=state.result.value
  assert.equal(rows.length,1)
  assert.equal(rows[0].分箱标签,'低分')
  assert.equal(rows[0].样本总数,100)
  assert.equal(rows[0].坏样本率,.04)
  assert.equal(rows[0].LIFT值,1)
})

test('旧服务的分箱预览沿用主标签、拟合样本版本和统计值，不生成任务',async t=>{
  const scope=effectScope(),calls=[]
  t.after(()=>scope.stop())
  const config=ref({dataset_id:'d',dataset_revision:2,strategy_mode:'single',features:['额度'],
    label_mode:'overdue',overdue:['MOB1','MOB3'],dpds:[7,30],primary_index:2,overdue_operator:'>=',
    method:'quantile',max_n_bins:4,min_bin_size:1})
  const api=async(path,{body})=>{
    calls.push([path,JSON.parse(body)])
    return {target_counts:[{标签:'MOB3>=7',有效样本:500,好样本:470,坏样本:30,剔除样本:3}],
      binning:{trend:{items:[{labels:[{panels:[{rows:[{分箱:0,样本总数:90,坏样本数:3}]}]}]}]}}}
  }
  const state=scope.run(()=>useStrategyPreview(config,api,()=>true))
  await new Promise(resolve=>setTimeout(resolve,300))
  assert.equal(calls.length,1)
  assert.equal(calls[0][0],'/datasets/d/explore-preview')
  assert.equal(calls[0][1].revision,2)
  assert.deepEqual(calls[0][1].labels.overdue,['MOB3'])
  assert.deepEqual(calls[0][1].labels.dpds,[7])
  assert.equal(calls[0][1].library_params.summary.max_n_bins,4)
  assert.equal(state.result.value.total,500)
  assert.equal(state.result.value.rows[0].坏样本数,3)
})

test('恢复报告时核对字段、参数、标签和批次样本版本',()=>{
  const config={dataset_id:'a',dataset_revision:1,features:['评分'],target:{逾期:{field:'MOB1'}},max_n_bins:5}
  const job={dataset_id:'b',dataset_revision:2,config:{...config,dataset_id:'b',dataset_revision:2,target:{逾期:{field:'MOB1',operator:null,value:null}}}}
  const datasets=[{id:'a',revision:1},{id:'b',revision:2}]
  assert.ok(matchesStrategyJob(job,config,datasets))
  assert.ok(!matchesStrategyJob(job,config,[datasets[0]]))
  for(const diff of [{features:['额度']},{max_n_bins:3},{target:{逾期:{field:'MOB3'}}}]){
    assert.ok(!matchesStrategyJob(job,{...config,...diff},datasets))
  }
})
