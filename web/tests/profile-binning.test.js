import assert from 'node:assert/strict'
import test from 'node:test'
import {effectScope,nextTick,ref} from 'vue'
import {profileBinChart,profileBinRows,profilePath,useBinSettings} from '../src/profile-binning.js'

test('图和表共用箱号、顺序和有效样本，按坏率排序后仍能对照原区间',()=>{
  const source=[
    {分箱标签:'[-inf, 2.5)',样本总数:6,好样本数:3,坏样本数:3,坏样本率:0.5},
    {分箱标签:'[2.5, 3.5)',样本总数:3298,好样本数:2674,坏样本数:624,坏样本率:624/3298},
    {分箱标签:'[3.5, +inf)',样本总数:0,好样本数:0,坏样本数:0,坏样本率:null},
    {分箱标签:'缺失值',样本总数:20,好样本数:16,坏样本数:4,坏样本率:0.2},
  ]
  const rows=profileBinRows(source,{prop:'坏样本率',order:'ascending'})
  assert.deepEqual(rows.map(row=>row.分箱标签),['#2  [2.5, 3.5)','#4  缺失值','#1  [-inf, 2.5)','#3  [3.5, +inf)'])
  const chart=profileBinChart(rows,15)
  assert.deepEqual(chart.xAxis.data,['#2','#4','#1','#3'])
  assert.equal(chart.xAxis.axisLabel.interval,0)
  assert.equal(chart.dataZoom,undefined)
  assert.deepEqual(chart.series[0].data,[2674,16,3,0])
  assert.deepEqual(chart.series[1].data,[624,4,3,0])
  assert.deepEqual(chart.series[2].data,[100*624/3298,20,50,null])
  assert.equal(source[0].分箱标签,'[-inf, 2.5)')
})

test('省略数值区间的浮点尾数，保留邻近切点和真实类别名',()=>{
  const label='[505.84000000000003, 525.9)'
  const inputs=[{分箱标签:label}]
  assert.equal(profileBinRows(inputs,null,'numeric')[0].分箱标签,'#1  [505.84, 525.9)')
  assert.equal(profileBinRows(inputs,null,'category')[0].分箱标签,'#1  '+label)
  const near='[505.84, 505.84000000000003)'
  assert.equal(profileBinRows([{分箱标签:near}],null,'numeric')[0].分箱标签,'#1  '+near)
})

test('大量分箱按容器容量显示，首列按真实箱序而非区间字符串排序',()=>{
  const rows=profileBinRows(Array.from({length:25},(_,i)=>({分箱标签:String(i)})),{prop:'分箱标签',order:'descending'})
  assert.equal(rows[0].箱号,'#25')
  assert.equal(rows.at(-1).箱号,'#1')
  const chart=profileBinChart(rows,12)
  for(const zoom of chart.dataZoom){
    assert.equal(zoom.startValue,0)
    assert.equal(zoom.endValue,11)
    assert.equal(zoom.maxValueSpan,11)
  }
})

test('字段请求绑定数据版本，只有允许调节的分箱方法传入分箱数',()=>{
  const dataset={id:'source',revision:4}
  const path=profilePath(dataset,'score + %')
  assert.equal(path,'/datasets/source/column-profile?column=score+%2B+%25&revision=4')
  assert.equal(profilePath(dataset,'score + %',{method:'auto',canSetCount:false,max_n_bins:12}),path+'&method=auto')
  assert.equal(profilePath(dataset,'score + %',{method:'uniform',canSetCount:true,max_n_bins:6}),path+'&method=uniform&max_n_bins=6')
})

test('连续修改只应用最新结果，异常可重试或恢复，关闭后不再更新',async t=>{
  t.mock.timers.enable({apis:['setTimeout']})
  const scope=effectScope(),calls=[]
  t.after(()=>scope.stop())
  const settings=ref({method:'quantile',max_n_bins:10,min:2,max:100,methods:[{value:'quantile'},{value:'uniform'}]})
  const api=(options,signal)=>new Promise((resolve,reject)=>calls.push({options,signal,resolve,reject}))
  const editor=scope.run(()=>useBinSettings(()=>settings.value,api,data=>settings.value=data))
  const flush=async()=>{await nextTick();t.mock.timers.tick(300)}
  editor.method.value='uniform'
  await nextTick()
  editor.count.value=6
  await flush()
  assert.equal(calls.length,1)
  assert.deepEqual(calls[0].options,{method:'uniform',max_n_bins:6,canSetCount:true})
  editor.count.value=5
  await flush()
  assert.equal(calls[0].signal.aborted,true)
  calls[1].resolve({...settings.value,...calls[1].options})
  await nextTick()
  calls[0].resolve({...settings.value,...calls[0].options})
  await nextTick()
  assert.equal(settings.value.max_n_bins,5)
  assert.equal(editor.busy.value,false)
  editor.count.value=101
  await flush()
  assert.equal(calls.length,2)
  assert.match(editor.error.value,/2 到 100/)
  editor.count.value=8
  await flush()
  calls[2].reject(Error('分箱失败'))
  await nextTick()
  assert.equal(editor.error.value,'分箱失败')
  editor.reload()
  await flush()
  editor.reset()
  await flush()
  assert.equal(calls[3].signal.aborted,true)
  assert.equal(editor.count.value,5)
  assert.equal(editor.error.value,'')
  editor.count.value=10
  await flush()
  scope.stop()
  assert.equal(calls[4].signal.aborted,true)
})
