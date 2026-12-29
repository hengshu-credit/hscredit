import test from 'node:test'
import assert from 'node:assert/strict'
import {effectScope,ref} from 'vue'
import {useFieldPreview} from '../src/exploration.js'
import {fieldSummaryTable} from '../src/exploration-chart.js'
import {distributionView,groupedDistributionRows,groupedFieldTable,groupOverview} from '../src/grouped-distribution.js'

const dist={
  feature:'评分',kind:'numeric',valid:6,missing:4,unique:4,
  distribution:[{区间:'低',样本数:2,坏样本:1},{区间:'中',样本数:1,坏样本:0},{区间:'高',样本数:3,坏样本:1}],
  group_distributions:[
    {name:'9月',valid:0,missing:3,unique:0,counts:[],five_number:[]},
    {name:'10月',valid:2,missing:0,unique:2,counts:[[0,1,1],[1,1,0]],five_number:[1,1.25,1.5,1.75,2]},
    {name:'11月',valid:4,missing:1,unique:3,counts:[[0,1,0],[2,3,1]],five_number:[1,2.5,3,3.5,5]},
  ],
  by_group:[{分组标签:'9月',样本数:3,有效数:0,均值:null},{分组标签:'10月',样本数:2,有效数:2,均值:1.5},{分组标签:'11月',样本数:5,有效数:4,均值:3}],
  group_total:{样本数:10,有效数:6,缺失数:4,均值:2.5},
}

test('分组直方图使用相同区间，保留全空组；单组和合计沿用好坏样本与坏样本率',()=>{
  const bars=distributionView(dist,'bar').option
  assert.deepEqual(bars.xAxis.data,['低','中','高'])
  assert.deepEqual(bars.series.map(s=>[s.name,s.data]),[['9月',[0,0,0]],['10月',[1,1,0]],['11月',[1,0,3]]])
  const selected=distributionView(dist,'bar',{},'11月')
  assert.equal(selected.dist.valid,4)
  assert.equal(selected.dist.missing,1)
  assert.deepEqual(selected.option.series.map(s=>s.data),[[1,0,2],[0,0,1],[0,null,100/3]])
  assert.deepEqual(distributionView(dist,'bar',{},-2).option.series[2].data,[50,0,100/3])
  assert.deepEqual(groupOverview(dist).at(-1),{分组标签:'合计',样本数:10,有效数:6,缺失数:4,均值:2.5})
})

test('分组时间趋势、累计曲线、箱线图与频数条形图分别保留缺口和组内口径',()=>{
  const time=distributionView({...dist,kind:'date'},'line')
  assert.equal(time.option.series[1].type,'line')
  assert.deepEqual(time.option.series[2].data,[1,0,3])
  const lines=distributionView(dist,'cumulative').option.series
  assert.deepEqual(lines.map(line=>line.data),[[null,null,null],[50,100,100],[25,25,100]])
  const box=distributionView(dist,'box',{horizontal:true}).option
  assert.deepEqual(box.yAxis.data,['9月','10月','11月'])
  assert.deepEqual(box.series[0].data[2].value,[1,2.5,3,3.5,5])
  assert.deepEqual(distributionView({...dist,kind:'category'},'rank').option.series[1].data,[1,1,0])
})

test('分布表按组补零、按区间合计，不平均各组占比或坏样本率',()=>{
  const rows=distributionView(dist,'table').rows
  assert.equal(rows.length,16)
  assert.deepEqual(rows.filter(r=>r.区间==='合计').map(r=>[r.分组标签,r.样本数,r.组内占比,r.坏样本率]),
    [['9月',0,null,null],['10月',2,1,.5],['11月',4,1,.25],['合计',6,1,2/6]])
  assert.deepEqual(rows.filter(r=>r.区间==='低').map(r=>r.组内占比),[null,1/2,1/4,2/6])
  assert.deepEqual(distributionView(dist,'table',{},'10月').rows,rows.slice(4,8))
  assert.deepEqual(distributionView(dist,'table',{},-2).rows,rows.slice(-4))
})

test('分类占比图与布尔分布隐藏零值时不改变原始桶序号，真实合计值与统计合计可区分',()=>{
  const item={kind:'boolean',distribution:[{区间:'真',样本数:2},{区间:'假',样本数:0},{区间:'缺失',样本数:1}],
    group_distributions:[{name:'合计',counts:[[0,2]]},{name:'',counts:[[2,1]]}]}
  const pie=distributionView(item,'pie',{showEmpty:false})
  assert.deepEqual(pie.pieLabels,['合计（原值）','（空字符串）'])
  assert.deepEqual(pie.option.series[1].data,[{name:'真',value:0},{name:'缺失',value:1}])
  assert.deepEqual(distributionView(item,'table',{showEmpty:false}).rows.filter(r=>r.区间==='合计').map(r=>r.样本数),[2,1,3])
  const plain=distributionView({kind:'boolean',distribution:item.distribution},'table',{showEmpty:false})
  assert.deepEqual(plain.rows.map(r=>r.区间),['真','缺失'])
})

test('高基数组合仅展开图表当前页，大表保留非空区间以及每组和全部合计',()=>{
  const distribution=Array.from({length:1000},(_,i)=>({区间:String(i),样本数:i<512?1:0}))
  const group_distributions=Array.from({length:512},(_,i)=>({name:String(i),counts:[[i,1]]}))
  const big={kind:'date',distribution,group_distributions}
  const last=distributionView(big,'line',{},-1,64)
  assert.equal(last.pages,64)
  assert.equal(last.option.series.at(-1).name,'511')
  assert.equal(last.option.series.at(-1).data[511],1)
  const rows=groupedDistributionRows(big)
  assert.equal(rows.length,512*2+1000+1)
  assert.equal(rows.at(-1).样本数,512)
})

test('基础统计按所选轴和分组依次展示，合计复用全体原始行的唯一值数和多标签指标',()=>{
  const data={summary_columns:[{label:'统计详情',children:[{key:'f',label:'特征名'},{key:'u',label:'唯一值数'}]},
    {label:'标签甲',children:[{key:'a',label:'IV'}]},{label:'标签乙',children:[{key:'b',label:'IV'}]}],
    summary:[{f:'x',u:3,a:.13,b:.23},{f:'y',u:5,a:.2,b:.1}]}
  const groups=['A','B'].map(name=>({name,summary:[{f:'x',u:2,a:null,b:0},{f:'y',u:4,a:.9,b:.8}]}))
  const {columns,rows}=groupedFieldTable(fieldSummaryTable(data,['y','x']),groups)
  assert.deepEqual(columns.slice(0,2).map(c=>c.label),['字段','分组标签'])
  assert.deepEqual(rows.map(row=>[row.f,row.分组标签,row.u]),[['y','A',4],['y','B',4],['y','合计',5],['x','A',2],['x','B',2],['x','合计',3]])
  assert.deepEqual(rows.at(-1),{...data.summary[0],分组标签:'合计'})
})

test('旧分组任务按原数据版本补取预览，不创建任务或修改历史结果',async t=>{
  const scope=effectScope()
  t.after(()=>scope.stop())
  const request=ref({path:'/datasets/a/explore-preview',datasetId:'a',body:{features:['评分'],revision:3,group:'日期',group_time:'M'}})
  const completed=ref({job:{datasetId:'b',revision:2,name:'对照样本'},interaction:{distributions:[{by_group:[]}]}})
  const calls=[]
  const state=scope.run(()=>useFieldPreview({request,completed,api:async(path,options)=>{
    calls.push([path,JSON.parse(options.body)])
    return {distributions:[dist]}
  }}))
  await new Promise(resolve=>setTimeout(resolve,150))
  assert.deepEqual(calls,[['/datasets/b/explore-preview',{features:['评分'],revision:2,group:'日期',group_time:'M'}]])
  assert.equal(state.view.value.interaction.distributions[0],dist)
  assert.equal(completed.value.interaction.distributions[0].group_distributions,undefined)
})
