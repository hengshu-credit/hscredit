import test from 'node:test'
import assert from 'node:assert/strict'
import {ref} from 'vue'
import {useExploration} from '../src/exploration.js'
import {fieldSummaryColumns,fieldSummaryTable,distributionOption,summaryRows} from '../src/exploration-chart.js'
import {overdueLabels,displayReportLabel} from '../src/field-labels.js'

test('数据管理切换多标签时只固定一列特征名，字典和各标签的指标键保持不变',()=>{
  const field={key:'统计详情 / 特征名',label:'特征名'}
  const name={key:'统计详情 / 中文名称',label:'中文名称'}
  const details={label:'统计详情',children:[field,name]}
  const labels=['MOB1@7','MOB1@3'].map(label=>({label,children:[{key:label+' / KS',label:'KS'}]}))
  const groups=fieldSummaryColumns({summary_columns:[details,...labels]})
  assert.deepEqual(groups,[{key:field.key,label:'字段',fixed:'left'},{label:'统计详情',children:[name]},...labels])
  assert.deepEqual(details.children,[field,name])
  const flat=fieldSummaryColumns({summary:[{特征名:'score',样本数:100}]})
  assert.deepEqual(flat.map(col=>col.key),['特征名','样本数'])
})

test('基础字段统计的多级和扁平表头统一展示逾期条件，取值仍按原始字段键',()=>{
  const labels=overdueLabels({overdue:['MOB1'],dpds:[7]})
  const label=text=>displayReportLabel(text,labels)
  const summary=[{特征名:'loan_amt','MOB1@7 / IV':0.23}]
  const summary_columns=[{label:'MOB1@7',children:[{key:'MOB1@7 / IV',label:'IV'}]}]
  const grouped=fieldSummaryTable({summary,summary_columns},['loan_amt'],label)
  assert.equal(grouped.columns[1].label,'MOB1 > 7')
  assert.equal(grouped.rows[0][grouped.columns[1].children[0].key],0.23)
  assert.equal(summary_columns[0].label,'MOB1@7')
  const flat=fieldSummaryTable({summary},['loan_amt'],label)
  assert.deepEqual(flat.columns[1],{key:'MOB1@7 / IV',label:'MOB1 > 7 / IV'})
})

test('时间分布按服务端顺序画折线，坐标轴标签与滑块空间分离',()=>{
  const option=distributionOption({kind:'date',distribution:[{'区间':'2025-01','样本数':2},{'区间':'2025-02','样本数':0}]})
  assert.deepEqual(option.series[0].data,[2,0])
  assert.equal(option.series[0].type,'line')
  assert.equal(distributionOption({kind:'numeric'}).series[0].type,'bar')
  const slider=option.dataZoom[1]
  const labelHeight=option.xAxis.axisLabel.width*Math.sin(option.xAxis.axisLabel.rotate*Math.PI/180)+20+option.xAxis.axisLabel.margin
  assert.ok(option.grid.bottom-labelHeight>slider.bottom+slider.height)
})

test('字段统计完整读取已计算的 summary 行，保留时间、缺失值与原始精度',()=>{
  const row={'特征名':'日期','字段类型':'datetime','样本数':1234567,'最小值':'2023-12-15 09:10:02','平均值':52.466612345,'KS':null,'分布占比':{'一月':.3,'二月':.7}}
  const result={summary:[{'特征名':'其他','样本数':9},row],summary_columns:Object.keys(row).map(key=>({key,label:key}))}
  const rows=summaryRows(result,'日期')
  assert.deepEqual(Object.fromEntries(rows.map(r=>[r.name,r.value])),Object.fromEntries(Object.entries(row).filter(([key])=>key!=='特征名')))
  assert.equal(rows.find(r=>r.name==='分布占比').value,row['分布占比'])
  assert.deepEqual(summaryRows(result,'标签'),[])
})

test('字段按分析轴排列，首列固定字段名，多标签分别使用原始指标键',()=>{
  const result={summary_columns:[{label:'统计详情',children:[{key:'f',label:'特征名'},{key:'n',label:'缺失数'}]},
    ...['A','B'].map(label=>({label,children:[{key:label+'/IV',label:'IV'}]}))],
    summary:[{f:'x',n:0,'A/IV':.1,'B/IV':null},{f:'y',n:10,'A/IV':0,'B/IV':.3}]}
  const table=fieldSummaryTable(result,['y','x'])
  assert.deepEqual(table.columns[0],{key:'f',label:'字段',fixed:'left'})
  assert.deepEqual(table.columns[1].children,[{key:'n',label:'缺失数'}])
  assert.deepEqual(table.columns.slice(2).map(c=>c.children[0].key),['A/IV','B/IV'])
  assert.deepEqual(table.rows,[result.summary[1],result.summary[0]])
})
test('多标签 summary 按原有分组展示，不混淆两个标签的指标',()=>{
  const result={summary:[{'统计详情 / 特征名':'评分','统计详情 / 缺失率':.1,'标签A / KS':.25,'标签B / KS':.4}],summary_columns:[{label:'统计详情',children:[{key:'统计详情 / 特征名',label:'特征名'},{key:'统计详情 / 缺失率',label:'缺失率'}]},{label:'标签A',children:[{key:'标签A / KS',label:'KS'}]},{label:'标签B',children:[{key:'标签B / KS',label:'KS'}]}]}
  assert.deepEqual(summaryRows(result,'评分'),[{group:'统计详情',name:'缺失率',value:.1},{group:'标签A',name:'KS',value:.25},{group:'标签B',name:'KS',value:.4}])
})

test('修改汇总频率仅使图表失效，并提交新的频率而不复用旧任务',async()=>{
  const config=ref({dataset_id:'source',dataset_revision:1,feature:'日期',bins:20,freq:'M',targets:[],positive_labels:{}})
  const requests=[],stored=new Map()
  const api=async(path,options)=>{
    if(path==='/jobs'){
      const body=JSON.parse(options.body),id=String(requests.length+1)
      requests.push(body);stored.set(id,{config:body,result:{exploration:{feature:'日期',freq:body.freq}}});return {id}
    }
    return stored.get(path.split('/').at(-1))
  }
  const state=useExploration({config,api,refresh:async()=>{},onError:message=>assert.fail(message),clearError:()=>{}})
  await state.load();await state.settle([{id:'1',status:'成功'}])
  assert.equal(state.chartsCurrent.value,true)
  config.value.freq='D'
  assert.equal(state.chartsCurrent.value,false)
  assert.equal(state.summaryCurrent.value,true)
  await state.load();await state.settle([{id:'2',status:'成功'}])
  assert.deepEqual(requests.map(r=>r.freq),['M','D'])
  assert.equal(state.eda.value.freq,'D')
  config.value.features=['日期']
  config.value.axis_options={'日期':{freq:'W'}}
  assert.equal(state.chartsCurrent.value,false)
  await state.load()
  stored.get('3').config.axis_options={'日期':{bins:null,freq:'W',top_n:null}}
  await state.settle([{id:'3',status:'成功'}])
  assert.equal(state.chartsCurrent.value,true)
})

test('时间分组可单独改用频率、格式或原值，报告跟随变更且复用概况',async()=>{
  const config=ref({dataset_id:'source',workflow:true,features:['金额'],group:'放款时间',group_time:'M',freq:'D'})
  const requests=[]
  const api=async(path,options)=>{
    if(path==='/jobs')return {id:String(requests.push(JSON.parse(options.body)))}
    return {config:requests[Number(path.split('/').at(-1))-1],result:{exploration:{}}}
  }
  const state=useExploration({config,api,refresh:async()=>{},onError:message=>assert.fail(message),clearError:()=>{}})
  for(const value of ['M','2W','%m月',null]){
    config.value.group_time=value
    assert.equal(state.chartsCurrent.value,false)
    if(requests.length)assert.equal(state.summaryCurrent.value,true)
    await state.load()
    await state.settle([{id:String(requests.length),status:'成功'}])
    assert.equal(state.chartsCurrent.value,true)
  }
  assert.deepEqual(requests.map(r=>[r.freq,r.group_time]),[['D','M'],['D','2W'],['D','%m月'],['D',null]])
  delete config.value.group_time
  assert.equal(state.chartsCurrent.value,true)
})
