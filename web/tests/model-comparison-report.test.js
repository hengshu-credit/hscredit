import test from 'node:test'
import assert from 'node:assert/strict'
import {comparisonColumns,comparisonSlice,metricChart,metricValue,sampleChart} from '../src/model-comparison.js'

const models=[{模型:'逻辑回归'},{模型:'随机森林'}]
const report={
  datasets:[{数据集:'训练集'},{数据集:'评估集1 · OOT'}],
  labels:[{标签:'MOB1>7'},{标签:'MOB1>3'}],
  performance:[
    {模型:'逻辑回归',数据集:'评估集1 · OOT',标签:'MOB1>7',KS:0,AUC:null},
    {模型:'随机森林',数据集:'评估集1 · OOT',标签:'MOB1>3',KS:0.22,AUC:0.61},
    {模型:'逻辑回归',数据集:'评估集1 · OOT',标签:'MOB1>3',KS:0.25,AUC:0.63},
    {模型:'逻辑回归',数据集:'训练集',标签:'MOB1>7',KS:0.38,AUC:0.72},
    {模型:'随机森林',数据集:'训练集',标签:'MOB1>7',KS:0.6,AUC:0.86},
  ],
}
const ks={name:'KS',percent:true},auc={name:'AUC',percent:false}

test('按数据集对比固定标签，与模型选择顺序对齐，单类 KS 保留 0，缺失口径留空',()=>{
  const slice=comparisonSlice(report,'数据集','MOB1>7','训练集')
  assert.deepEqual(slice.rows.map(row=>row.KS),[0.38,0.6,0])
  assert.equal(report.performance[0].KS,0)
  const chart=metricChart(slice,models,ks,name=>name.replace('OOT','12月'))
  assert.deepEqual(chart.xAxis.data,['训练集','评估集1 · 12月'])
  assert.deepEqual(chart.series.map(s=>s.name),['逻辑回归','随机森林'])
  assert.deepEqual(chart.series.map(s=>s.data),[[0.38,0],[0.6,null]])
  assert.equal(chart.series[0].tooltip.valueFormatter(0.38),'38.00%')
  assert.equal(chart.yAxis.axisLabel.formatter(0.6),'60%')
  assert.deepEqual(metricChart(slice,models,auc,String).series[0].data,[0.72,null])
})

test('按标签对比固定数据集，使用标签原名取值，不按字典展示名合并',()=>{
  const slice=comparisonSlice(report,'标签','MOB1>7','评估集1 · OOT')
  assert.deepEqual(slice.rows.map(row=>row.AUC),[null,0.61,0.63])
  const chart=metricChart(slice,models,auc,()=>'首期逾期')
  assert.deepEqual(chart.xAxis.data,['首期逾期','首期逾期'])
  assert.deepEqual(chart.series.map(s=>s.data),[[null,0.63],[null,0.61]])
  assert.equal(chart.series[1].tooltip.valueFormatter(0.61),'0.6100')
  assert.equal(metricValue(auc,null),'—')
})

test('单标签及扩展指标直接读取报告定义，当前指标在明细表只出现一次',()=>{
  const metric={name:'LIFT@10%',percent:false}
  const source={datasets:[{数据集:'训练集'}],labels:[{标签:'FPD'}],
    performance:models.map((model,i)=>({...model,数据集:'训练集',标签:'FPD','LIFT@10%':2+i}))}
  const chart=metricChart(comparisonSlice(source,'数据集','FPD'),models,metric,String)
  assert.deepEqual(chart.series.map(s=>s.data),[[2],[3]])
  assert.equal(chart.series[1].tooltip.valueFormatter(3),'3.0000')
  const columns=comparisonColumns(['模型','数据集',metric.name,'AUC',metric.name])
  assert.deepEqual(columns.map(c=>c.key),['模型','数据集','LIFT@10%','AUC'])
  assert.equal(columns[0].fixed,'left')
})

test('样本分布保留排除样本和空坏率，多月份可缩放',()=>{
  const labels=Array.from({length:12},(_,i)=>'月份'+(i+1))
  const rows=labels.map((_,i)=>({好样本数:8,坏样本数:2,排除样本数:i,坏样本率:0.2}))
  rows[0]={好样本数:0,坏样本数:0,排除样本数:3,坏样本率:null}
  const chart=sampleChart(rows,labels)
  assert.ok(chart.dataZoom.some(zoom=>zoom.type==='slider'))
  assert.deepEqual(chart.series.map(s=>s.data[0]),[0,0,3,null])
  assert.deepEqual(chart.series.map(s=>s.data[1]),[8,2,1,0.2])
  assert.equal(chart.series[3].tooltip.valueFormatter(0.2),'20.00%')
})
