import test from 'node:test'
import assert from 'node:assert/strict'
import {comparisonColumns,comparisonPalette,comparisonSlice,curveChart,curveTypes,metricChart,metricValue,sampleChart,trendChart,trendSlice} from '../src/model-comparison.js'
import {contrast} from '../src/theme.js'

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

const curves={
  ...report,models,metrics:[{...auc,percent:true},ks],
  curves:report.performance.map(row=>({
    ...row,ROC:row.AUC==null?[]:[[0,0],[0.5,0.6],[1,1]],KS:[[0,0],[0.4,row.KS],[1,0]],
  })),
}
const selection={axis:'模型',dataset:'训练集',label:'MOB1>7',model:'逻辑回归'}
const type=key=>curveTypes.find(item=>item.key===key)

test('单标签多模型 ROC 同时固定数据集与标签，图例采用全量 AUC，保留原始数值坐标',()=>{
  const source={...curves,labels:curves.labels.slice(0,1)}
  const chart=curveChart(source,type('ROC'),selection)
  assert.equal(chart.xAxis.type,'value')
  assert.equal(chart.yAxis.type,'value')
  assert.equal(chart.xAxis.name,'假阳率')
  assert.equal(chart.yAxis.name,'真阳率')
  assert.deepEqual(chart.series.map(s=>s.name),['逻辑回归  AUC 72.00%','随机森林  AUC 86.00%','随机基线'])
  assert.deepEqual(chart.series[0].data,[[0,0],[0.5,0.6],[1,1]])
  assert.equal(chart.series[0].step,false)
  assert.deepEqual(chart.series[2].data,[[0,0],[1,1]])
  assert.equal(chart.series[2].lineStyle.type,'dashed')
})

test('多标签曲线在同一已拟合模型上按标签对齐，单模型与多模型结果一致',()=>{
  const options={...selection,axis:'标签',dataset:'评估集1 · OOT'}
  const result=source=>curveChart(source,type('KS'),options,name=>name.replace('MOB1','首期'))
  const multi=result(curves)
  const single=result({...curves,models:models.slice(0,1),curves:curves.curves.filter(row=>row.模型==='逻辑回归')})
  assert.deepEqual(multi.series,single.series)
  assert.deepEqual(multi.series.map(s=>s.name),['首期>7  KS 0.00%','首期>3  KS 25.00%'])
  assert.deepEqual(multi.series.map(s=>s.data[1]),[[0.4,0],[0.4,0.25]])
  const forest=curveChart(curves,type('KS'),{...options,model:'随机森林'})
  assert.deepEqual(forest.series.map(s=>s.name),['MOB1>3  KS 22.00%'])
  assert.equal(curveChart(curves,type('ROC'),options).series[0].name,'MOB1>3  AUC 63.00%')
})

test('十种曲线区分阶梯和连续折线，LIFT 不截断，校准单点可见，阈值图例按报告口径',()=>{
  const values={...report.performance[3],平均精确率:0.43,'LIFT@10%':3.5,Brier:0.135,F1:0.71}
  const points=Object.fromEntries(curveTypes.map(({key})=>[key,[[0.1,0.5],[0.5,0.4]]]))
  const source={...curves,metrics:[...curves.metrics,{name:'平均精确率',percent:true},{name:'LIFT@10%'},{name:'Brier'},{name:'F1',percent:true}],
    performance:[values],curves:[{...values,...points,LIFT:[[0.1,3.5],[1,1]],校准:[[0.1,0.15]]}]}
  const charts=Object.fromEntries(curveTypes.map(curve=>[curve.key,curveChart(source,curve,selection)]))
  assert.deepEqual(Object.keys(charts),['ROC','KS','PR','LIFT','增益','校准','准确率','精确率','召回率','F1'])
  assert.deepEqual(Object.keys(charts).filter(key=>charts[key].series[0].step==='start'),['PR','准确率','精确率','召回率','F1'])
  assert.equal(charts.PR.series[0].name,'逻辑回归  AP 43.00%')
  assert.equal(charts.LIFT.yAxis.max,undefined)
  assert.equal(charts.LIFT.series[0].name,'逻辑回归  LIFT@10% 3.5000')
  assert.deepEqual(charts.LIFT.series[1].data,[[0,1],[1,1]])
  assert.equal(charts.校准.series[0].name,'逻辑回归  Brier 0.1350')
  assert.equal(charts.校准.series[0].showSymbol,true)
  assert.equal(charts.增益.series[0].name,'逻辑回归')
  assert.equal(charts.F1.series[0].name,'逻辑回归  F1 71.00%')
  assert.equal(charts.F1.xAxis.name,'判坏阈值')
})

test('旧报告、空曲线、无有效组合时不单独绘制基线',()=>{
  assert.equal(curveChart({...curves,curves:undefined},type('ROC'),selection),null)
  assert.equal(curveChart(curves,type('ROC'),{...selection,dataset:'评估集1 · OOT'}),null)
  assert.equal(curveChart(curves,type('PR'),selection),null)
})

const point={模型:'逻辑回归',数据集:'训练集',标签:'MOB1>7',维度:'时间',分组:null,期间:'2026-01',AUC:0.72,KS:0.38,PSI:0.03}
const trends={...curves,trends:[
  {...point,期间:'2026-03',AUC:0.68},
  {...point,期间:'（缺失）',AUC:0.96},
  {...point,期间:'2026-02',AUC:null,KS:0,PSI:null},
  point,
  {...point,模型:'随机森林',AUC:0.71},
  {...point,数据集:'评估集1 · OOT',AUC:0.63},
  {...point,维度:'分组',分组:'线上',期间:null,AUC:0.64},
  {...point,维度:'分组',分组:'线下',期间:null,AUC:null},
  {...point,维度:'分组',分组:'线上',期间:null,标签:'MOB1>3',AUC:0.77},
  {...point,维度:'分组',分组:'线上',期间:null,模型:'随机森林',AUC:0.82},
  {...point,维度:'分组时间',分组:'线上',期间:'2026-01',AUC:0.64},
  {...point,维度:'分组时间',分组:'线下',期间:'2026-02',AUC:0.55},
  {...point,维度:'分组时间',分组:'线上',期间:'2026-03',AUC:0.58},
]}

test('按时间比较同一评估标签下各模型，期间排序、空值断点、单类 KS 和缺失日期独立保留',()=>{
  const slice=trendSlice(trends,selection)
  assert.deepEqual(slice.dimensions,['时间','分组','分组时间'])
  assert.deepEqual(slice.rows.map(row=>row.期间),['2026-01','2026-01','2026-02','2026-03','（缺失）'])
  const chart=trendChart(slice,auc)
  assert.deepEqual(chart.xAxis.data,['2026-01','2026-02','2026-03'])
  assert.deepEqual(chart.series.map(s=>s.data),[[0.72,null,0.68],[0.71,null,null]])
  assert.ok(chart.series.every(s=>s.type==='line'&&s.showSymbol&&s.connectNulls===false))
  assert.deepEqual(trendChart(slice,ks).series[0].data,[0.38,0,0.38])
  assert.deepEqual(trendChart(slice,{name:'PSI'}).series[0].data,[0.03,null,0.03])
  assert.equal(trendChart(slice,{name:'空指标'}),null)
  assert.equal(trends.trends[0].期间,'2026-03')
})

test('分组柱图固定模型后按标签原名取值，保留无值分组',()=>{
  const slice=trendSlice(trends,{...selection,axis:'标签',dimension:'分组'})
  const chart=trendChart(slice,auc,label=>label.replace('MOB1','首期'))
  assert.deepEqual(chart.xAxis.data,['线上','线下'])
  assert.deepEqual(chart.series.map(s=>s.name),['首期>7','首期>3'])
  assert.deepEqual(chart.series.map(s=>s.data),[[0.64,null],[0.77,null]])
  assert.ok(chart.series.every(s=>s.type==='bar'))
})

test('分组内时间按所选分组取数，跨组缺失期间留空，切换到只有一期的数据集时仍可查看',()=>{
  const scoped={...selection,dimension:'分组时间',group:'线上'}
  const first=trendSlice(trends,scoped)
  assert.deepEqual(first.groups,['线上','线下'])
  assert.equal(first.rows.length,2)
  assert.deepEqual(trendChart(first,auc).series[0].data,[0.64,null,0.58])
  assert.deepEqual(trendChart(trendSlice(trends,{...scoped,group:'线下'}),auc).series[0].data,[null,0.55,null])
  const oot=trendSlice(trends,{...scoped,dataset:'评估集1 · OOT'})
  assert.equal(oot.dimension,'时间')
  const item=trendChart(oot,auc).series[0]
  assert.deepEqual(item.data,[0.63])
  assert.ok(item.showSymbol)
  assert.deepEqual(trendSlice(curves,selection).dimensions,[])
})

test('深浅色背景下六个模型均有不同线型和可辨色，曲线缺项时颜色仍与趋势及指标图一致',()=>{
  for(const surface of ['#ffffff','#151d31']){
    const colors=comparisonPalette(6,surface)
    assert.equal(new Set(colors).size,6)
    assert.ok(colors.every(color=>contrast(color,surface)>=4.5))
    assert.deepEqual(comparisonPalette(10,surface).slice(0,6),colors)
    const source={...trends,models:Array.from({length:6},(_,i)=>models[i]||{模型:'模型'+i})}
    const time=trendChart(trendSlice(source,selection),ks,String,colors)
    assert.equal(new Set(time.series.map(s=>String(s.lineStyle.type))).size,6)
    assert.equal(new Set(time.series.map(s=>s.symbol)).size,6)
    const missing={...source,curves:source.curves.filter(row=>row.模型!=='逻辑回归')}
    const roc=curveChart(missing,type('ROC'),selection,String,colors)
    const bar=metricChart(comparisonSlice(source,'数据集',selection.label),source.models,ks,String,colors)
    assert.equal(roc.series[0].lineStyle.color,colors[1])
    assert.equal(time.series[1].lineStyle.color,colors[1])
    assert.equal(bar.series[1].itemStyle.color,colors[1])
  }
})
