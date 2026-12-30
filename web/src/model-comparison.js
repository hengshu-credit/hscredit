import {distributionAxes} from './chart-labels.js'
import {profileValue} from './column-profile.js'

// 数据集和标签使用服务端原名对齐。即使字典把不同字段展示成同一名称，也不能合并。
export function comparisonSlice(report,axis,label,dataset){
  const byLabel=axis==='标签'
  const categories=(byLabel?report.labels:report.datasets).map(row=>row[axis])
  const rows=report.performance.filter(row=>byLabel?row.数据集===dataset:row.标签===label)
  const order=new Map(categories.map((value,index)=>[value,index]))
  rows.sort((a,b)=>order.get(a[axis])-order.get(b[axis]))
  return {axis,categories,rows}
}

export function metricValue(metric,value){
  if(!Number.isFinite(value))return '—'
  return metric.percent?(100*value).toFixed(2)+'%':value.toFixed(4)
}

const widths={模型:152,标识:160,数据集:184,标签:156,训练标签:156,来源:184,验证方式:156,分组:152,主要特征:300,模型参数:320,坏样本定义:280}
export function comparisonColumns(keys){
  return [...new Set(keys)].map((key,i)=>({
    key,label:key,minWidth:widths[key]||Math.max(100,48+key.length*13),fixed:i===0?'left':undefined,
  }))
}

function axes(labels){
  const axes=distributionAxes(labels)
  if(labels.length<=8)delete axes.dataZoom
  else for(const zoom of axes.dataZoom)Object.assign(zoom,{startValue:0,endValue:7})
  return {...axes,animation:false,legend:{type:'scroll',top:0},tooltip:{trigger:'axis',axisPointer:{type:'shadow'}}}
}
const percentTick=v=>Number((v*100).toFixed(4))+'%'

export function metricChart(slice,models,metric,display){
  const {axis,categories,rows}=slice
  // 逐模型对齐每个口径。保留单类 KS 的 0，缺失指标在图中留空。
  const series=models.map(({模型:name})=>{
    const values=new Map(rows.filter(row=>row.模型===name).map(row=>[row[axis],row[metric.name]]))
    return {name,type:'bar',barMaxWidth:60,data:categories.map(key=>values.get(key)??null),
      tooltip:{valueFormatter:value=>metricValue(metric,value)}}
  })
  return {
    ...axes(categories.map(display)),series,
    yAxis:{type:'value',name:metric.name,splitLine:{show:true},axisLabel:metric.percent?{formatter:percentTick}:{}},
  }
}

export function sampleChart(rows,labels){
  const volume=(name,key)=>({
    name,type:'bar',barMaxWidth:64,stack:'样本数',data:rows.map(row=>row[key]),
    ...(key==='排除样本数'?{itemStyle:{opacity:0.35}}:{}),
    tooltip:{valueFormatter:value=>profileValue(key,value)},
  })
  return {
    ...axes(labels),
    yAxis:[{type:'value',name:'样本数',minInterval:1},{type:'value',name:'坏样本率',min:0,axisLabel:{formatter:percentTick}}],
    series:[volume('好样本','好样本数'),volume('坏样本','坏样本数'),volume('排除样本','排除样本数'),{
      name:'坏样本率',type:'line',semanticRole:'badRate',yAxisIndex:1,symbolSize:7,
      data:rows.map(row=>row.坏样本率),tooltip:{valueFormatter:value=>profileValue('坏样本率',value)},
    }],
  }
}
