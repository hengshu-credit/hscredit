import {distributionAxes,tooltipText} from './chart-labels.js'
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

const coverage='高风险样本累计占比'
export const curveTypes=[
  {key:'ROC',x:'假阳率',y:'真阳率',metric:'AUC',baseline:'随机基线'},
  {key:'KS',x:coverage,y:'好坏样本累计分布绝对差',metric:'KS'},
  {key:'PR',x:'召回率',y:'精确率',metric:'平均精确率',short:'AP',step:true},
  {key:'LIFT',x:coverage,y:'累计 LIFT（倍）',metric:'LIFT@10%',baseline:'随机基线'},
  {key:'增益',title:'累计增益',x:coverage,y:'累计坏样本捕获率',baseline:'随机基线'},
  {key:'校准',x:'平均预测坏样本概率',y:'实际坏样本率',metric:'Brier',baseline:'理想校准'},
  ...['准确率','精确率','召回率','F1'].map(key=>({key,x:'判坏阈值',y:key,metric:key,threshold:true,step:true})),
]

// 绑定真实的曲线坐标和完整样本上计算的指标。各系列的横坐标独立，不能按点的序号对齐。
export function curveChart(report,curve,{axis,dataset,label,model},display=String){
  const byLabel=axis==='标签'
  const selected=row=>row.数据集===dataset&&(byLabel?row.模型===model:row.标签===label)
  const points=new Map((report.curves||[]).filter(selected).map(row=>[row[axis],row[curve.key]]))
  const scores=new Map(report.performance.filter(selected).map(row=>[row[axis],row[curve.metric]]))
  const metric=report.metrics.find(item=>item.name===curve.metric)
  const series=[]
  for(const item of byLabel?report.labels:report.models){
    const key=item[axis],data=points.get(key)
    if(!data?.length)continue
    const value=scores.get(key)
    const score=metric&&Number.isFinite(value)?'  '+(curve.short||curve.metric)+' '+metricValue(metric,value):''
    series.push({
      name:display(key)+score,type:'line',data,step:curve.step?'start':false,
      showSymbol:curve.key==='校准'||data.length===1,symbol:'circle',symbolSize:6,
      lineStyle:{width:2},emphasis:{focus:'series'},
    })
  }
  if(!series.length)return null
  const lift=curve.key==='LIFT'
  if(curve.baseline)series.push({
    name:curve.baseline,type:'line',data:[[0,lift?1:0],[1,1]],z:1,silent:true,showSymbol:false,
    lineStyle:{type:'dashed',width:1.5,opacity:0.65},tooltip:{show:false},
  })
  const axisOptions={type:'value',min:0,max:1,splitLine:{show:true},axisLabel:{formatter:percentTick}}
  return {
    animation:false,legend:{type:'scroll',top:0},series,
    xAxis:{...axisOptions,name:curve.x,nameLocation:'middle',...(curve.threshold?{axisLabel:{}}:{})},
    yAxis:{...axisOptions,name:curve.y,...(lift?{max:undefined,axisLabel:{}}:{})},
    tooltip:{trigger:'axis',axisPointer:{snap:true},formatter:items=>tooltipText(items.map(({seriesName,value:[x,y]})=>{
      const xText=curve.threshold?x.toFixed(4):percentTick(x)
      const yText=lift?y.toFixed(4):percentTick(y)
      return seriesName+'\n'+curve.x+' '+xText+' · '+curve.y+' '+yText
    }).join('\n'))},
  }
}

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
