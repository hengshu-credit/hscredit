import {distributionAxes,tooltipText} from './chart-labels.js'
import {seriesPalette} from './chart-palette.js'
import {profileValue} from './column-profile.js'
import {readableAccent} from './theme.js'

// 前五色取自衡枢色卡，补充青色与红紫色系拉开差异。完整目录决定序号，某条曲线缺失也不换色。
const swatches=['#2639E9','#FE7715','#BADC58','#D4145A','#C56CF0','#008B8C']
const markers=['circle','diamond','triangle','rect','roundRect','pin']
const strokes=['solid','dashed',[9,3,2,3],'dotted',[14,4],[7,3,2,3,2,3]]
export function comparisonPalette(count,surface){
  const colors=swatches.map(color=>readableAccent(color,surface).toUpperCase())
  if(count<=colors.length)return colors
  const extra=seriesPalette(count+colors.length,colors[0],surface,swatches)
  return [...new Set([...colors,...extra].map(color=>color.toUpperCase()))].slice(0,count)
}
const defaults=comparisonPalette(6,'#ffffff')
function lineStyle(index,colors){
  const color=colors[index%colors.length]
  return {
    symbol:markers[index%markers.length],symbolSize:7,itemStyle:{color},
    lineStyle:{color,width:2.4,type:strokes[index%strokes.length]},emphasis:{focus:'series'},
  }
}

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

const widths={模型:152,标识:160,数据集:184,标签:156,训练标签:156,来源:184,验证方式:156,分组:152,期间:148,主要特征:300,模型参数:320,坏样本定义:280}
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
export function curveChart(report,curve,{axis,dataset,label,model},display=String,colors=defaults){
  const byLabel=axis==='标签'
  const selected=row=>row.数据集===dataset&&(byLabel?row.模型===model:row.标签===label)
  const points=new Map((report.curves||[]).filter(selected).map(row=>[row[axis],row[curve.key]]))
  const scores=new Map(report.performance.filter(selected).map(row=>[row[axis],row[curve.metric]]))
  const metric=report.metrics.find(item=>item.name===curve.metric)
  const series=[]
  for(const [index,item] of (byLabel?report.labels:report.models).entries()){
    const key=item[axis],data=points.get(key)
    if(!data?.length)continue
    const value=scores.get(key)
    const score=metric&&Number.isFinite(value)?'  '+(curve.short||curve.metric)+' '+metricValue(metric,value):''
    series.push({
      name:display(key)+score,type:'line',data,step:curve.step?'start':false,
      showSymbol:curve.key==='校准'||data.length===1,...lineStyle(index,colors),
    })
  }
  if(!series.length)return null
  const lift=curve.key==='LIFT'
  if(curve.baseline)series.push({
    name:curve.baseline,type:'line',data:[[0,lift?1:0],[1,1]],z:1,silent:true,showSymbol:false,
    itemStyle:{color:'#78869B'},lineStyle:{color:'#78869B',type:'dashed',width:1.5,opacity:0.85},tooltip:{show:false},
  })
  const axisOptions={type:'value',min:0,max:1,splitLine:{show:false},axisLabel:{formatter:percentTick}}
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

export function metricChart(slice,models,metric,display,colors=defaults){
  const {axis,categories,rows}=slice
  // 逐模型对齐每个口径。保留单类 KS 的 0，缺失指标在图中留空。
  const series=models.map(({模型:name},i)=>{
    const values=new Map(rows.filter(row=>row.模型===name).map(row=>[row[axis],row[metric.name]]))
    return {name,type:'bar',barMaxWidth:60,itemStyle:{color:colors[i]},data:categories.map(key=>values.get(key)??null),
      tooltip:{valueFormatter:value=>metricValue(metric,value)}}
  })
  return {
    ...axes(categories.map(display)),series,
    yAxis:{type:'value',name:metric.name,splitLine:{show:false},axisLabel:metric.percent?{formatter:percentTick}:{}},
  }
}

// 时间轴包含完整自然月。中间整月没有样本时保留空档，不在明细中虚构记录。
function timeTicks(categories,frequency){
  const ticks=categories.filter(name=>name!=null&&name!=='（缺失）').sort()
  if(ticks.length<2||(frequency&&frequency!=='M')||!ticks.every(t=>/^\d{4}-(0[1-9]|1[0-2])$/.test(t)))return ticks
  const month=t=>Number(t.slice(0,4))*12+Number(t.slice(5))-1
  const first=month(ticks[0]),last=month(ticks.at(-1))
  return Array.from({length:last-first+1},(_,i)=>Math.floor((first+i)/12)+'-'+String((first+i)%12+1).padStart(2,'0'))
}

// 不同来源只有在期间完全错开时才共享一条线。即便两份样本的某个月刚好都缺失，
// 只要首末期间交错，也保留各自的独立系列。
function timeRanges(rows,order){
  const ranges=new Map()
  for(const {数据集:dataset,期间:period} of rows){
    if(!order.has(period))continue
    if(!ranges.has(dataset))ranges.set(dataset,{dataset,start:period,end:period})
    const range=ranges.get(dataset)
    if(period<range.start)range.start=period
    if(period>range.end)range.end=period
  }
  return [...ranges.values()].sort((a,b)=>order.get(a.start)-order.get(b.start))
}

export function trendSlice(report,{axis,dataset,label,model,dimension,group,across=false}){
  const byLabel=axis==='标签'
  const source=(report.trends||[]).filter(row=>(row.数据集===dataset||(across&&row.维度!=='分组'))&&(byLabel?row.模型===model:row.标签===label))
  const available=new Set(source.map(row=>row.维度))
  const dimensions=['时间','分组','分组时间'].filter(name=>available.has(name))
  if(!available.has(dimension))dimension=dimensions[0]
  const selected=source.filter(row=>row.维度===dimension)
  const groups=dimension==='分组时间'?[...new Set(selected.map(row=>row.分组))]:[]
  if(!groups.includes(group))group=groups.find(name=>name!=='（缺失）')??groups[0]
  const rows=dimension==='分组时间'?selected.filter(row=>row.分组===group):selected
  const time=dimension!=='分组',key=time?'期间':'分组'
  // 某一分组当期没有样本，也在同一数据集的其他分组已有的期间留出断点。
  const categories=[...new Set(selected.map(row=>row[key]))]
  const ticks=time?timeTicks(categories,report.datasets[0]?.时间频率):categories
  const order=new Map(ticks.map((name,i)=>[name,i]))
  const ranges=time?timeRanges(rows,order):[]
  const overlap=ranges.some((item,i)=>i>0&&item.start<=ranges[i-1].end)
  const series=[],lookup=new Map()
  for(const scope of overlap?ranges:[{}]){
    const items=(byLabel?report.labels:report.models).map(row=>({name:row[axis],dataset:scope.dataset,values:new Map()}))
    lookup.set(scope.dataset,new Map(items.map(item=>[item.name,item.values])))
    series.push(...items)
  }
  for(const row of rows){
    if(order.has(row[key]))lookup.get(overlap?row.数据集:undefined)?.get(row[axis])?.set(row[key],row)
  }
  const canLine=time&&series.some(({values})=>ticks.some((tick,i)=>i&&values.has(tick)&&values.has(ticks[i-1])))
  rows.sort((a,b)=>(order.get(a[key])??ticks.length)-(order.get(b[key])??ticks.length))
  return {dimension,dimensions,group,groups,rows,series,ticks,time,ranges,overlap,canLine,
    defaultType:canLine&&!overlap?'line':'bar',hasMissing:time&&rows.some(row=>!order.has(row.期间))}
}

export function trendChart(slice,metric,display=String,colors=defaults,{type=slice.defaultType,sourceLabel=String}={}){
  const {time,ticks}=slice
  const series=slice.series.map(({name,values,dataset},index)=>{
    const data=ticks.map(key=>values.get(key)?.[metric.name]??null)
    const connected=data.some((v,i)=>i&&Number.isFinite(v)&&Number.isFinite(data[i-1]))
    const line=time&&type==='line'&&connected
    const label=time&&!connected&&data.some(Number.isFinite)
    const rotate=label&&slice.series.length*Math.min(ticks.length,8)>4
    return {
      name:dataset?sourceLabel(dataset)+' · '+display(name):display(name),data,
      ...(line?{type:'line',showSymbol:true,showAllSymbol:true,connectNulls:false,...lineStyle(index,colors)}
        :{type:'bar',barMaxWidth:56,itemStyle:{color:colors[index%colors.length]}}),
      ...(label?{label:{show:true,position:'top',fontSize:11,formatter:({value})=>metricValue(metric,value),
        ...(rotate?{rotate:60,align:'left'}:{})}}:{}),
      tooltip:{valueFormatter:value=>metricValue(metric,value)},
    }
  })
  if(!series.some(item=>item.data.some(Number.isFinite)))return null
  const option=axes(ticks)
  if(series.some(item=>item.label))option.grid.top=series.some(item=>item.label?.rotate)?86:54
  option.tooltip.axisPointer.type=series.some(item=>item.type==='bar')?'shadow':'line'
  if(time&&!slice.overlap&&slice.ranges.length>1){
    option.tooltip.formatter=items=>{
      const period=ticks[items[0].dataIndex]
      const row=slice.series.find(s=>s.values.has(period))?.values.get(period)
      return tooltipText([row?period+' · '+sourceLabel(row.数据集):period,...items.map(item=>
        item.seriesName+'  '+metricValue(metric,item.value))].join('\n'))
    }
  }
  return {...option,series,
    yAxis:{type:'value',splitLine:{show:false},axisLabel:metric.percent?{formatter:percentTick}:{}},
  }
}

export function sampleChart(rows,labels,colors=defaults){
  const volume=(key,color)=>({
    name:key,type:'bar',barMaxWidth:64,stack:'样本数',data:rows.map(row=>row[key]),itemStyle:{color},
    tooltip:{valueFormatter:value=>profileValue(key,value)},
  })
  return {
    ...axes(labels),
    yAxis:[{type:'value',name:'样本数',minInterval:1},{type:'value',name:'坏样本率',min:0,axisLabel:{formatter:percentTick}}],
    series:[volume('好样本数',colors[0]),volume('坏样本数',colors[3]),volume('排除样本数','#95A1B2'),{
      name:'坏样本率（右轴）',type:'line',yAxisIndex:1,...lineStyle(2,colors),
      data:rows.map(row=>row.坏样本率),tooltip:{valueFormatter:value=>profileValue('坏样本率',value)},
    }],
  }
}
