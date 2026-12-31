import {computed,ref,watch} from 'vue'
import {plainNumber,tooltipText} from './chart-labels.js'
import {sortHeaderRows} from './header-filters.js'
import {strategyChart} from './strategy-preview.js'

// 初次打开与更改配置都使用固定版本的同一接口。切换标签不发请求。
export function profilePath(dataset,column,settings){
  const query=new URLSearchParams({column,revision:dataset.revision||1})
  if(settings){
    query.set('method',settings.method)
    if(settings.canSetCount)query.set('max_n_bins',settings.max_n_bins)
  }
  return `/datasets/${dataset.id}/column-profile?${query}`
}

export function useBinSettings(current,request,apply){
  const method=ref(current().method),count=ref(current().max_n_bins)
  const busy=ref(false),error=ref(''),retry=ref(0)
  const canSetCount=computed(()=>current().methods.find(item=>item.value===method.value)?.canSetCount!==false)
  function reset(){
    method.value=current().method
    count.value=current().max_n_bins
    error.value=''
  }
  watch([method,count,retry],([value,n],_,cleanup)=>{
    const last=current()
    busy.value=false
    error.value=''
    if(canSetCount.value&&(!Number.isInteger(n)||n<last.min||n>last.max)){
      error.value=`请输入 ${last.min} 到 ${last.max} 之间的整数`
      return
    }
    if(value===last.method&&(!canSetCount.value||n===last.max_n_bins))return
    const controller=new AbortController()
    busy.value=true
    const timer=setTimeout(async()=>{
      try{
        const result=await request({method:value,max_n_bins:n,canSetCount:canSetCount.value},controller.signal)
        if(!controller.signal.aborted)apply(result)
      }catch(e){
        if(!controller.signal.aborted)error.value=e.message
      }finally{
        if(!controller.signal.aborted)busy.value=false
      }
    },240)
    cleanup(()=>{clearTimeout(timer);controller.abort()})
  })
  return {method,count,canSetCount,busy,error,reset,reload:()=>retry.value++}
}

// 只消除显示中的浮点尾数。相近的两个边界不能因此显示为同一个值。
function numericLabels(labels){
  const edges=new Map()
  const display=labels.map(label=>label.replace(/-?\d+(?:\.\d+)?/g,text=>{
    const value=Number(text),short=Number(value.toPrecision(15))
    const shown=Math.abs(short-value)<=Math.abs(value)*Number.EPSILON*4?plainNumber(short):text
    edges.set(text,shown)
    return shown
  }))
  return new Set(edges.values()).size===edges.size?display:labels
}

// 编号绑定原始箱序。排序后仍可用同一编号核对图、表与完整区间。
export function profileBinRows(rows,sort,kind){
  const labels=rows.map(row=>row.分箱标签)
  const names=kind==='numeric'?numericLabels(labels):labels
  return sortHeaderRows(rows.map((row,index)=>({...row,箱号:'#'+(index+1),分箱标签:'#'+(index+1)+'  '+names[index]})),sort)
}

export function profileBinChart(rows,capacity){
  const chart=strategyChart(rows,'single')
  chart.animation=false
  chart.xAxis.data=rows.map(row=>row.箱号)
  chart.xAxis.axisLabel.interval=0
  chart.legend.selectedMode=false
  for(const series of chart.series){
    if(series.type==='bar')series.emphasis={focus:'self',blurScope:'series'}
  }
  chart.tooltip.enterable=false
  chart.tooltip.formatter=items=>{
    const row=rows[items[0]?.dataIndex]
    if(!row)return ''
    const rate=row.坏样本率==null?'—':(row.坏样本率*100).toFixed(2)+'%'
    return tooltipText([row.分箱标签,...['样本总数','好样本数','坏样本数'].map(key=>key+'  '+row[key].toLocaleString()),'坏样本率  '+rate].join('\n'))
  }
  if(rows.length<=capacity)delete chart.dataZoom
  else{
    const range={startValue:0,endValue:capacity-1,maxValueSpan:capacity-1,minValueSpan:1}
    chart.dataZoom=[{type:'inside',...range},{type:'slider',bottom:8,height:18,showDetail:false,...range}]
  }
  return chart
}
