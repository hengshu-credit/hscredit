<script setup>
import {onMounted,onBeforeUnmount,ref,watch} from 'vue'
import * as echarts from 'echarts/core'
import {BarChart,LineChart,ScatterChart,HeatmapChart,PieChart,BoxplotChart} from 'echarts/charts'
import {GridComponent,TooltipComponent,LegendComponent,DataZoomComponent,VisualMapComponent,ToolboxComponent} from 'echarts/components'
import {CanvasRenderer} from 'echarts/renderers'
import {mix} from '../theme'
import {seriesPalette,seriesColor,categoryColors} from '../chart-palette'
import {correlationCells,correlationScale,keepCorrelationFocus} from '../correlation-chart'
import {plainNumber,tooltipText} from '../chart-labels'
import {chartLayout,chartMeasure} from '../chart-layout'
echarts.use([BarChart,LineChart,ScatterChart,HeatmapChart,PieChart,BoxplotChart,GridComponent,TooltipComponent,LegendComponent,DataZoomComponent,VisualMapComponent,ToolboxComponent,CanvasRenderer])
const props=defineProps({option:Object,themeKey:String,groups:{type:Array,default:()=>[]},syncGroup:String,activeIndex:Number})
const emit=defineEmits(['hover-index','zoom-range'])
const root=ref();let chart,resize,releaseFocus
const measure=chartMeasure()
function reportRange(){
  if(!props.syncGroup||!props.option?.dataZoom)return
  const range=chart.getOption().dataZoom?.[0]
  if(range)emit('zoom-range',range.startValue,range.endValue)
}
function layout(){
  return chartLayout(props.option||{},root.value.clientWidth,root.value.clientHeight,measure)
}
function draw(){
  if(!chart)return
  releaseFocus?.()
  releaseFocus=null
  const css=getComputedStyle(document.documentElement), token=name=>css.getPropertyValue(name).trim()
  const primary=token('--chart-accent'),good=token('--chart-good')||primary,bad=token('--chart-bad')||token('--chart-negative'),surface=token('--surface'),text=token('--text'),muted=token('--muted'),border=token('--border')
  const option=props.option||{}
  const fit=layout()
  const seriesList=Array.isArray(option.series)?option.series:option.series?[option.series]:[]
  const count=seriesList.reduce((n,s)=>s.type==='pie'?Math.max(n,s.data?.length||0):n,Math.max(1,props.groups.length,seriesList.length))
  const colors=option.color||seriesPalette(count,option.semanticRole==='bad'?bad:primary,surface)
  const groups=categoryColors(props.groups,colors)
  const signedColors=[token('--chart-negative'),token('--soft'),primary]
  const density=option.densityColor&&token(option.densityColor)
  const mapColors=density?[mix(surface,density,.16),density]:option.visualMap&&correlationScale(signedColors)
  const semanticSeries=seriesList.map(series=>{
    const {semanticRole,...entry}=series
    if(entry.type==='pie'&&entry.data?.length){
      const slices=categoryColors(entry.data.map(d=>d.name),colors)
      entry.data=entry.data.map(d=>({...d,itemStyle:{color:slices.get(d.name),...d.itemStyle}}))
      return entry
    }
    if(semanticRole==='correlation'){
      entry.data=correlationCells(entry.data,signedColors)
      entry.emphasis={...entry.emphasis,itemStyle:{borderColor:surface,borderWidth:1}}
      return entry
    }
    if(semanticRole==='groupBox'){
      entry.data=entry.data.map(d=>({...d,itemStyle:{color:groups.get(d.name),borderColor:groups.get(d.name)}}))
      return entry
    }
    const color=semanticRole==='badRate'?token('--chart-bad-alt')||bad:
      semanticRole==='bad'?bad:semanticRole==='good'?good:seriesColor(entry.name,groups,good,bad)
    if(!color)return entry
    return {...entry,itemStyle:{...entry.itemStyle,color},lineStyle:{...entry.lineStyle,color},areaStyle:entry.areaStyle?{...entry.areaStyle,color}:entry.areaStyle}
  })
  function axis(value,position) {
    if(!value)return
    if(Array.isArray(value))return value.map((entry,i)=>axis(entry,position?.[i]))
    const category=value.type==='category', numeric=value.type==='value'
    const tick=category ? {hideOverlap:true} : numeric ? {formatter:plainNumber,hideOverlap:true} : {}
    return {...value,...position,
      ...(category||numeric ? {tooltip:{show:true,formatter:({value:v,name})=>tooltipText(numeric && v!=null ? plainNumber(v) : v??name)}} : {}),
      ...(numeric ? {axisPointer:{...value.axisPointer,label:{formatter:({value:v})=>plainNumber(v),...value.axisPointer?.label}}} : {}),
      axisLine:{...value.axisLine,lineStyle:{...value.axisLine?.lineStyle,color:border}},
      axisTick:{...value.axisTick,lineStyle:{...value.axisTick?.lineStyle,color:border}},
      axisLabel:{...tick,...value.axisLabel,...position?.axisLabel,color:muted},
      nameTextStyle:{...value.nameTextStyle,...position?.nameTextStyle,color:muted},
      splitLine:{show:false,...value.splitLine,lineStyle:{...value.splitLine?.lineStyle,color:border}},
      minorSplitLine:{show:false,...value.minorSplitLine},
      splitArea:{show:false,...value.splitArea},
    }
  }
  const tipValue=v=>typeof v==='number'?plainNumber(v):v??'—'
  chart.setOption({
    ...option,series:semanticSeries,backgroundColor:'transparent',color:colors,
    textStyle:{fontFamily:token('--app-font'),color:text},
    tooltip:{trigger:'axis',confine:true,renderMode:'html',className:'analysis-chart-tip',enterable:true,
      ...(option.xAxis?.type!=='time' && option.yAxis?.type!=='time' ? {valueFormatter:v=>Array.isArray(v)?v.map(tipValue):tipValue(v)} : {}),
      ...option.tooltip,backgroundColor:surface,borderColor:border,textStyle:{color:text}},
    ...(option.legend?{legend:{...option.legend,...fit.legend,textStyle:{color:muted},inactiveColor:border}}:{}),
    grid:fit.grid||option.grid,
    xAxis:axis(option.xAxis,fit.xAxis),yAxis:axis(option.yAxis,fit.yAxis),
    ...(option.visualMap?{visualMap:{...option.visualMap,...fit.visualMap,textStyle:{color:muted},inRange:{color:mapColors,...option.visualMap.inRange}}}:{}),
    ...(option.dataZoom?{dataZoom:(fit.dataZoom||option.dataZoom).map(zoom=>({...zoom,borderColor:border,backgroundColor:surface,fillerColor:mix(primary,surface,.8),dataBackground:{lineStyle:{color:primary},areaStyle:{color:primary}},textStyle:{color:muted},handleStyle:{color:primary,borderColor:primary},moveHandleStyle:{color:primary}}))}:{}),
  },true)
  reportRange()
  if(option.series?.[0]?.semanticRole==='correlation')releaseFocus=keepCorrelationFocus(chart)
}
watch(()=>[props.option,props.themeKey,props.groups],draw,{deep:true,flush:'post'})
watch(()=>props.activeIndex,(index,previous)=>{
  if(!chart)return
  if(previous>=0)chart.dispatchAction({type:'downplay',dataIndex:previous,escapeConnect:true})
  if(index>=0)chart.dispatchAction({type:'highlight',dataIndex:index,escapeConnect:true})
})
onMounted(()=>{
  chart=echarts.init(root.value)
  if(props.syncGroup){
    chart.group=props.syncGroup
    chart.on('datazoom',reportRange)
    chart.on('updateAxisPointer',event=>{
      const index=event.axesInfo?.find(axis=>axis.axisDim==='x')?.value
      if(Number.isInteger(index))emit('hover-index',index)
    })
    chart.on('globalout',()=>emit('hover-index',-1))
  }
  resize=new ResizeObserver(()=>{
    if(chart.getWidth()===root.value.clientWidth && chart.getHeight()===root.value.clientHeight)return
    const fit=layout()
    // 让 resize 一次应用新尺寸和留白，不重置选中的图例和缩放区间。
    if(fit.grid)chart.setOption(fit,{lazyUpdate:true})
    chart.resize()
  })
  resize.observe(root.value)
  window.addEventListener('hscredit-theme-change',draw)
  draw()
})
onBeforeUnmount(()=>{resize?.disconnect();window.removeEventListener('hscredit-theme-change',draw);releaseFocus?.();chart?.dispose()})
</script>
<template><div ref="root" class="chart" role="img" aria-label="交互式分析图表"/></template>
<style>
.analysis-chart-tip{max-width:calc(100% - 8px);max-height:calc(100% - 8px);overflow:auto;overflow-wrap:anywhere;white-space:normal!important}
</style>
