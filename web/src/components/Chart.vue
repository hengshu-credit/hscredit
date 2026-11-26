<script setup>
import {onMounted,onBeforeUnmount,ref,watch} from 'vue'
import * as echarts from 'echarts/core'
import {BarChart,LineChart,ScatterChart,HeatmapChart,PieChart,BoxplotChart} from 'echarts/charts'
import {GridComponent,TooltipComponent,LegendComponent,DataZoomComponent,VisualMapComponent,ToolboxComponent} from 'echarts/components'
import {CanvasRenderer} from 'echarts/renderers'
import {mix} from '../theme'
import {plainNumber,tooltipText} from '../chart-labels'
echarts.use([BarChart,LineChart,ScatterChart,HeatmapChart,PieChart,BoxplotChart,GridComponent,TooltipComponent,LegendComponent,DataZoomComponent,VisualMapComponent,ToolboxComponent,CanvasRenderer])
const props=defineProps({option:Object,themeKey:String})
const root=ref();let chart,resize
function draw(){
  if(!chart)return
  const css=getComputedStyle(document.documentElement), token=name=>css.getPropertyValue(name).trim()
  const primary=token('--chart-accent'),secondary=token('--chart-secondary'),surface=token('--surface'),text=token('--text'),muted=token('--muted'),border=token('--border')
  const option=props.option||{}
  const mapColors=option.visualMap?.min<0 && option.visualMap?.max>0
    ? [token('--chart-negative'),token('--soft'),primary] : [mix(primary,text,.35),surface,secondary]
  function axis(value) {
    if(!value)return
    const category=value.type==='category', numeric=value.type==='value'
    const tick=category ? {width:96,overflow:'truncate',hideOverlap:true,formatter:v=>String(v).replace(/\s+/g,' ')} : numeric ? {formatter:plainNumber} : {}
    return {...value,
      ...(category||numeric ? {tooltip:{show:true,formatter:({value:v,name})=>tooltipText(numeric && v!=null ? plainNumber(v) : v??name)}} : {}),
      ...(numeric ? {axisPointer:{...value.axisPointer,label:{formatter:({value:v})=>plainNumber(v),...value.axisPointer?.label}}} : {}),
      axisLine:{...value.axisLine,lineStyle:{...value.axisLine?.lineStyle,color:border}},
      axisTick:{...value.axisTick,lineStyle:{...value.axisTick?.lineStyle,color:border}},
      axisLabel:{...tick,...value.axisLabel,color:muted},
      nameTextStyle:{...value.nameTextStyle,color:muted},
      splitLine:{...value.splitLine,lineStyle:{...value.splitLine?.lineStyle,color:border}},
    }
  }
  const tipValue=v=>typeof v==='number'?plainNumber(v):v??'—'
  chart.setOption({
    ...option,backgroundColor:'transparent',color:[primary,mix(primary,text,.35),mix(secondary,surface,.25),secondary,mix(primary,surface,.4),mix(secondary,text,.45)],
    textStyle:{fontFamily:token('--app-font'),color:text},
    tooltip:{trigger:'axis',confine:true,renderMode:'html',className:'analysis-chart-tip',enterable:true,
      ...(option.xAxis?.type!=='time' && option.yAxis?.type!=='time' ? {valueFormatter:v=>Array.isArray(v)?v.map(tipValue):tipValue(v)} : {}),
      ...option.tooltip,backgroundColor:surface,borderColor:border,textStyle:{color:text}},
    ...(option.legend?{legend:{...option.legend,textStyle:{color:muted},inactiveColor:border}}:{}),
    grid:{left:65,right:30,top:35,bottom:70,...option.grid},
    xAxis:axis(option.xAxis),yAxis:axis(option.yAxis),
    ...(option.visualMap?{visualMap:{...option.visualMap,textStyle:{color:muted},inRange:{color:mapColors,...option.visualMap.inRange}}}:{}),
    ...(option.dataZoom?{dataZoom:option.dataZoom.map(zoom=>({...zoom,borderColor:border,backgroundColor:surface,fillerColor:mix(primary,surface,.8),dataBackground:{lineStyle:{color:primary},areaStyle:{color:primary}},textStyle:{color:muted},handleStyle:{color:primary,borderColor:primary},moveHandleStyle:{color:primary}}))}:{}),
  },true)
}
watch(()=>[props.option,props.themeKey],draw,{deep:true,flush:'post'})
onMounted(()=>{chart=echarts.init(root.value);resize=new ResizeObserver(()=>chart.resize());resize.observe(root.value);window.addEventListener('hscredit-theme-change',draw);draw()})
onBeforeUnmount(()=>{resize?.disconnect();window.removeEventListener('hscredit-theme-change',draw);chart?.dispose()})
</script>
<template><div ref="root" class="chart" role="img" aria-label="交互式分析图表"/></template>
<style>
.analysis-chart-tip{max-width:calc(100% - 8px);max-height:calc(100% - 8px);overflow:auto;overflow-wrap:anywhere;white-space:normal!important}
</style>
