<script setup>
import {onMounted,onBeforeUnmount,watch,ref} from 'vue'
import * as echarts from 'echarts'
import 'echarts-gl'
import {seriesPalette,seriesColor,categoryColors} from '../chart-palette'
import {plainNumber} from '../chart-labels'
const props=defineProps({data:Object,labelled:Boolean,themeKey:String,groups:{type:Array,default:()=>[]}})
const root=ref(null);let chart,resize
function draw(){
  if(!chart||!props.data)return
  const css=getComputedStyle(document.documentElement),token=name=>css.getPropertyValue(name).trim()
  const text=token('--text'),border=token('--border'),primary=token('--chart-accent')
  const good=token('--chart-good')||primary,bad=token('--chart-bad')
  const axes=props.data.axes.map(a=>({
    name:a.unit?a.name+'（'+a.unit+'）':a.name,type:a.categories?'category':'value',data:a.categories,
    axisLine:{lineStyle:{color:border}},
    axisLabel:{color:text,...(a.kind==='date'?{formatter:v=>new Date(v).toISOString().slice(0,10)}:a.categories?{}:{formatter:plainNumber})},
    nameTextStyle:{color:text},scale:true,
  }))
  const pointsByGroup=new Map()
  for(const point of props.data.points){
    const label=props.labelled?point.label:'全部样本'
    if(!pointsByGroup.has(label))pointsByGroup.set(label,[])
    pointsByGroup.get(label).push(point.values)
  }
  const categories=props.labelled?props.groups:[]
  const colors=seriesPalette(Math.max(1,categories.length,pointsByGroup.size),primary,token('--surface'))
  const groups=categoryColors(categories,colors)
  chart.setOption({
    backgroundColor:'transparent',color:colors,
    tooltip:{renderMode:'richText',valueFormatter:value=>Array.isArray(value)?value.map(plainNumber):plainNumber(value)},
    legend:{type:'scroll',textStyle:{color:text},pageTextStyle:{color:text},pageIconColor:primary},xAxis3D:axes[0],yAxis3D:axes[1],zAxis3D:axes[2],
    grid3D:{viewControl:{projection:'perspective'},axisPointer:{show:true},splitLine:{show:false},splitArea:{show:false}},
    series:[...pointsByGroup].map(([name,data],i)=>({
      type:'scatter3D',name,itemStyle:{color:seriesColor(name,groups,good,bad)||colors[i]},symbolSize:5,
      data,
    })),
  },true)
}
onMounted(()=>{chart=echarts.init(root.value);resize=new ResizeObserver(()=>chart.resize());resize.observe(root.value);draw();window.addEventListener('hscredit-theme-change',draw)})
watch(()=>[props.data,props.labelled,props.themeKey,props.groups],draw,{deep:true})
onBeforeUnmount(()=>{resize?.disconnect();chart?.dispose();window.removeEventListener('hscredit-theme-change',draw)})
</script>
<template><div ref="root" class="chart" role="img" aria-label="可旋转三维变量分布"/></template>
