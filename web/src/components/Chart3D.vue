<script setup>
import {computed,onMounted,onBeforeUnmount,watch,ref} from 'vue'
import * as echarts from 'echarts'
import 'echarts-gl'
import {seriesPalette,seriesColor,categoryColors} from '../chart-palette'
import {tooltipText} from '../chart-labels'
import {jointAxes,pointText} from '../chart-3d'
import {useFieldLabels} from '../use-field-labels'
import ChartFrame from './ChartFrame.vue'
const props=defineProps({data:Object,labelled:Boolean,themeKey:String,groups:{type:Array,default:()=>[]}})
const size=defineModel({type:Object})
const {fieldLabel}=useFieldLabels()
const fields=computed(()=>jointAxes(props.data.axes,fieldLabel))
const root=ref(null);let chart,resize
function draw(){
  if(!chart||!props.data)return
  const css=getComputedStyle(document.documentElement),token=name=>css.getPropertyValue(name).trim()
  const text=token('--text'),border=token('--border'),primary=token('--chart-accent')
  const good=token('--chart-good')||primary,bad=token('--chart-bad')
  function axes(layout){
    const [xAxis3D,yAxis3D,zAxis3D]=layout.map(({option})=>({
      ...option,axisLine:{lineStyle:{color:border}},axisLabel:{...option.axisLabel,color:text},
      nameTextStyle:{color:primary,fontSize:14,fontWeight:'bold'},
    }))
    return {xAxis3D,yAxis3D,zAxis3D}
  }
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
    tooltip:{
      renderMode:'html',confine:true,enterable:true,className:'analysis-chart-tip',extraCssText:'max-width:min(340px,calc(100% - 8px))',
      formatter:params=>tooltipText(pointText(fields.value,params)),
      backgroundColor:token('--surface'),borderColor:border,textStyle:{color:text},
    },
    legend:{type:'scroll',textStyle:{color:text},pageTextStyle:{color:text},pageIconColor:primary},
    media:[{query:{maxHeight:400},option:axes(jointAxes(props.data.axes,fieldLabel,true))},{option:axes(fields.value)}],
    grid3D:{
      viewControl:{projection:'perspective',distance:220,alpha:22,center:[0,-10,0]},
      axisPointer:{show:true,lineStyle:{color:primary,opacity:.55},label:{show:false}},
      splitLine:{show:false},splitArea:{show:false},
    },
    series:[...pointsByGroup].map(([name,data],i)=>({
      type:'scatter3D',name,itemStyle:{color:seriesColor(name,groups,good,bad)||colors[i]},symbolSize:5,
      emphasis:{label:{show:false}},data,
    })),
  },true)
}
onMounted(()=>{chart=echarts.init(root.value);resize=new ResizeObserver(()=>chart.resize());resize.observe(root.value);draw();window.addEventListener('hscredit-theme-change',draw)})
watch(()=>[props.data,props.labelled,props.themeKey,props.groups],draw,{deep:true})
onBeforeUnmount(()=>{resize?.disconnect();chart?.dispose();window.removeEventListener('hscredit-theme-change',draw)})
</script>
<template>
  <dl class="joint-axes" aria-label="三维坐标轴">
    <div v-for="{option,title} in fields" :key="option.name"><dt>{{option.name}}</dt><dd>{{title}}</dd></div>
  </dl>
  <ChartFrame v-model="size" label="三维分布" style="--chart-height:min(520px,95cqw)">
    <div class="joint-chart"><div ref="root" class="chart" role="img" aria-label="可旋转三维变量分布"/></div>
  </ChartFrame>
</template>
<style scoped>
.joint-axes{display:flex;flex-wrap:wrap;justify-content:center;gap:4px 24px;margin:0 0 8px;font-size:var(--font-body)}
.joint-axes>div{display:flex;gap:8px;min-width:0}
.joint-axes dt{font-weight:700;color:var(--chart-accent)}
.joint-axes dd{margin:0;overflow-wrap:anywhere}
.joint-chart{height:100%;display:grid;align-items:center;container-type:size}
.joint-chart>div{width:100%;height:min(100%,90cqw);min-width:0}
</style>
