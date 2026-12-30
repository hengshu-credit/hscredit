// 表头悬浮详情的图表与数值展示，计算结果保持服务端 summary 原值。
import {binLabel,plainNumber} from './chart-labels.js'
import {isKsMetric} from './report-format.js'
const integer=new Intl.NumberFormat('zh-CN')
const decimal=new Intl.NumberFormat('zh-CN',{minimumFractionDigits:4,maximumFractionDigits:4})
export const profileTypes={numeric:'数值',category:'文本',date:'时间',boolean:'布尔'}
export function profileChart(profile){
  const points=profile.distribution||[],counts=points.map(p=>p.count)
  const labels=points.map(p=>profile.kind==='numeric' && p.lower!=null && p.upper!=null
    ? plainNumber(p.lower)+' ~ '+plainNumber(p.upper) : binLabel(p.label,profile.kind))
  const base={animation:false,grid:{left:50,right:20,top:25,bottom:60},tooltip:{trigger:'axis',confine:true}}
  if(profile.kind==='boolean')return {...base,tooltip:{trigger:'item',confine:true,formatter:'{b}：{c}（{d}%）'},legend:{bottom:0},series:[{name:'样本占比',type:'pie',radius:['42%','68%'],center:['50%','43%'],label:{formatter:'{b}\n{d}%'},data:points.map(p=>({name:p.label,value:p.count}))}]}
  if(profile.kind==='category')return {...base,grid:{left:115,right:35,top:10,bottom:30},xAxis:{type:'value',minInterval:1,name:'样本数'},yAxis:{type:'category',inverse:true,data:labels,axisLabel:{width:100,overflow:'truncate'}},series:[{name:'样本数',type:'bar',data:counts,barMaxWidth:18}]}
  return {...base,xAxis:{type:'category',data:labels,boundaryGap:profile.kind!=='date',axisLabel:{hideOverlap:true}},yAxis:{type:'value',minInterval:1,name:'样本数'},series:[{name:'样本数',type:profile.kind==='date'?'line':'bar',data:counts,...(profile.kind==='date'?{showSymbol:points.length<30,areaStyle:{opacity:0.12}}:{barCategoryGap:'0%',barGap:'0%'})}]}
}
// 历史摘要用 25% 存分位值，带 Q 列的新摘要才用它存占比。
const quantileName=/^Q\d+(?:\.\d+)?$/
export function hasQuantileValues(keys){
  return keys.some(key=>quantileName.test(key.split(' / ').at(-1)))
}
export function profileValue(name,value,hasQuantiles=false){
  if(value===null||value===undefined)return '—'
  name=name.split(' / ').at(-1)
  if(name==='趋势')return {ascending:'递增',descending:'递减',peak:'峰形',valley:'谷形',categorical:'类别',flat:'平坦',unknown:'未知'}[value]||value
  if(name==='字段类型')return {numerical:'数值',numeric:'数值',categorical:'类别',datetime:'时间',constant:'常量',id:'标识'}[value]||value
  if(typeof value==='boolean')return value?'真':'假'
  if(typeof value==='number'){
    if(!Number.isFinite(value))return '—'
    const percentile=/^\d+(?:\.\d+)?%$/.test(name)
    if(isKsMetric(name)||/(率|占比|重要性%)$/.test(name)||(hasQuantiles&&percentile))return (value*100).toFixed(2)+'%'
    if(percentile||quantileName.test(name)||/^(IV|AUC|PSI|平均值|标准差|最小值|最大值)$/.test(name)||name.endsWith('重要性'))return decimal.format(value)
    return Number.isInteger(value)?integer.format(value):plainNumber(Number(value.toPrecision(6)))
  }
  if(typeof value==='object')return JSON.stringify(value)
  return String(value)
}
