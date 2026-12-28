import {mix} from './theme.js'

export function correlationAxes({grid,labelWidth},{rows,columns},fieldLabel){
  const axisLabel={formatter:fieldLabel,interval:0,overflow:'truncate'}
  return {
    grid,
    xAxis:{type:'category',data:columns,axisLabel:{...axisLabel,rotate:90,width:110}},
    yAxis:{type:'category',inverse:true,data:rows,axisLabel:{...axisLabel,width:labelWidth}},
  }
}

// 用同一色阶增强命中格，接近零时逐渐过渡到主题浅色，避免浅色格与背景混在一起。
export function correlationCells(data,[negative,soft,positive]){
  const neutral=mix(soft,mix(positive,negative,.5),.38)
  return data.map(value=>{
    const n=value[2],strength=Math.min(1,Math.abs(n))
    const color=mix(neutral,n<0?negative:positive,Math.sqrt(strength))
    return {value,emphasis:{itemStyle:{color}}}
  })
}

// 连续色阶按差量下发高亮。仅移出部分格子时，ECharts 会清除整张图的淡化状态。
// 用仍在区间中的一个格子恢复聚焦，沿用原高亮键，移出色阶时由图表统一清除。
export function keepCorrelationFocus(chart){
  const active=new Set()
  function update({type,batch=[]}){
    for(const {dataIndexInside,highlightKey,seriesId} of batch){
      if(!highlightKey?.startsWith('visualMap')||!Array.isArray(dataIndexInside))continue
      for(const index of dataIndexInside){
        if(type==='highlight')active.add(index)
        else active.delete(index)
      }
      if(type==='downplay'&&active.size){
        chart.dispatchAction({type:'highlight',seriesId,highlightKey,dataIndexInside:active.values().next().value},{silent:true})
      }
    }
  }
  chart.on('highlight',update)
  chart.on('downplay',update)
  return ()=>{
    chart.off('highlight',update)
    chart.off('downplay',update)
  }
}
