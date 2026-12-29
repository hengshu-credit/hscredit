import {mix} from './theme.js'

// 与相关性矩阵两端共用主题色。零、常量及没有全组系数的视图使用中性色。
export function correlationToken(value){
  return value<0?'--chart-negative':value>0?'--chart-accent':'--muted'
}

export function correlationColor(value){
  return `var(${correlationToken(value)})`
}

// 保留零点，在弱相关区域增加色差，使同等强度的正负系数也容易分辨。
export function correlationScale([negative,soft,positive]){
  return Array.from({length:17},(_,i)=>{
    const n=(i-8)/8
    return mix(soft,n<0?negative:positive,Math.sqrt(Math.abs(n)))
  })
}

export function correlationAxes({grid,labels},{rows,columns},fieldLabel){
  const axisLabel=axis=>({interval:0,formatter:name=>{
    const title=fieldLabel(name)
    return labels?labels[axis].formatter(title):title
  }})
  return {
    grid,
    xAxis:{type:'category',data:columns,axisLabel:{...axisLabel('columns'),rotate:90}},
    yAxis:{type:'category',inverse:true,data:rows,axisLabel:axisLabel('rows')},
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
