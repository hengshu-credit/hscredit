// 旧版即使只调过行高也会保存 64:36。移除旧 width 标记后，用户新拖出的任何比例均原样保留。
export function restoreExploreLayout(saved){
  const {width,...layout}=saved.layout||{}
  const sizes=saved.sizes||{}
  const grid=sizes['grid:two'],pair=grid?.[2]
  if(width===64&&pair?.widths?.[0]===64&&pair.widths[1]===36){
    return {layout,sizes:{...sizes,'grid:two':{...grid,2:{...pair,widths:[50,50]}}}}
  }
  return {layout,sizes}
}

export function chartMeasure(){
  const metrics=document.createElement('canvas').getContext('2d')
  metrics.font='12px '+getComputedStyle(document.documentElement).getPropertyValue('--app-font').trim()
  return text=>metrics.measureText(text).width
}

// 优先在区间的两个端点之间换行，原始值留给坐标轴和数据提示。
function wrap(text,limit,measure){
  if(measure(text)<=limit)return [text]
  return text.split(/(?<=[,~]) /).flatMap(part=>{
    const rows=[]
    let line=''
    for(const word of part.split(/(?<= )/)){
      if(line && measure(line+word)>limit){rows.push(line);line=''}
      if(measure(word)<=limit){line+=word;continue}
      for(const ch of word){
        if(line && measure(line+ch)>limit){rows.push(line);line=''}
        line+=ch
      }
    }
    return [...rows,line]
  })
}

export function categoryLabels(values,limit,measure){
  const labels=new Map()
  let width=0,lines=1
  for(const value of values){
    const text=String(value).replace(/\s+/g,' ')
    const parts=wrap(text,limit,measure)
    labels.set(String(value),parts.join('\n'))
    lines=Math.max(lines,parts.length)
    for(const part of parts)width=Math.max(width,Math.ceil(measure(part)))
  }
  return {width,lines,formatter:value=>labels.get(String(value))??String(value)}
}

export function chartLayout(option,width,height,measure){
  const {xAxis:x,yAxis:y,grid:original,dataZoom}=option
  // 字段相关性按固定格宽虚拟滚动，不能再扣减标签尺寸。饼图没有坐标轴。
  if(!x||!y||original?.containLabel===false)return {}
  const density=!!option.densityColor
  const slider=dataZoom?.find(zoom=>zoom.type==='slider')
  const axes=Array.isArray(y)?y:[y]
  const grid={containLabel:!density,left:8,right:12,top:density?12:original?.top??35,
    bottom:density?34:slider?slider.bottom+slider.height+10:10}
  const layout={grid}
  if(option.legend)layout.legend=width<260?{itemWidth:12,itemGap:5}:{itemWidth:25,itemGap:10}
  const yLabels=y.type==='category'&&categoryLabels(y.data,Math.max(64,Math.min(width*.43,220)),measure)
  const yWidth=yLabels?yLabels.width+8:20
  if(yLabels){
    grid.top=Math.max(grid.top,yLabels.lines*7+3)
    layout.yAxis={axisLabel:{rotate:0,formatter:yLabels.formatter,width:null,overflow:null}}
  }
  if(density)layout.visualMap={itemHeight:Math.max(40,Math.min(160,width-116))}
  // containLabel 只沿轴的法线留白，横轴首尾刻度还可能伸出左右边界。
  let labelHeight=14
  if(x.type==='category'){
    const labels=categoryLabels(x.data,Math.max(84,Math.min(width*.52,180)),measure)
    const rotate=labels.lines===1 && (density||height>=210) ? x.axisLabel?.rotate||0 : 0
    const angle=rotate*Math.PI/180
    const left=rotate?labels.width*Math.cos(angle)+8:labels.width/2
    labelHeight=Math.ceil(labels.width*Math.sin(angle)+labels.lines*14*Math.cos(angle))
    grid.left=Math.max(grid.left,Math.ceil(left)+6-yWidth)
    grid.right=Math.max(grid.right,rotate?12:Math.ceil(labels.width/2)+6-(axes.length>1?20:0))
    layout.xAxis={axisLabel:{formatter:labels.formatter,rotate,width:null,overflow:null}}
    // 密度图两轴均为离散区间。ECharts 超过 40 个刻度时会抽样估宽，可能错过最长一项。
    if(density){
      grid.left+=yWidth
      grid.bottom+=labelHeight+12
      // 仅能容纳一个长标签时，强制显示两端会使 ECharts 同时隐藏它们。
      layout.xAxis.axisLabel.showMinLabel=true
      layout.yAxis.axisLabel.showMinLabel=true
      layout.xAxis.axisLabel.showMaxLabel=width-grid.left-grid.right>2*labels.width?true:null
      layout.yAxis.axisLabel.showMaxLabel=height-grid.top-grid.bottom>2*yLabels.lines*14?true:null
    }
  }else{
    layout.xAxis={axisLabel:{alignMinLabel:'left',alignMaxLabel:'right',hideOverlap:true}}
  }
  if(x.nameLocation==='middle'){
    const title=wrap(x.name,Math.max(80,width-grid.left-grid.right-yWidth-40),measure)
    Object.assign(layout.xAxis,{name:title.join('\n'),nameGap:labelHeight+15})
    grid.bottom+=title.length*14
  }else if(x.name)grid.right=Math.max(grid.right,Math.ceil(measure(x.name))+20)
  if(y.nameLocation==='middle'){
    const title=wrap(y.name,Math.max(80,height-grid.top-grid.bottom-12),measure)
    const nameGap=yLabels?yWidth+6:y.type==='time'?82:48
    layout.yAxis={...layout.yAxis,name:title.join('\n'),nameGap}
    grid.left=Math.max(grid.left,nameGap-yWidth+title.length*14+6)
  }else if(axes.some(axis=>axis.name)){
    grid.top=Math.max(grid.top,option.legend?58:34)
    const names=axes.map(axis=>{
      const title=wrap(axis.name||'',Math.max(60,(width-30)/axes.length),measure)
      grid.top=Math.max(grid.top,(option.legend?44:20)+title.length*14)
      return {name:title.join('\n'),nameTextStyle:{align:axes.length>1?'center':'left'}}
    })
    layout.yAxis=Array.isArray(y)?names:names[0]
  }
  if(slider)layout.dataZoom=dataZoom.map(zoom=>zoom===slider?{...zoom,left:grid.left,right:grid.right}:zoom)
  return layout
}
