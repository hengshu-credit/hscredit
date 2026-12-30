import {format} from 'echarts'
import {plainNumber} from './chart-labels.js'

// ECharts GL 的轴文字共用 256px 纹理块，超宽文字会采样到相邻内容。
// 图内只画轴标识和短刻度，字段全名由图外的 HTML 排版。
export function jointAxes(axes,fieldLabel,compact=false){
  const fontSize=compact?10:12
  return axes.map(({name,unit,kind,categories},i)=>{
    const date=kind==='date'
    function tick(v){
      if(date)return new Date(v).toISOString().slice(compact?2:0,10)
      const text=categories?String(v).replace(/\s+/g,' '):plainNumber(v)
      return format.truncateText(text,compact?42:84,fontSize+'px sans-serif','…')
    }
    // X 和 Z 从同一顶点向左标注，使用相同的间距会叠印两个起始值。
    const margin=[compact&&!date&&!categories?21:16,8,5][i]
    const interval=categories?Math.max(0,Math.ceil(categories.length/(compact?4:7))-1):undefined
    return {
      title:fieldLabel(name)+(unit?'（'+unit+'）':''),
      option:{
        name:'XYZ'[i],type:categories?'category':'value',data:categories,scale:true,
        nameGap:margin+(date||categories?28:21),
        axisLabel:{formatter:tick,fontSize,margin,interval},
        splitNumber:compact?3:5,
      },
      valueLabel:v=>categories?.[v]??(date?new Date(v).toISOString():plainNumber(v)),
    }
  })
}

export function pointText(axes,{seriesName,value}){
  return [seriesName,...axes.map(({option,valueLabel},i)=>option.name+'  '+valueLabel(value[i]))].join('\n')
}
