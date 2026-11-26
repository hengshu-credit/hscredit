import {binLabel, distributionAxes} from './chart-labels.js'

export function distributionOption(result){
  const rows=result?.distribution||[],date=result?.kind==='date'
  const axes=distributionAxes(rows.map(r=>binLabel(r['区间'],result.kind)))
  return {
    ...axes,
    xAxis:{...axes.xAxis,boundaryGap:!date},
    yAxis:{type:'value',name:'样本数',minInterval:1},
    series:[{name:'样本数',type:date?'line':'bar',data:rows.map(r=>r['样本数']),...(date?{showSymbol:rows.length<=30,areaStyle:{opacity:.1}}:{itemStyle:{borderRadius:0}})}],
  }
}

// 直接投影已返回的 summary 行；不创建第二套统计口径，多标签保留分组。
export function summaryRows(result,feature){
  const columns=result?.summary_columns||[]
  const flat=columns.flatMap(c=>c.children?c.children.map(child=>({...child,group:c.label})):[{...c,group:''}])
  const fieldKey=flat.find(c=>c.label==='特征名')?.key||'特征名'
  const row=(result?.summary||[]).find(row=>row[fieldKey]===feature)
  if(!row)return []
  const fields=flat.length?flat:Object.keys(row).map(key=>({key,label:key,group:''}))
  return fields.filter(c=>c.key!==fieldKey&&Object.hasOwn(row,c.key)).map(c=>({group:c.group,name:c.label,value:row[c.key]}))
}
