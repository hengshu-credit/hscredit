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

// 数据管理和探索都要将特征名从多标签的统计详情中提到最左侧，保留原始取值键。
export function fieldSummaryColumns(result,reportLabel=name=>name){
  const raw=result?.summary||[]
  const groups=result?.summary_columns?.length?result.summary_columns:Object.keys(raw[0]||{}).map(key=>({key,label:key}))
  const id=groups.flatMap(col=>col.children||[col]).find(col=>col.label==='特征名')?.key||'特征名'
  const columns=[{key:id,label:'字段',fixed:'left'}]
  for(const column of groups){
    if(column.children){
      const children=column.children.filter(c=>c.key!==id)
      if(children.length)columns.push({...column,label:reportLabel(column.label),children})
    }else if(column.key!==id)columns.push({...column,label:reportLabel(column.label)})
  }
  return columns
}

// 行序跟随分析轴。
export function fieldSummaryTable(result,fields,reportLabel=name=>name){
  const columns=fieldSummaryColumns(result,reportLabel)
  const id=columns[0].key
  const byField=new Map((result?.summary||[]).map(row=>[row[id],row]))
  return {columns,rows:fields.map(name=>byField.get(name)||{[id]:name})}
}
