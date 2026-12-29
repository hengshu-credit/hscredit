import {fieldValue,filterRows,valueLabel} from './table-filters.js'

// 可选值受其他列约束，当前列可继续增加选项。保留被其他条件排除的已选值，方便直接取消。
export function headerOptions(rows,fields,conditions,column,format){
  const others=conditions.filter(item=>item.key!==column.key)
  const counts=new Map()
  for(const row of filterRows(rows,fields,others)){
    const value=fieldValue(row,column)
    counts.set(value,(counts.get(value)||0)+1)
  }
  for(const value of conditions.find(item=>item.key===column.key)?.values||[]){
    if(!counts.has(value))counts.set(value,0)
  }
  return Array.from(counts,([value,count])=>{
    const label=value==null||value===''||value==='缺失值'||value==='空字符串'
      ?valueLabel(value):String(format(value,column))
    return {value,count,label}
  })
}

export function searchOptions(options,query){
  const term=query.trim().toLowerCase()
  if(!term)return options
  return options.filter(({value,label})=>label.toLowerCase().includes(term)||String(value??'').toLowerCase().includes(term))
}

// 表格本身只收到一页数据，启用表头筛选时必须在分页之前按原始值排序。
const collator=new Intl.Collator('zh-CN',{numeric:true})
export function sortHeaderRows(rows,sort){
  if(!sort?.order)return rows
  const {prop,order}=sort,direction=order==='ascending'?1:-1
  return [...rows].sort((a,b)=>{
    const x=a[prop],y=b[prop]
    if(x==null||y==null)return Number(x==null)-Number(y==null)
    return direction*(typeof x==='number'&&typeof y==='number'?x-y:collator.compare(x,y))
  })
}
