// 模型对比以指标为一级表头，特征摘要和分箱表以指标为末级表头。
export function isKsMetric(name){
  return typeof name==='string'&&/(?:^|[^a-z])KS值?(?:[（(][^（）()]*[）)])?$/i.test(name.trim())
}

export function ksColumns(columns){
  const keys=new Set()
  for(const column of columns){
    const group=column.children&&isKsMetric(column.key)
    for(const {key,label} of column.children||[column]){
      if(group||isKsMetric(label)||isKsMetric(key)||(!column.children&&/^KS值? \/ /i.test(key)))keys.add(key)
    }
  }
  return keys
}

export function isFeatureSummary(keys){
  const names=new Set(keys.map(key=>key.split(' / ').at(-1)))
  return names.has('字段类型')&&names.has('缺失率')&&names.has('样本数')
}

// 与 hscredit.utils.colors 的指标配色一致，摘要中的其他比率取自品牌色卡。
const metricColors=[
  [/(缺失率|空值率|缺失占比)$/, '#EC2D59'],
  [/零值率$/, '#FE7715'],
  [/负值率$/, '#D4145A'],
  [/重复率$/, '#C56CF0'],
  [/众数占比$/, '#2639E9'],
  [/(坏样本率|坏客户率|坏账率|坏率|逾期率|命中率|坏样本占比|坏客户占比|正样本占比)$/, '#F76E6C'],
  [/(好样本率|好客户率|好样本占比|好客户占比|负样本占比)$/, '#2639E9'],
  [/(占比|通过率)$/, '#BADC58'],
  [/率$/, '#E15F41'],
]

const percentileName=/^\d+(?:\.\d+)?%$/
export function metricColor(name,hasQuantiles=false){
  if(typeof name!=='string')return
  if(isKsMetric(name))return '#E52DD0'
  const label=name.trim().replace(/[（(][^（）()]*[）)]$/,'').trim()
  if(hasQuantiles&&percentileName.test(label))return '#BADC58'
  return metricColors.find(([pattern])=>pattern.test(label))?.[1]
}

export function metricFill(color,value,min=0,max=1){
  if(!color||!Number.isFinite(value))return
  const fraction=(value-min)/(max-min)
  const intensity=Number((100*Math.min(1,Math.max(0,fraction))).toFixed(3))
  return {
    backgroundColor:`color-mix(in srgb, ${color} calc(${intensity}% * var(--metric-tint, .48)), var(--table-row))`,
    fontVariantNumeric:'tabular-nums',textAlign:'right',
  }
}

// 在整份结果上确定色阶，不随前端排序、搜索或翻页重算。分组和分箱合计不拉伸明细的色阶。
export function metricStyles(columns,rows,{hasQuantiles=false,totalKey,fixed=false}={}){
  const scales=new Map()
  // 各分位区间代表同一指标，相等的占比在横向比较时也应呈现同一深浅。
  const percentileScale={color:'#BADC58',min:Infinity,max:-Infinity,unit:1}
  const totals=new Set()
  const leaves=columns.flatMap(col=>col.children||[col])
  const totalKeys=leaves.filter(c=>c.key===totalKey||['分箱','分箱标签'].includes(c.label??c.key)).map(c=>c.key)
  if(totalKeys.length){
    for(const row of rows)if(totalKeys.some(key=>['合计','总计'].includes(row[key])))totals.add(row)
  }
  for(const col of columns){
    for(const {key,label} of col.children||[col]){
      const names=[label,...String(key).split(' / ').reverse()]
      if(col.children)names.push(col.key??col.label)
      const name=names.find(n=>metricColor(n,hasQuantiles))
      if(!name)continue
      const scale=percentileName.test(name)?percentileScale:{
        color:metricColor(name,hasQuantiles),min:Infinity,max:-Infinity,unit:/[（(]%[）)]$/.test(name)?100:1,
      }
      if(!fixed)for(const row of rows){
        const value=row[key]
        if(!Number.isFinite(value)||totals.has(row))continue
        scale.min=Math.min(scale.min,value)
        scale.max=Math.max(scale.max,value)
      }
      scales.set(key,scale)
    }
  }
  // 单行、常量列和服务端分页用指标本身的范围；带（%）的列已经乘过 100。
  for(const scale of scales.values())if(!(scale.min<scale.max)){
    scale.min=0
    scale.max=scale.unit
  }
  return (row,key)=>{
    if(!row||totals.has(row)||!Number.isFinite(row[key]))return
    const scale=scales.get(key)
    if(scale)return metricFill(scale.color,row[key],scale.min,scale.max)
    return metricFill(metricColor(row.统计项??row.指标,hasQuantiles),row[key])
  }
}

// 历史工作簿只有显示文本。只为没有原生条件格式的指标补色，跨页使用统一标尺。
export function workbookMetricStyle(cell,color){
  if(!color||!cell.numeric||cell.fill||cell.bar||!cell.text.trim())return
  const text=cell.text.trim()
  const value=text.endsWith('%')?Number(text.slice(0,-1))/100:Number(text)
  if(value>=0&&value<=1)return metricFill(color,value)
}
