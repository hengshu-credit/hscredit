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

// 以 KS 的实际取值范围为标尺，单行、筛选或翻页时同一数值的条长保持不变。
export function ksStyle(value){
  if(!Number.isFinite(value))return
  const width=Number(Math.min(100,Math.max(0,value*100)).toFixed(3))
  return {
    backgroundImage:'linear-gradient(to right, #e52dd04d '+width+'%, transparent '+width+'%)',
    backgroundSize:'100% 68%',backgroundPosition:'center',backgroundRepeat:'no-repeat',
    fontVariantNumeric:'tabular-nums',textAlign:'right',
  }
}

// 历史工作簿只有显示文本。无原生规则时才补数据条，避免覆盖用户指定的色阶。
export function workbookKsBar(cell){
  if(!cell.numeric||cell.fill||cell.bar||!cell.text.trim())return
  const text=cell.text.trim()
  const width=text.endsWith('%')?Number(text.slice(0,-1)):Number(text)*100
  if(Number.isFinite(width)&&width>=0&&width<=100)return {from:0,to:width,color:'#E52DD0'}
}
