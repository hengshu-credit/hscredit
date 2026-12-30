import {featureBinValue} from './report-columns.js'

// 分箱坐标在所有标签间共用，样本数、占比等则按各标签自己的有效样本展示。
const identifiers=['分箱','二维分箱','分箱标签']
const metadata=['二维分箱标签','特征1分箱','特征1标签','特征2分箱','特征2标签','指标名称','指标含义']
const preferred=['样本总数','样本占比','好样本数','坏样本数','坏样本率','LIFT值','分档WOE值','分档IV值','指标IV值','分档KS值']
const amountNames={
  样本总数:'金额合计',好样本数:'好样本金额',坏样本数:'坏样本金额',坏样本率:'金额坏率',
  样本占比:'金额占比',好样本占比:'好样本金额占比',坏样本占比:'坏样本金额占比',
  累积好样本数:'累积好样本金额',累积坏样本数:'累积坏样本金额',
}
const money=new Intl.NumberFormat('zh-CN',{minimumFractionDigits:2,maximumFractionDigits:2})

export function binTableValue(label,value){
  if(typeof value==='number'){
    if(label==='金额合计'||label.endsWith('样本金额'))return money.format(value)
    if(label==='金额坏率')return (value*100).toFixed(2)+'%'
  }
  return featureBinValue(label,value)
}

function tableRows(view,part){
  return (typeof part==='number'?view?.marginals?.[part]:view?.[part])||[]
}

export function binTablePanes(tables,part='rows',targetLabel=name=>name){
  const labels=tables.map(t=>targetLabel(t.label))
  const panes=[]
  for(const basis of ['order','amount']){
    const sources=tables.map(t=>tableRows(t[basis],part))
    const bins=new Map(),keys=new Set()
    for(const rows of sources)for(const row of rows){
      if(!bins.has(row.分箱))bins.set(row.分箱,row)
      for(const key of Object.keys(row))keys.add(key)
    }
    if(!bins.size)continue
    const merged=part==='rows'&&tables[0]?.order?.grid
    const names=part==='grid'?{分箱:'网格编号',分箱标签:'网格区间'}:merged?{分箱:'二维分箱',分箱标签:'合并分箱区间'}:{}
    const labelWidth=merged?318:part==='grid'?235:168
    const ids=identifiers.filter(k=>keys.has(k))
    const extras=metadata.filter(k=>keys.has(k))
    const columns=ids.map(key=>({key,label:names[key]||key,minWidth:key==='分箱标签'?labelWidth:94,fixed:'left'}))
    const fixedWidth=columns.reduce((sum,c)=>sum+c.minWidth,0)
    const output=new Map()
    for(const [id,source] of bins)output.set(id,Object.fromEntries([...ids,...extras].map(key=>[key,source[key]])))
    const metrics=[...new Set([...preferred,...keys])].filter(k=>keys.has(k)&&!ids.includes(k)&&!extras.includes(k))
    const groups=[]
    for(const [index,rows] of sources.entries()){
      const display=labels[index]
      const name=labels.indexOf(display)===labels.lastIndexOf(display)?display:tables[index].label
      const label=name+(index===0&&tables.length>1?'（主标签）':'')
      groups.push({label})
      // 列键按标签位置生成，标签名称可重复显示或包含分隔符。
      const children=metrics.map(metric=>{
        const key=index+'_'+metric
        for(const row of rows)output.get(row.分箱)[key]=row[metric]??null
        const amountLabel=amountNames[metric]||metric
        const minWidth=Math.max(108,amountLabel.length*13+42)
        return {key,label:basis==='amount'?amountLabel:metric,minWidth}
      })
      columns.push({key:'label'+index,label,children})
    }
    for(const key of extras)columns.push({key,label:key,minWidth:key.endsWith('分箱')?110:192})
    panes.push({basis,columns,groups,fixedWidth,rows:[...output.values()]})
  }
  return panes
}
