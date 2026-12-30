import {treeQuantity} from './decision-tree.js'
import {strategyChart} from './strategy-preview.js'
import {sortHeaderRows} from './header-filters.js'

// 两张表的节点属性只存一次。指标键使用标签序号，不从可能同名或带分隔符的表头反推。
const identifiers=[
  {key:'节点编号',label:'节点编号',minWidth:96,fixed:'left'},
  {key:'是否叶子',label:'是否叶子',minWidth:92},
  {key:'是否调整',label:'是否调整',minWidth:92},
  {key:'指标含义',label:'节点条件',minWidth:230},
]
const metrics=['样本总数','样本占比','好样本数','坏样本数','坏样本率','LIFT值','坏账改善','风险拒绝比']
const volumes=new Set(['样本总数','好样本数','坏样本数'])
const rates=new Set(['样本占比','坏样本率','坏账改善','风险拒绝比'])

export function statisticValue(label,value,amount=false){
  if(value==null)return '—'
  if(typeof value!=='number')return value
  if(volumes.has(label))return treeQuantity(value,amount)
  if(rates.has(label))return (value*100).toFixed(2)+'%'
  return label==='节点编号'?String(value):value.toFixed(4)
}

function aligned(rows,source){
  const byId=new Map(source.map(row=>[row.节点编号,row]))
  return rows.map(row=>byId.get(row.节点编号)??{节点编号:row.节点编号})
}

export function nodeStatistics(result,primary,targetLabel=name=>name){
  const sources=[{label:result.node_primary_label||primary,nodes:result.nodes,amount_nodes:result.amount_nodes},...result.node_labels||[]]
  const labels=sources.map(source=>targetLabel(source.label))
  const rows=result.nodes.map(row=>Object.fromEntries(identifiers.map(({key})=>[key,row[key]])))
  const bases=[{basis:'order',label:'订单口径',source:'nodes'}]
  if(result.amount_nodes)bases.push({basis:'amount',label:'金额口径',source:'amount_nodes'})
  const columns=metrics.filter(metric=>Object.hasOwn(result.nodes[0]||{},metric))
  const panes=bases.map(({basis,label,source})=>({
    basis,label,columns:[...identifiers],
    format:(key,value)=>statisticValue(key,value,basis==='amount'),
    series:sources.map(data=>aligned(rows,data[source]||[])),
  }))
  for(const [index,label] of labels.entries()){
    // 相同的列宽让两张表横向滚动时仍按标签和指标对齐。金额列按实际显示位数留白。
    const widths=columns.map(name=>{
      if(!volumes.has(name)&&name!=='风险拒绝比')return 104
      let width=volumes.has(name)?100:104
      for(const pane of panes)for(const row of pane.series[index]){
        width=Math.max(width,pane.format(name,row[name]).length*8+24)
      }
      return width
    })
    for(const pane of panes){
      const children=columns.map((name,col)=>{
        const key=pane.basis+'_'+index+'_'+name
        pane.series[index].forEach((source,i)=>{rows[i][key]=source[name]??null})
        return {key,label:name,minWidth:widths[col]}
      })
      if(labels.length>1)pane.columns.push({key:pane.basis+'_'+index,label,children})
      else pane.columns.push(...children)
    }
  }
  return {labels,panes,rows}
}

export function nodeDistributions(stats,index,mode){
  let maximum=0
  for(const pane of stats.panes)for(const row of pane.series[index]){
    if(row.样本总数)maximum=Math.max(maximum,100*row.坏样本数/row.样本总数)
  }
  const rateMax=stats.panes.length>1?Math.max(5,Math.ceil(maximum/5)*5):undefined
  return stats.panes.map(pane=>({...pane,chart:strategyChart(pane.series[index],mode,pane.basis,rateMax)}))
}

export function nodeTableRows(stats,panes,query,sort){
  const term=query.trim().toLowerCase()
  const shown=term?stats.rows.filter(row=>panes.some(pane=>pane.columns.some(group=>
    (group.children||[group]).some(col=>String(row[col.key]??'').toLowerCase().includes(term)||
      String(pane.format(col.label,row[col.key])).toLowerCase().includes(term))))):stats.rows
  return sortHeaderRows(shown,sort)
}
