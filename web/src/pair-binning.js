import {distributionAxes} from './chart-labels.js'

// 按分箱编号关联二维图、合并区域与网格明细。展示用的区间文本可能舍入，不能作为键。
export const pairMetrics=['坏样本率','样本占比','样本总数','LIFT值','坏账改善','风险拒绝比']
export const binMetrics=['样本总数','样本占比','好样本数','坏样本数','坏样本率','LIFT值','分档WOE值','分档IV值','分档KS值']

export function binValue(key,value){
  if(value==null||value==='')return '—'
  if(typeof value!=='number')return value
  if(['样本占比','坏样本率','坏账改善'].includes(key)||key.endsWith('风险拒绝比'))return (100*value).toFixed(2)+'%'
  if(key.endsWith('值'))return value.toFixed(4)
  if(key==='二维分箱'&&value===-3)return '未分配'
  if(['分箱','二维分箱'].includes(key)&&value===-2)return '特殊值'
  return value.toLocaleString()
}

export function gridRows(rows){
  return rows.map(row=>{
    const item={...row}
    if(!item.样本总数){
      for(const k of ['坏样本率','LIFT值','分档WOE值','分档IV值','分档KS值','坏账改善','风险拒绝比'])item[k]=null
    }
    return item
  })
}

// 旧版探索接口只返回逐格计数。保留区域标签，先汇总好坏样本再重算指标，不能对格子的比率求平均。
export function mergedBins(grid,clip=null){
  const byId=new Map()
  for(const cell of grid){
    const id=cell.二维分箱
    if(id==null||id===-3)continue
    if(!byId.has(id))byId.set(id,{分箱:id,分箱标签:cell.二维分箱标签,样本总数:0,好样本数:0,坏样本数:0})
    const row=byId.get(id)
    for(const k of ['样本总数','好样本数','坏样本数'])row[k]+=cell[k]
  }
  const rows=[...byId.values()].sort((a,b)=>(a.分箱<0)-(b.分箱<0)||a.分箱-b.分箱)
  const sum=f=>rows.reduce((total,row)=>total+f(row),0)
  const total=sum(r=>r.样本总数),bad=sum(r=>r.坏样本数),good=sum(r=>r.好样本数)
  const smoothGood=sum(r=>r.好样本数||1e-10),smoothBad=sum(r=>r.坏样本数||1e-10)
  for(const row of rows){
    row.样本占比=total?row.样本总数/total:0
    row.坏样本率=row.样本总数?row.坏样本数/row.样本总数:null
    row.LIFT值=bad&&row.样本总数?row.坏样本率*total/bad:null
    const p=(row.坏样本数||1e-10)/smoothBad,q=(row.好样本数||1e-10)/smoothGood
    const woe=good&&bad?Math.log(p/q):0
    row.分档WOE值=clip==null?woe:Math.max(-clip,Math.min(clip,woe))
    row.分档IV值=(p-q)*row.分档WOE值
  }
  const ordered=rows.filter(r=>r.分箱>=0)
  if(ordered.at(-1)?.坏样本率>ordered[0]?.坏样本率)ordered.reverse()
  let cumGood=0,cumBad=0
  for(const row of [...ordered,...rows.filter(r=>r.分箱<0)]){
    cumGood+=row.好样本数
    cumBad+=row.坏样本数
    row.分档KS值=good&&bad?Math.abs(cumGood/good-cumBad/bad):0
  }
  return rows
}

export function pairMatrix(rows,metric){
  const index=new Map(),columns=new Map()
  for(const row of rows){
    if(row.分箱<0)continue
    const i=row.特征1分箱,j=row.特征2分箱
    if(!index.has(i))index.set(i,{id:i,label:row.特征1标签,cells:new Map()})
    columns.set(j,{id:j,label:row.特征2标签})
    index.get(i).cells.set(j,row)
  }
  const sorted=axis=>[...axis.values()].sort((a,b)=>(a.id<0)-(b.id<0)||a.id-b.id)
  const x=sorted(columns),y=sorted(index),seen=new Set()
  let min=0,max=0
  const matrix=y.map((line,i)=>x.map(({id},j)=>{
    const row=line.cells.get(id)
    const region=row?.二维分箱
    const value=row?.样本总数?row[metric]:null
    const assigned=region!=null&&region>=0
    const first=assigned&&!seen.has(region)
    if(first)seen.add(region)
    if(value!=null){min=Math.min(min,value);max=Math.max(max,value)}
    const edge=(r,c)=>assigned&&y[r]?.cells.get(x[c]?.id)?.二维分箱!==region
    return {row,value,region,first,edges:{top:edge(i-1,j),right:edge(i,j+1),bottom:edge(i+1,j),left:edge(i,j-1)}}
  }))
  return {x,y,matrix,min,max}
}

// 总览和单图使用相同的网格口径，每个指标独立着色，避免样本总数压缩比率的色阶。
export function pairViews(rows,selected='全部'){
  const metrics=pairMetrics.filter(key=>rows.some(row=>row[key]!=null))
  const active=metrics.includes(selected)?selected:'全部'
  const charts=(active==='全部'?metrics:[active]).map(metric=>{
    const chart=pairMatrix(rows,metric)
    return {...chart,key:metric,bound:Math.max(Math.abs(chart.min),chart.max)}
  })
  return {metrics,active,charts}
}

// 沿用网格的行列次序。二维特殊箱只有合并计数，不能强制分配至某一行或列。
export function jointDistribution(rows){
  const {x,y,matrix}=pairMatrix(rows,'样本总数')
  const axes=distributionAxes(x.map(bin=>bin.label),{top:55})
  if(x.length<=10)delete axes.dataZoom
  return {
    ...axes,legend:{type:'scroll',top:0},tooltip:{trigger:'axis',axisPointer:{type:'shadow'}},
    yAxis:{name:'样本数',type:'value',minInterval:1},
    series:y.map((bin,i)=>({
      type:'bar',stack:'样本数',barMaxWidth:84,name:bin.id+' · '+bin.label,
      data:matrix[i].map(cell=>cell.value??0),
    })),
  }
}
