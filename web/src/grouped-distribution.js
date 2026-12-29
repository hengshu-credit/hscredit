import {binLabel,distributionAxes} from './chart-labels.js'
import {distributionRows,fieldChart} from './explore-formats.js'

// 合计和空分组都是可筛选的行，不能和用户数据里的同名类别混用。
export const groupLabel=name=>name===''?'（空字符串）':name==='合计'||name==='全部分组'?name+'（原值）':name
const hasOutcome=dist=>dist.distribution.some(bin=>bin['坏样本']!=null)
const sparseDistribution=dist=>dist.distribution.length*dist.group_distributions?.length>10000

// 服务端按整体分布的桶序号返回非零格。只对图表当前可见的分组补齐公共坐标。
export function groupBuckets(dist,group){
  const labelled=hasOutcome(dist)
  const rows=dist.distribution.map(bin=>({区间:bin['区间'],样本数:0,...(labelled?{坏样本:0}:{})}))
  for(const [i,n,bad] of group.counts){
    rows[i]['样本数']=n
    if(labelled)rows[i]['坏样本']=bad
  }
  return rows
}

function visibleBuckets(dist,options){
  return dist.kind==='boolean'&&options.showEmpty===false?dist.distribution.filter(row=>row['样本数']>0):dist.distribution
}

// 合计使用全量分布，分母为当前分组实际进入分布的样本数。零分母不显示百分比。
export function groupedDistributionRows(dist,groups=dist.group_distributions,includeTotal=true,options={}){
  const result=[],labelled=hasOutcome(dist)
  const sparse=groups.length>1&&sparseDistribution(dist)
  function append(name,entries){
    let total=0,badTotal=0
    for(const [,n,bad] of entries){total+=n;badTotal+=bad||0}
    function add(bin,n,bad){
      const row={分组标签:name,区间:bin,样本数:n,组内占比:total?n/total:null}
      if(labelled)Object.assign(row,{好样本:n-bad,坏样本:bad,坏样本率:n?bad/n:null})
      result.push(row)
    }
    for(const [i,n,bad] of entries){
      if(!n&&dist.kind==='boolean'&&options.showEmpty===false)continue
      const bin=binLabel(dist.distribution[i]['区间'],dist.kind)
      add(bin==='合计'?'合计（原值）':bin,n,bad)
    }
    add('合计',total,badTotal)
  }
  const entries=rows=>rows.map((bin,i)=>[i,bin['样本数'],bin['坏样本']])
  for(const group of groups)append(groupLabel(group.name),sparse?group.counts:entries(groupBuckets(dist,group)))
  if(includeTotal)append('合计',entries(dist.distribution))
  return result
}

export function groupOverview(dist){
  const rows=(dist.by_group||[]).map(row=>({...row,分组标签:groupLabel(row['分组标签'])}))
  if(dist.group_total)rows.push({...dist.group_total,分组标签:'合计'})
  return rows
}

// 全体样本的均值、分位数、唯一值数及模型指标直接取总表的原始统计值。
export function groupedFieldTable(total,groups){
  const [field,...metrics]=total.columns
  const index=groups.map(group=>({
    name:groupLabel(group.name),rows:new Map(group.summary.map(row=>[row[field.key],row])),
  }))
  const rows=total.rows.flatMap(all=>[
    ...index.map(group=>({...group.rows.get(all[field.key]),[field.key]:all[field.key],分组标签:group.name})),
    {...all,分组标签:'合计'},
  ])
  const columns=[{...field,minWidth:180},{key:'分组标签',label:'分组标签',fixed:'left',minWidth:140},...metrics]
  return {rows,columns}
}

function comparisonChart(dist,format,groups,options){
  const labels=groups.map(g=>groupLabel(g.name))
  if(format==='box'){
    const category={type:'category',data:labels,axisLabel:{hideOverlap:true}}
    const measure={type:'value',scale:true,name:dist.kind==='text'?'字符数':''}
    return {tooltip:{trigger:'item'},xAxis:options.horizontal?measure:category,yAxis:options.horizontal?category:measure,
      series:[{name:'最小值 / Q1 / 中位数 / Q3 / 最大值',type:'boxplot',layout:options.horizontal?'vertical':'horizontal',
        semanticRole:'groupBox',data:groups.map((g,i)=>({name:labels[i],value:g.five_number?.length?g.five_number:['-','-','-','-','-']}))}]}
  }
  const indexes=dist.distribution.flatMap((row,i)=>dist.kind==='boolean'&&options.showEmpty===false&&!row['样本数']?[]:[i])
  const bins=indexes.map(i=>binLabel(dist.distribution[i]['区间'],dist.kind))
  const legend={type:'scroll',top:0}
  if(format==='pie'){
    const series=groups.map((g,i)=>{
      const rows=groupBuckets(dist,g)
      return {type:'pie',name:labels[i],top:28,bottom:2,left:100*i/groups.length+'%',width:100/groups.length+'%',
        radius:['24%','78%'],stillShowZeroSum:false,label:{show:options.pieLabels==='show'||(options.pieLabels!=='hide'&&bins.length<=3),position:'inside',formatter:'{d}%'},
        data:indexes.map((index,j)=>({name:bins[j],value:rows[index]['样本数']}))}
    })
    return {legend,tooltip:{trigger:'item'},series}
  }
  const cumulative=format==='cumulative'
  const counts=cumulative?{type:'value',name:'累计占比（%）',min:0,max:100}:{type:'value',name:'样本数',minInterval:1}
  const series=groups.map((g,i)=>{
    const rows=groupBuckets(dist,g)
    const total=g.counts.reduce((sum,[,n])=>sum+n,0)
    let sum=0
    const data=indexes.map(index=>{
      const n=rows[index]['样本数']
      if(!cumulative)return n
      sum+=n
      return total?100*sum/total:null
    })
    return {name:labels[i],type:format==='bar'||format==='rank'?'bar':'line',showSymbol:bins.length<30,data}
  })
  if(format==='rank')return {legend,xAxis:counts,yAxis:{type:'category',inverse:true,data:bins},series}
  return {...distributionAxes(bins),legend,yAxis:counts,series}
}

// 负数只用于选择器，真实分组即使叫「合计」或「-1」也按字符串精确定位。
export function distributionView(dist,format,options={},selection=-1,page=1){
  const groups=dist.group_distributions||[]
  const index=selection===-2?-2:groups.findIndex(g=>g.name===selection)
  const group=groups[index]
  const compare=groups.length>0&&index===-1
  const selected=group?{...dist,...group,target_boxes:undefined,distribution:groupBuckets(dist,group)}:dist
  const visible={...selected,distribution:visibleBuckets(selected,options)}
  const size=format==='pie'?3:8
  const pages=compare&&format!=='table'?Math.ceil(groups.length/size):1
  const current=Math.min(page,pages),start=(current-1)*size
  const shown=groups.slice(start,start+size)
  const view={dist:visible,groups,index,pages,current,overview:groupOverview(dist)}
  if(format==='table'){
    const included=compare?groups:group?[group]:[]
    view.rows=groups.length?groupedDistributionRows(dist,included,!group,options):distributionRows(visible)
    view.sparse=compare&&sparseDistribution(dist)
  }else if(compare){
    view.option=comparisonChart(dist,format,shown,options)
    if(format==='pie')view.pieLabels=shown.map(g=>groupLabel(g.name))
  }else view.option=fieldChart(visible,format,options)
  return view
}
