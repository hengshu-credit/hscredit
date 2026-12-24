import {binValue} from './pair-binning.js'

const details=new Set(['分箱详情','规则详情','统计详情','分布详情'])
const binKeys=new Set(['指标名称','指标含义','逾期标签','分箱','分箱标签','样本总数','样本占比'])
const widths={指标名称:156,指标含义:156,分箱标签:160,逾期标签:180,规则详情:240}

// 部分历史任务通过 pandas.to_json 直接保存了二元组列名。
function tupleColumn(key){
  const parts=key.match(/^\((['"])((?:\\.|(?!\1)[^\\])*)\1, (['"])((?:\\.|(?!\3)[^\\])*)\3\)$/)
  if(parts)return [parts[2],parts[4]].map(text=>text.replace(/\\(['"\\])/g,'$1'))
}

function legacyColumns(keys){
  const separator=' / '
  const model=keys.includes('模型名称')&&keys.some(key=>key.startsWith('KS / ')||key.startsWith('AUC / '))
  const grouped=keys.some(key=>key.includes(separator)&&details.has(key.split(separator,1)[0]))
  if(model||grouped){
    // 分箱口径名称可以含分隔符，模型对比则是「指标 / 数据集」。
    return keys.map(key=>{
      const split=model?key.indexOf(separator):key.lastIndexOf(separator)
      return split<0?['',key]:[key.slice(0,split),key.slice(split+separator.length)]
    })
  }
  if(keys.some(key=>key.startsWith("('")||key.startsWith('("'))){
    const parts=keys.map(tupleColumn)
    if(parts.every(Boolean)&&parts.some(([group])=>details.has(group)))return parts
  }
  // 单标签及长表没有父级列，行标签仍属于分箱详情。
  if(keys.includes('指标名称')&&keys.includes('分箱标签')&&keys.includes('样本总数')){
    return keys.map(key=>[binKeys.has(key)?'分箱详情':'风险指标',key])
  }
}

export function reportColumns(rows,reportLabel=name=>name,headers){
  const keys=Object.keys(rows[0]||{})
  const parts=headers&&keys.every(key=>Array.isArray(headers[key]))?keys.map(key=>headers[key]):legacyColumns(keys)
  if(!parts)return []
  const groups=new Map(),columns=[]
  for(const [i,key] of keys.entries()){
    const [group,name]=parts[i]
    // 排序和取值始终使用完整原键，显示名相同的标签也不能互相覆盖。
    if(!group||!name){
      columns.push({key,label:reportLabel(group||name)})
      continue
    }
    if(!groups.has(group)){
      const title=details.has(group)||group==='风险指标'?group:reportLabel(group)
      const column={key:group,label:title,children:[]}
      columns.push(column)
      groups.set(group,column)
    }
    const label=reportLabel(name)
    const minWidth=Object.hasOwn(widths,name)?widths[name]:Math.max(100,40+12*label.length)
    groups.get(group).children.push({key,label,minWidth})
  }
  return columns
}

export function featureBinValue(key,value){
  if(typeof value==='number'){
    if(key.endsWith('占比')||key.endsWith('坏账改善'))return (100*value).toFixed(2)+'%'
    if(key.endsWith('风险拒绝比'))return value.toFixed(4)
    if(/(IV|WOE|KS)值$/.test(key))return value.toFixed(6)
  }
  return binValue(key,value)
}
