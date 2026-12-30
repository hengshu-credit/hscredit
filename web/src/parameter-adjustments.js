export const monotonicLabels={monotonic:'单调性约束',monotonic_x:'X 轴单调性约束',monotonic_y:'Y 轴单调性约束'}
const trendLabels={false:'不限制',true:'自动判断',auto:'自动判断',auto_asc_desc:'自动递增或递减',auto_heuristic:'启发式自动判断',ascending:'递增',descending:'递减',peak:'单峰',valley:'单谷',peak_heuristic:'启发式单峰',valley_heuristic:'启发式单谷',convex:'凸形',concave:'凹形'}
export function emptyLabel(s){
  if(['method_x','method_y'].includes(s.key))return '沿用分箱方法'
  if(['monotonic_x','monotonic_y'].includes(s.key))return '沿用二维单调性约束'
  return s.scope?'未指定':'未选择'
}
export function optionLabel(s,v){
  if(v===null)return s.default===null?emptyLabel(s):'默认'
  if(Object.hasOwn(monotonicLabels,s.key)){
    const name=typeof v==='boolean'?(v?'True':'False'):v
    return trendLabels[v]?name+'（'+trendLabels[v]+'）':name
  }
  return String(v)
}

export function splitExample(key){
  if(key==='user_splits')return `{"评分":[10,np.nan,20],"类别":[[null],[""],['""'],["A","B"]]}`
  return key.startsWith('special_codes')?'[null, "", -999]':'[10, np.nan, 20]'
}

// 表单和底层参数可能同名，始终按完整 ID 记录顺序。只持久化 ID，不额外保存参数值。
export function adjustedValues(specs,{values,overrides}){
  const entries=new Map()
  for(const s of specs){
    const value=values[s.key]===undefined?s.default:values[s.key]
    if((!s.when||s.when(values))&&JSON.stringify(value)!==JSON.stringify(s.default))entries.set(s.key,value)
  }
  for(const [scope,params] of Object.entries(overrides)){
    for(const [name,value] of Object.entries(params))entries.set(scope+'.'+name,value)
  }
  return entries
}

export function adjustmentOrder(previous,before,after,touched=[]){
  const ordered=new Set([...previous,...after.keys()].filter(key=>after.has(key)))
  // 直接编辑、批量添加与完整 JSON 都可能多次改动同一项，最终生效的那一次排在后面。
  for(const key of [...after.keys(),...touched]){
    if(!after.has(key)||JSON.stringify(before.get(key))===JSON.stringify(after.get(key)))continue
    ordered.delete(key)
    ordered.add(key)
  }
  return [...ordered]
}
