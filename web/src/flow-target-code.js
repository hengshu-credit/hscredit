// 将已有字段条件还原为原生 target 字典，保留旧比较条件对缺失值的处理。
function pythonValue(value){
  if(value==null)return 'None'
  if(typeof value==='boolean')return value?'True':'False'
  if(Array.isArray(value))return '['+value.map(pythonValue).join(', ')+']'
  return JSON.stringify(value)
}
export function dictionaryCode(config){
  if(config.label_mode==='python')return config.target_code||''
  if(typeof config.target==='string')return config.target
  const entries=config.target||{}
  const lines=(config.target_order?.length?config.target_order:Object.keys(entries)).map(name=>{
    const v=entries[name]
    let expr
    if(!v||typeof v!=='object'||Array.isArray(v)||!('field' in v))expr=pythonValue(v)
    else{
      const col='df['+pythonValue(v.field)+']'
      expr=v.operator?'lambda df: ('+col+' '+v.operator+' '+pythonValue(v.value)+').astype(float).where('+col+'.notna())':'lambda df: '+col
    }
    return '    '+pythonValue(name)+': '+expr+','
  })
  return ['{',...lines,'}'].join('\n')
}
