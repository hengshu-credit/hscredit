// 对比当前表单实际提交的配置。后端补齐的默认值与原始输入分开处理。
function sameSetting(actual,expected){
  if(Array.isArray(expected))return Array.isArray(actual)&&actual.length===expected.length&&expected.every((v,i)=>sameSetting(actual[i],v))
  if(expected&&typeof expected==='object'){
    return !!actual&&Object.keys(actual).every(k=>Object.hasOwn(expected,k)||actual[k]==null)
      &&Object.keys(expected).every(k=>sameSetting(actual[k],expected[k]))
  }
  return actual===expected
}

export function targetSources(config){
  if(config.label_mode==='overdue')return config.overdue||[]
  if(config.target&&typeof config.target==='object')return Object.values(config.target).map(v=>v?.field).filter(Boolean)
  return [config.target,...(config.evaluation_targets||[])].filter(Boolean)
}

export function featureConsent(config){
  const fields=targetSources(config)
  return (config.features||[]).some(name=>fields.includes(name))
}

export function matchesJob(job,config,datasets){
  if(!job?.config||!config)return false
  const source=datasets.find(d=>d.id===job.dataset_id&&(d.revision||1)===(job.dataset_revision||1))
  if(!source)return false
  const expected=JSON.parse(JSON.stringify(config))
  if(expected.kind==='model'&&!expected.features?.length){
    const excluded=new Set(targetSources(expected))
    expected.features=(source.default_features||source.columns.map(c=>c.name)).filter(c=>!excluded.has(c))
  }
  return Object.entries(expected).every(([key,value])=>{
    if(key==='dataset_id'||key==='dataset_revision'||(key==='features'&&expected.kind==='ruleset'))return true
    if(key==='sample_key')return (job.config[key]||null)===(value||null)
    if(key==='include_target_features')return !!job.config[key]===!!value
    return sameSetting(job.config[key],value)
  })
}

export function rulePublication(text,logic){
  const doc=JSON.parse(text)
  if(Array.isArray(doc))return {rules:doc,logic}
  if(!doc||!Array.isArray(doc.rules)||!['and','or'].includes(doc.logic))throw Error('请填写规则数组，或包含 rules 和 logic 的完整规则集')
  return {rules:doc.rules,logic:doc.logic,...(doc.processing?{processing:doc.processing}:{})}
}
