// 参数覆盖只保存用户添加的项，省略与显式 null 使用不同的表示。
import {visit} from 'jsonc-parser'
import {isSplitParameter, normalizeBinningJson, normalizeSplitParameter} from './binning-input.js'

export function scopeOptions(catalog, context, config) {
  const scopes = catalog?.scopes?.[context] || []
  const groups = Object.fromEntries(scopes.map(key => [key, catalog.groups[key]]))
  for (const [key, fields] of Object.entries(catalog?.scope_fields?.[context] || {})) {
    const group = groups[key]
    if (!fields.length) { delete groups[key]; continue }
    groups[key] = {...group, params: Object.fromEntries(Object.entries(group.params).filter(([name]) => fields.includes(name)))}
  }
  if (context === 'model' && config) {
    if (config.workflow && config.model_mode !== 'compare') delete groups.comparison
    if (!config.workflow) {
      delete groups.score_transform
      delete groups.importance
    }
  }
  return groups
}

export function availableParameters(group, method, sampler='random') {
  return {...group?.methods?.[method], ...group?.variants?.[sampler], ...group?.params}
}

export function acceptsParameter(group, params, name) {
  if (!group || !/^[A-Za-z][A-Za-z0-9_]*$/.test(name) || ['constructor','prototype'].includes(name)) return false
  if (Object.hasOwn(params,name)) return true
  // 切换算法后，原算法专属参数不能被重新解释为通用的自定义参数。
  return !!group.custom && ![...Object.values(group.methods||{}),...Object.values(group.variants||{})]
    .some(options=>Object.hasOwn(options,name))
}

// 添加入口与表格使用同一批条目。表单字段借用对应接口的用途，但不写入底层覆盖值。
export function parameterSections(entries, groups) {
  const sections = new Map()
  for (const entry of entries) {
    if (entry.unavailable) continue
    const scope = entry.scope || entry.formScope
    const id = scope || '$' + entry.group
    if (!sections.has(id)) sections.set(id, {
      label: groups[scope]?.label || entry.group, custom: !!groups[scope]?.custom, params: new Map(),
    })
    sections.get(id).params.set(entry.apiName || entry.key, entry)
  }
  for (const [scope, group] of Object.entries(groups)) {
    if (group.custom && !sections.has(scope)) sections.set(scope, {...group, params: new Map()})
  }
  return sections
}

export function parameterRows(values) {
  return Object.entries(values || {}).flatMap(([scope, params]) =>
    Object.entries(params).map(([name, value]) => ({scope, name, text: parameterText(value)})))
}

export function findParameters(entries,query,pins) {
  const term=query.trim().toLowerCase()
  if(!term&&!pins.length)return entries
  const words=term.split(/\s+/)
  const ranked=[]
  for(const s of entries){
    const name=s.apiName||s.key
    const fields=[s.id,name,s.label,s.formScope&&s.formScope+'.'+name].filter(Boolean).map(v=>v.toLowerCase())
    const title=fields.join(' ')
    const text=[title,s.group,s.description].join(' ').toLowerCase()
    if(!words.every(word=>text.includes(word)))continue
    const score=!term||fields.includes(term)?0:fields.some(v=>v.startsWith(term))?1:words.every(word=>title.includes(word))?2:3
    const pin=pins.indexOf(s.id)
    ranked.push({s,score,pin:pin<0?pins.length:pin})
  }
  return ranked.sort((a,b)=>a.score-b.score||a.pin-b.pin).map(hit=>hit.s)
}

function parseJson(text) {
  return JSON.parse(text, (_, value) => {
    if (typeof value === 'number' && !Number.isFinite(value)) throw Error('数值超出范围')
    return value
  })
}

export function parseParameterValue(text, name) {
  const input = text.trim()
  if (!input) throw Error(`请填写 ${name} 的参数值`)
  const split = isSplitParameter(name)
  if (!split && /^true$/i.test(input)) return true
  if (!split && /^false$/i.test(input)) return false
  if (input === 'None') return null
  try {
    if (split) return normalizeSplitParameter(name, parseParameterJson(input, name))
    if (input.startsWith('{') || input.startsWith('[')) return parseParameterJson(input, name)
    return parseJson(input)
  }
  catch (error) {
    if (!(error instanceof SyntaxError)) throw error
    if (split) throw Error(`${name} 请填写有效的分箱规则，缺失值可用 np.nan、None 或 null，文本须用单引号或双引号包裹`)
    if (['[', '{', '"'].includes(input[0])) throw Error(`${name} 需要有效的 JSON 值`)
    return input
  }
}

// 普通文本直接回显；空串、"true" 等可能改变类型的字符串保留引号。
export function parameterText(value) {
  if (typeof value === 'string') {
    try { if (parseParameterValue(value, '') === value) return value } catch {}
  }
  return JSON.stringify(value)
}

export function formParameterValue(spec, text) {
  // 例如缺失率筛选的取值是字符串 "null"，须按选项的原始类型处理。
  const literal = spec.choices?.find(c => c.value === text.trim())
  const value = literal ? literal.value : parseParameterValue(text, spec.label)
  validateFormValue(spec, value)
  if (spec.jsonValue || spec.type === 'json') return JSON.stringify(value)
  return value
}

export function parseRows(rows, groups, method) {
  const result = Object.create(null)
  const samplerRow = rows.find(row => row.scope === 'tuner' && row.name === 'sampler')
  const sampler = samplerRow && parseParameterValue(samplerRow.text, 'sampler')
  for (const {scope, name, text} of rows) {
    const group = Object.hasOwn(groups, scope) && groups[scope]
    const params = availableParameters(group, method, sampler)
    if (!acceptsParameter(group,params,name)) {
      throw Error(name ? `${group?.label||scope} 当前配置不支持参数 ${name}` : '请选择或输入参数名')
    }
    const values = result[scope] ||= Object.create(null)
    if (Object.hasOwn(values, name)) throw Error(`参数 ${name} 重复`)
    values[name] = parseParameterValue(text, name)
    if (params[name]?.choices && !params[name].choices.includes(values[name])) throw Error(`${name} 的值不在可选范围内`)
  }
  return result
}

// 弹窗中的 JSON 以参数名为键，底层调用重名时由“用途.参数名”区分。
const specName = spec => spec.apiName ? 'model.' + spec.apiName : spec.key

function parameterNames(specs, groups, method, sampler) {
  const names = new Map()
  function add(name, key) {
    if (!names.has(name)) names.set(name, [])
    names.get(name).push(key)
  }
  for (const s of specs) add(s.apiName || s.key, specName(s))
  for (const [scope, group] of Object.entries(groups)) {
    for (const name of Object.keys(availableParameters(group, method, sampler))) add(name, scope + '.' + name)
  }
  return names
}

export function parameterDocument(specs, values, overrides, groups) {
  const names = parameterNames(specs, groups, values.method, overrides.tuner?.sampler)
  const keyFor = (name, key) => names.get(name)?.length === 1 && names.get(name)[0] === key ? name : key
  const entries = specs.map(s => [keyFor(s.apiName || s.key, specName(s)), s.type === 'json' ? parseJson(values[s.key]) : values[s.key]])
  for (const [scope, params] of Object.entries(overrides)) {
    for (const [name, value] of Object.entries(params)) entries.push([keyFor(name, scope + '.' + name), value])
  }
  return Object.fromEntries(entries)
}

export function parseParameterJson(input, name = '') {
  const text = normalizeBinningJson(input, name)
  const doc = parseJson(text)
  const objects = []
  visit(text, {
    onObjectBegin: () => objects.push(new Set()),
    onObjectEnd: () => objects.pop(),
    onObjectProperty(name) {
      const names = objects.at(-1)
      if (names.has(name)) throw Error(`JSON 中的参数 ${name} 重复`)
      names.add(name)
    },
  })
  return doc
}

function objectEntries(value, label) {
  if (!value || typeof value!=='object' || Array.isArray(value)) throw Error(label+' 需要 JSON 对象')
  return Object.entries(value)
}

// 按用途局部合并，不重置未粘贴的参数。先解析表单字段，再按更新后的算法验证全部覆盖值。
export function mergeParameterPatch(scope,patch,specs,groups,current) {
  const entries=objectEntries(patch,'批量参数')
  if(!entries.length)throw Error('请至少填写一个参数')
  const values={...current.values}
  const rows=parameterRows(current.overrides)
  const fields=new Map(specs.filter(s=>s.formScope===scope || (scope.startsWith('$')&&!s.formScope)).map(s=>[s.apiName||s.key,s]))
  const changed=[]
  for (const [name,value] of entries){
    const s=fields.get(name)
    if(s){
      validateFormValue(s,value)
      values[s.key]=s.type==='json'?JSON.stringify(value,null,2):value
      changed.push(s)
    }else{
      const row=rows.find(r=>r.scope===scope&&r.name===name)
      if(row)row.text=parameterText(value)
      else rows.push({scope,name,text:parameterText(value)})
    }
  }
  for(const s of changed)if(s.when&&!s.when(values))throw Error(s.requires)
  return {values, overrides:parseRows(rows,groups,values.method)}
}

// 预检沿用提交时的参数路径，样本和训练数据不随表单发送。
export function parameterCheckRequest(context,specs,groups,{values,overrides},current={}) {
  const modelKey=groups.model?.modelKey
  const strategy=['single','pair','binary','multiway','legacy_strategy'].includes(context)
  if(context==='feature-selector'||(context==='estimator'&&!modelKey))return null
  const kind=strategy?'strategy':context==='estimator'?'model':context
  const {model,fit,...library_params}=overrides
  const body={kind,library_params,workflow:current.workflow??(context!=='legacy_strategy')}
  if(strategy&&context!=='legacy_strategy')body.strategy_mode=context
  if(kind==='model')body.model_mode=groups.comparison?'compare':'experiment'
  const basic={}
  for(const s of specs){
    if(s.formScope==='model')basic[s.apiName||s.key]=values[s.key]
    else if(s.key==='search_spaces'){
      if(values.search)body.search_spaces=JSON.parse(values[s.key])
    }else if(s.key!=='features')body[s.key]=values[s.key]
  }
  if(modelKey){
    body.models=[modelKey]
    body.model_params={[modelKey]:{...basic,...model}}
    if(fit)body.model_fit_params={[modelKey]:fit}
  }else if(kind==='model'&&current.models?.length)body.models=current.models
  return body
}

export function parameterSchema(specs,groups,method,sampler){
  const names=parameterNames(specs,groups,method,sampler)
  const properties=Object.create(null)
  function add(name,id,spec,label){
    const key=names.get(name)?.length===1?name:id
    const item={description:[label,spec.description].filter(Boolean).join(' · ')||id}
    if(Object.hasOwn(spec,'default'))item.default=spec.type==='json'?JSON.parse(spec.default):spec.default
    if(spec.choices&&!spec.multi&&!spec.custom)item.enum=spec.choices.map(c=>c&&typeof c==='object'?c.value:c)
    properties[key]=item
  }
  for(const s of specs)add(s.apiName||s.key,specName(s),s,s.label)
  for(const [scope,group] of Object.entries(groups)){
    for(const [name,spec] of Object.entries(availableParameters(group,method,sampler)))add(name,scope+'.'+name,spec,group.label)
  }
  return {type:'object',properties}
}

function documentEntries(doc,groups,byKey) {
  const entries=[]
  const expand=(scope,params)=>{
    if(!Object.hasOwn(groups,scope))throw Error('当前配置不支持参数用途 '+scope)
    for(const [name,value] of objectEntries(params,scope))entries.push([scope+'.'+name,value])
  }
  for(const [name,value] of Object.entries(doc)){
    if(name==='library_params'){
      for(const [scope,params] of objectEntries(value,name))expand(scope,params)
    }else if(Object.hasOwn(groups,name)&&!byKey.has(name)&&value&&typeof value==='object'&&!Array.isArray(value)){
      expand(name,value)
    }else entries.push([name,value])
  }
  return entries
}

export function readParameterDocument(text, specs, groups) {
  let doc
  try { doc = parseParameterJson(text) } catch (e) {
    if (e instanceof SyntaxError) throw Error('请检查参数 JSON 的格式和数值范围')
    throw e
  }
  if (!doc || typeof doc !== 'object' || Array.isArray(doc)) throw Error('参数 JSON 需要是一个对象')
  const byKey = new Map(specs.map(s => [specName(s), s]))
  const aliases = new Map(specs.filter(s => s.formScope).map(s => [s.formScope + '.' + (s.apiName || s.key), specName(s)]))
  const values = Object.fromEntries(specs.map(s => [s.key, s.default]))
  const entries=documentEntries(doc,groups,byKey)
  const flat=Object.fromEntries(entries)
  const names = parameterNames(specs, groups, flat.method ?? flat['binning.method'] ?? values.method, flat['tuner.sampler'] ?? flat.sampler)
  const customScopes=Object.keys(groups).filter(key=>groups[key].custom)
  const rows = []
  const seen = new Set()
  for (const [name, value] of entries) {
    const candidates = names.get(name)
    let key = aliases.get(name) || name
    if (!byKey.has(name) && candidates) {
      if (candidates.length > 1) throw Error(`${name} 有多个用途，请使用 ${candidates.join(' 或 ')}`)
      key = candidates[0]
    }
    if(!byKey.has(key)&&!key.includes('.')&&!candidates){
      if(customScopes.length!==1)throw Error(`请为参数 ${name} 指定用途，写成“用途.参数名”`)
      key=customScopes[0]+'.'+name
    }
    if (seen.has(key)) throw Error(`参数 ${key} 重复`)
    seen.add(key)
    const spec = byKey.get(key)
    if (spec) {
      validateFormValue(spec, value)
      values[spec.key] = spec.type === 'json' ? JSON.stringify(value, null, 2) : value
    } else {
      const parts = key.split('.')
      if (parts.length !== 2) throw Error(`当前配置不支持参数 ${name}`)
      rows.push({scope: parts[0], name: parts[1], text: parameterText(value)})
    }
  }
  return {values, overrides: parseRows(rows, groups, values.method)}
}

export function validateFormValue(s, value) {
  if (s.type === 'cv') {
    if (value !== null && (!Number.isInteger(value) || value < 2 || value > 10)) throw Error('交叉验证折数须为 2 至 10 的整数，关闭时填 null')
    return
  }
  if (s.jsonValue && value === null) return
  if (s.type === 'json') {
    if (!value || typeof value !== 'object' || Array.isArray(value)) throw Error(`${s.label} 需要 JSON 对象`)
  } else if (s.multi || s.fields || s.choices) {
    if (s.fields && !s.multi && value === null) return
    const items = s.multi ? value : [value]
    if (!Array.isArray(items)) throw Error(`${s.label} 需要数组`)
    const allowed = s.fields ? s.fields.map(f => f.name) : s.choices.map(c => c.value)
    if (items.some(v => !(s.custom && typeof v === 'string') && !allowed.includes(v))) throw Error(`${s.label} 的值不在可选范围内`)
    if (s.limit && items.length > s.limit) throw Error(`${s.label} 最多可选 ${s.limit} 项`)
  } else if (s.jsonValue || typeof s.default === 'number') {
    if (s.integer && !Number.isInteger(value)) throw Error(`${s.label} 需要整数`)
    if (!Number.isFinite(value) || value < s.min || value > s.max) throw Error(`${s.label} 需要有效范围内的数值`)
    if (s.exclusiveMin!=null && value<=s.exclusiveMin) throw Error(`${s.label} 必须大于 ${s.exclusiveMin}`)
    if (s.exclusiveMax!=null && value>=s.exclusiveMax) throw Error(`${s.label} 必须小于 ${s.exclusiveMax}`)
  } else if (typeof value !== typeof s.default) throw Error(`${s.label} 的参数类型有误`)
}
