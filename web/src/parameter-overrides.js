// 参数覆盖只保存用户添加的项，省略与显式 null 使用不同的表示。
import {visit} from 'jsonc-parser'
import {isSplitParameter, normalizeBinningJson, normalizeSplitParameter} from './binning-input.js'

export function scopeOptions(catalog, context, config) {
  const scopes = catalog?.scopes?.[context] || []
  const groups = Object.fromEntries(scopes.map(key => [key, catalog.groups[key]]))
  for (const [key, fields] of Object.entries(catalog?.scope_fields?.[context] || {})) {
    const group = groups[key]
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
    if (!group || !/^[A-Za-z][A-Za-z0-9_]*$/.test(name) || (!group.custom && !Object.hasOwn(params, name))) {
      throw Error(name ? `当前配置不支持参数 ${name}` : '请选择或输入参数名')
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
  const names = parameterNames(specs, groups, doc.method ?? doc['binning.method'] ?? values.method, doc['tuner.sampler'] ?? doc.sampler)
  const rows = []
  const seen = new Set()
  for (const [name, value] of Object.entries(doc)) {
    const candidates = names.get(name)
    let key = aliases.get(name) || name
    if (!byKey.has(name) && candidates) {
      if (candidates.length > 1) throw Error(`${name} 有多个用途，请使用 ${candidates.join(' 或 ')}`)
      key = candidates[0]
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

function validateFormValue(s, value) {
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
    if (typeof value !== 'number' || value < s.min || value > s.max) throw Error(`${s.label} 需要有效范围内的数值`)
  } else if (typeof value !== typeof s.default) throw Error(`${s.label} 的参数类型有误`)
}
