// 仅在分箱配置中接收从 Python 复制的字面量。最终仍由 JSON.parse 校验结构，不运行表达式。
export const isSplitParameter = name => /^(user_splits|special_codes)(_[xy])?$/.test(name)
const isRuleKey = key => isSplitParameter(key) || key === 'rules' || /^user_splits_fixed(_[xy])?$/.test(key)
const missing = new Set(['np.nan', 'NaN', 'nan', 'None', 'pd.NA', '空'])

export function normalizeSplits(values, feature) {
  if (!Array.isArray(values)) throw Error(`${feature} 的分箱规则需要切点数组或嵌套的类别数组`)
  const categorical = values.some(Array.isArray)
  if (categorical && values.some(group => !Array.isArray(group) || !group.length)) {
    throw Error(`${feature} 的每个类别箱都需要非空数组，空字符串请写成 [""]`)
  }
  // 只有一维数值切点中的空文本才等价于缺失位置，嵌套列表中的空串是类别。
  const normalized = categorical ? values : values.map(v => typeof v === 'string' && !v.trim() ? null : v)
  const items = categorical ? normalized.flat() : normalized
  if (items.filter(v => v === null).length > 1) throw Error(`${feature} 的分箱规则最多包含一个缺失标记`)
  return normalized
}

export function normalizeSplitParameter(name, value) {
  if (value === null) return value
  if (name === 'user_splits_x' || name === 'user_splits_y') return normalizeSplits(value, name)
  if (name !== 'user_splits') return value
  if (typeof value !== 'object' || Array.isArray(value)) throw Error('user_splits 需要按字段名指定分箱规则，如 {"评分":[10,null,20]}')
  return Object.fromEntries(Object.entries(value).map(([key, splits]) => [key, normalizeSplits(splits, key)]))
}

function quotedString(token) {
  const single = token[0] === "'"
  const content = token.slice(1, -1).replace(/\\.|"/g, part => {
    if (part === "\\'") return "'"
    if (single && part === '"') return '\\"'
    return part
  })
  return '"' + content + '"'
}

export function normalizeBinningJson(text, name = '') {
  const root = isRuleKey(name)
  if (!root && !/user_splits|special_codes|rules/.test(text)) return text
  const containers = [root]
  let next = false
  let found = root
  // 整段读取引号内的内容，避免误改 "np.nan"、含撇号的名称及转义反斜线。
  const tokens = /"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[a-zA-Z_][a-zA-Z_0-9.]*|空|[{}\[\],]/g
  const result = text.replace(tokens, (token, offset) => {
    const active = containers.at(-1) || next
    next = false
    if (token[0] === '"' || token[0] === "'") {
      const quoted = quotedString(token)
      if (/^\s*:/.test(text.slice(offset + token.length))) {
        const key = JSON.parse(quoted).split('.').at(-1)
        next = isRuleKey(key)
        if (next) found = true
      }
      return quoted
    }
    if (token === '{' || token === '[') containers.push(active)
    else if (token === '}' || token === ']') containers.pop()
    else if (active && missing.has(token)) return 'null'
    else if (active && (token === 'True' || token === 'False')) return token.toLowerCase()
    return token
  })
  return found ? result : text
}
