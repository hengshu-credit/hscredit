// 画布复用后端参数目录。这里仅安排显示顺序和提示，未列出的新字段仍然可编辑。
const advancedKeys = new Set([
  'seed', 'gap', 'suffixes', 'fit_params', 'pretrain_params', 'sampler_kwargs', 'metric_params',
  'tree_edits', 'freq', 'min_n_bins', 'min_bin_size', 'dropna', 'report_class', 'weight_col',
])
const sections = {
  temporal_graph: [
    ['预测对象', 'objective', 'target', 'user_col', 'features'],
    ['时间及边权', 'time_col', 'cutoff_col', 'cutoff', 'freq', 'max_neighbors'],
    ['报告字段', 'report_fields'],
  ],
  field_set: [['训练字段', 'mode', 'fields'], ['报告字段', 'date', 'group', 'amount', 'report_fields']],
  feature_batch_report: [
    ['分析范围', 'features', 'group_col'], ['分箱设置', 'method', 'bins'],
    ['报告内容', 'pictures', 'corr', 'margins', 'long_format'],
  ],
  graph_report: [
    ['报告内容', 'with_plots', 'include_sample_records', 'method', 'bins'],
    ['分析范围', 'feature_view', 'features', 'amount', 'date', 'group'],
  ],
  configure_search: [
    ['搜索范围', 'search_space', 'sampler', 'hub_package', 'hub_class', 'n_trials'],
    ['验证与选模', 'cv', 'validation_fraction', 'metric', 'metric_code', 'metric_direction'],
  ],
  split_dataset: [
    ['划分方式', 'method', 'stratify', 'time_col', 'time_mode', 'group_col', 'oot_start', 'oot_end'],
    ['划分结果', 'parts', 'cutoffs'],
  ],
  mine_rules: [['筛选条件', 'min_lift', 'min_samples', 'top_n'], ['规则分箱', 'method', 'max_bins', 'options']],
  mine_tree_rules: [['决策树', 'mode', 'max_depth', 'min_samples_leaf'], ['筛选条件', 'min_lift', 'top_n']],
}

export function inspectorSections(family, keys) {
  const remaining = new Set(keys)
  const groups = []
  function add(title, fields, advanced = false) {
    const items = fields.filter(key => remaining.delete(key))
    if (items.length) groups.push({title, keys: items, advanced})
  }
  for (const [title, ...fields] of sections[family] || []) add(title, fields)
  const common = ['model', 'learner', 'features', 'max_bins', ...keys.filter(key => !advancedKeys.has(key))]
  add('常用设置', common)
  add('高级设置', [...remaining], true)
  return groups
}

// Pydantic 2 将可空字段的类型和范围放在 anyOf 内。
export function inspectorSchema(spec, catalog) {
  return Object.fromEntries(Object.entries(spec.params).map(([key, field]) => {
    const variant = field.anyOf?.find(item => item.type && item.type !== 'null')
    const schema = variant ? {...field, ...variant, nullable: true} : field
    if (key === 'method' && spec.output === 'report' && !schema.enum && catalog.evaluate_report?.params?.method?.enum) {
      return [key, {...schema, enum: catalog.evaluate_report.params.method.enum}]
    }
    return [key, schema]
  }))
}

export function requiredField(key, op, field, params, method) {
  if (field.minLength > 0 || field.minItems > 0) return true
  if (op === 'temporal_graph') return ['features', 'target', 'time_col', 'freq'].includes(key)
  if (key === 'fields') return params.mode === 'keep'
  if (key === 'stratify') return method === 'stratified'
  if (key === 'group_col') return method === 'group'
  if (key === 'features') return ['read_source', 'pair_samples'].includes(op)
  return ['time_col', 'oot_start', 'cutoff', 'cutoffs', 'expression', 'search_space', 'on', 'left_on', 'right_on'].includes(key)
}

export function emptyField(value) {
  if (typeof value === 'string') return !value.trim()
  if (Array.isArray(value)) return !value.length || value.some(item => item === '')
  return value == null || (typeof value === 'object' && !Object.keys(value).length)
}

export function parameterHint(key, op, params, method) {
  if (key === 'features') {
    if (op === 'exploration_report') return '留空时自动选取前 3 个可分析字段。'
    if (op === 'graph_report') return '留空时分析当前视图下的全部变量。'
    if (op === 'train_regression') return '留空时使用训练集与评估集共有的候选特征。'
  }
  if (key === 'parts') {
    if (method === 'condition') return '按从上到下的顺序匹配，最后一组接收剩余样本。'
    if (method === 'oot' || (method === 'time' && params.time_mode === 'cutoff')) return ''
    const ratios = params.parts.map(part => part.ratio || 0)
    const sum = ratios.reduce((a, b) => a + b, 0)
    return ratios.some(r => r <= 0) || Math.abs(sum - 1) > 1e-8
      ? '当前合计 ' + Number((sum * 100).toFixed(6)) + '%。每组须大于 0%，合计为 100%。' : ''
  }
  if (key === 'expression') return op === 'define_rule'
    ? '用括号分隔条件，& 表示同时满足，| 表示任一满足。'
    : '表达式可引用上游字段，新字段名不能与已有字段重复。'
  if (key === 'right_on') return '左右两侧字段按选择顺序一一匹配。'
  if (key === 'min_n_bins' && params.min_n_bins > params.bins) return '最少分箱数不能超过最大分箱数。'
  if (key === 'fields' && params.mode === 'exclude') return '留空时使用所有候选字段。'
  if (key === 'test_ratio' && op === 'split_graph') {
    const train = 1 - params.validation_ratio - params.test_ratio
    return train > 0 ? '剩余 ' + Number((train * 100).toFixed(6)) + '% 用于训练。' : '验证与测试比例之和须小于 1。'
  }
  return ''
}

const settingLabels = {
  regularization:'平滑系数', smoothing:'平滑系数', normalize:'按频率编码', use_cat_names:'使用类别名', drop_invariant:'移除常量列',
  quantile:'分位点', max_categories:'最多类别数', min_n_bins:'最少箱数', min_bin_size:'每箱最少样本', max_depth:'最大树深',
  force_numerical:'强制按数值分箱', n_bins:'分箱数', strategy:'分箱策略', out_of_bounds:'超界处理', C:'正则化强度倒数 C',
  direction:'评分方向', decimal:'小数位数', n_quantiles:'分位点数', base_score:'基准分', pdo:'赔率翻倍分差',
  n_estimators:'树的数量', learning_rate:'学习率', training_mode:'训练编码方式', sigma:'噪声标准差', fit_intercept:'拟合截距',
  alpha:'正则化系数', max_iter:'最大迭代次数', l1_ratio:'L1 惩罚占比', min_samples_leaf:'叶节点最少样本', epsilon:'容差 ε',
  kernel:'核函数', num_leaves:'最大叶节点数', iterations:'迭代次数', depth:'树深度', max_epochs:'最大训练轮数', hidden_dim:'隐藏层维数',
}
const selectorLabels = {
  threshold:'筛选阈值', iv_threshold:'IV 阈值', psi_threshold:'PSI 阈值', null_threshold:'缺失率阈值', corr_threshold:'相关系数阈值',
  pattern:'匹配表达式', invert:'反向匹配', method:'相关系数方法', estimator:'基础模型', strategy:'组合策略',
  direction:'筛选方向', n_estimators:'树的数量', max_iter:'最大迭代次数', regularization:'平滑系数', ratio:'LIFT 覆盖率',
  psi_bins:'PSI 分箱数', n_neighbors:'近邻数', n_features_to_select:'保留特征数', cv:'交叉验证折数',
}
const settingChoices = {
  sequential:'顺序筛选', intersection:'取交集', forward:'前向选择', backward:'后向选择', both:'双向选择',
  descending:'概率越高分数越低', ascending:'概率越高分数越高', auto:'自动', uniform:'等距', quantile:'等频',
  in_sample:'样本内', oof:'折外', random_forest:'随机森林', extra_trees:'极端随机树', logistic:'逻辑回归',
  bad:'坏样本', good:'好样本', clip:'截断', raise:'报错', nan:'缺失值',
}

// 只把适合直接编辑的简单参数放在面板上，完整目录及复杂值仍使用参数弹窗或 JSON。
export function quickSettings(spec, modelSpecs = []) {
  const graph = spec.family === 'train_graph' || spec.params?.learner
  if (modelSpecs.length) return modelSpecs.map(item => ({
    ...item, label: item.key === item.label ? settingLabels[item.key] || item.label : item.label,
  }))
  const labels = spec.selector_options ? selectorLabels : settingLabels
  const options = graph
    ? Object.fromEntries(Object.entries(spec.defaults.params || {}).map(([key, value]) => [key, {default: value}]))
    : spec.selector_options || spec.class_options || {}
  const choices = key => options[key].choices || (key === 'training_mode' ? ['in_sample','oof'] : null)
  const keys = Object.keys(options).filter(key => {
    const item = options[key]
    return labels[key] && (choices(key)?.length || ['boolean', 'number'].includes(typeof item.default) || key === 'pattern')
  })
  const priority = ['base_score','pdo','n_quantiles','training_mode']
  keys.sort((a,b) => Number(priority.includes(b)) - Number(priority.includes(a)))
  return keys.slice(0, 3).map(key => ({
    key, ...options[key], label: labels[key],
    choices: choices(key)?.map(value => ({value, label: settingChoices[value] || String(value)})),
  }))
}
