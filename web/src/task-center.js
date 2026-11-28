export const taskModules = {
  flow: '流程画布',
  explore: '数据探索',
  strategy: '策略挖掘',
  model: '模型构建',
  third_party: '三方测试',
}

const modulesByKind = {interaction:'explore', ruleset:'strategy', explain:'model'}
export const taskModule = job => modulesByKind[job.kind] || job.kind

export function taskName(job) {
  if(job.kind==='flow')return '流程画布实验'
  const config = job.config || {}
  if(job.kind==='explore'&&config.workflow&&config.features?.length)return '组合变量探索'
  if (job.kind === 'strategy' && config.workflow) {
    return {single:'单变量策略', pair:'双变量策略', binary:'二叉树策略', multiway:'多叉树策略'}[config.strategy_mode] || '策略挖掘'
  }
  if (job.kind === 'model') return config.model_mode === 'compare' ? '模型效果对比' : '模型实验'
  return {explore:'单变量探索', interaction:'多变量交互', ruleset:'规则集评估', explain:'样本预测解释'}[job.kind] || taskModules[job.kind]
}

export const taskStatusType = status => ({成功:'success', 失败:'danger', 已停止:'info'}[status] || 'warning')
export const taskUrl = (module, id) => '#tasks/' + module + (id ? '/' + id : '')

// 来源写入报告地址，刷新报告或在新标签页打开后仍能返回同一画布。
export function flowReturnUrl(origin){
  return /^#flow(?:\/(?:library|editor|saved\/[a-f0-9]{32}|[a-f0-9]{32}))?$/.test(origin) ? origin : '#flow'
}
export function flowReportUrl(id, origin){
  return '#flow/report/' + encodeURIComponent(id) + '?' + new URLSearchParams({from:flowReturnUrl(origin)})
}
