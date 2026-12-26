import {runningStatuses} from './exploration.js'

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
  if(job.kind==='explore'&&config.workflow&&config.features?.length>1)return '组合变量探索'
  if (job.kind === 'strategy' && config.workflow) {
    return {single:'单变量策略', pair:'双变量策略', binary:'二叉树策略', multiway:'多叉树策略'}[config.strategy_mode] || '策略挖掘'
  }
  if (job.kind === 'model') return config.model_mode === 'compare' ? '模型效果对比' : '模型实验'
  return {explore:'单变量探索', interaction:'多变量交互', ruleset:'规则集评估', explain:'样本预测解释'}[job.kind] || taskModules[job.kind]
}

export const taskStatusType = status => ({成功:'success', 失败:'danger', 已停止:'info'}[status] || 'warning')
export const taskUrl = (module, id) => '#tasks/' + module + (id ? '/' + id : '')

export function chartTitle(title){
  if(title==='sample_time_distribution')return '样本时间分布'
  return title.replace(/^feature_bins_plot_/,'分箱图 · ').replace(/^feature_ks_plot_/,'KS 曲线 · ')
}

export function taskSummary(job){
  if(job.status!=='成功'||job.message!=='任务完成')return job.message
  let books=0, charts=0, other=0
  for(const file of job.artifacts||[]){
    if(file.endsWith('.xlsx'))books++
    else if(file.endsWith('.png'))charts++
    else other++
  }
  return [books&&books+' 份报告',charts&&charts+' 张图表',other&&other+' 个其他产物'].filter(Boolean).join(' · ')||job.message
}

export function findTasks(rows,status,query,datasetLabel) {
  const keyword=query.trim().toLowerCase()
  if(!keyword&&!status)return rows
  return rows.filter(job=>{
    if(status && !(status==='active'?runningStatuses.includes(job.status):job.status===status))return false
    return !keyword || [taskName(job), datasetLabel(job), '#'+job.id].some(value=>value?.toLowerCase().includes(keyword))
  })
}

export function taskElapsed(job,now=Date.now()){
  const queued=job.status==='排队中', active=runningStatuses.includes(job.status)
  const start=Date.parse(queued?job.created_at:job.started_at)
  const seconds=Math.floor(((active?now:Date.parse(job.finished_at))-start)/1000)
  if(!Number.isFinite(seconds)||seconds<0)return ''
  const label=queued?'已排队':active?'已运行':'耗时'
  if(!seconds)return label+'不足 1 秒'
  const hours=Math.floor(seconds/3600), minutes=Math.floor(seconds/60)%60
  return label+' '+(hours?hours+' 小时 ':'')+(hours||minutes?minutes+' 分 ':'')+seconds%60+' 秒'
}

// 来源写入报告地址，刷新报告或在新标签页打开后仍能返回同一画布。
export function flowReturnUrl(origin){
  return /^#flow(?:\/(?:library|editor|saved\/[a-f0-9]{32}|[a-f0-9]{32}))?$/.test(origin) ? origin : '#flow'
}
export function flowReportUrl(id, origin){
  return '#flow/report/' + encodeURIComponent(id) + '?' + new URLSearchParams({from:flowReturnUrl(origin)})
}
