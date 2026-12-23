// 页面参数只描述交互；拟合和报告使用服务端的 hscredit 接口。
export const option=(key,label,description,defaultValue,settings={})=>({key,label,description,default:defaultValue,...settings})
export const choices=values=>values.map(value=>({value,label:String(value)}))
export const assets=datasets=>datasets.map(d=>({value:d.id,label:d.name}))
export const running=job=>job&&['排队中','运行中','停止中'].includes(job.status)
export async function pollJob(job,api){
  if(!running(job.value))return
  const id=job.value.id
  const latest=await api('/jobs/'+id)
  if(job.value?.id===id&&running(job.value))job.value=latest
}

const parameterGroups = {
  '训练与验证':['features','selector','selector_threshold','cv','search','n_iter','search_spaces'],
  '预测与评分':['threshold','scorecard','base_score','pdo'],
  '分箱与规则':['method','min_n_bins','max_n_bins','min_bin_size','tree_depth','tree_min_samples'],
  '报告统计':['date','freq','amount','group','dropna'],
  '报告输出':['pictures','corr','margins','long_format','explain'],
}
// 业务参数的名称、描述、约束和默认值来自 JobRequest 目录。这里只补控件和数据集相关选项。
export function workflowSpecs(catalog, context, columns=[], searchSchema=null){
  const report = context==='model' ? {group:'评估报告'} : {}
  const controls={
    sample_key:{fields:columns,group:'训练与验证'},
    features:{fields:columns,multi:true,limit:Object.hasOwn(catalog?.fields?.features||{},'workflow_limit')?catalog.fields.features.workflow_limit:catalog?.fields?.features?.limit,hint:'留空使用推荐特征或全部非标签来源字段'},
    date:{fields:columns.filter(c=>c.kind==='date'),...report},
    group:{fields:columns,...report}, amount:{fields:columns.filter(c=>c.kind==='numeric'),...report},
    freq:{when:d=>!!d.date,...report}, explain:report,
    pictures:{hint:'分箱图、KS 曲线',multi:true},
    cv:{type:'cv',hint:'关闭'},threshold:{step:0.05},
    selector_threshold:{step:0.01,when:d=>d.selector!=='none'},
    n_iter:{when:d=>d.search},search_spaces:{type:'json',default:'{}',schema:searchSchema,when:d=>d.search},
    base_score:{when:d=>d.scorecard},pdo:{when:d=>d.scorecard},random_state:{group:'训练与验证'},
  }
  return (catalog?.forms?.[context]||[]).map(key=>({...catalog.fields[key],
    ...(catalog.forms.binning.includes(key)?report:{}),...controls[key]}))
}
export function workflowDefaults(catalog,context){
  const defaults=Object.fromEntries((catalog?.forms?.[context]||[]).map(k=>[k,catalog.fields[k].default]))
  return JSON.parse(JSON.stringify(defaults))
}
export function parameterGroup(spec){
  if(spec.group)return spec.group
  if(spec.key.includes(':'))return '模型超参数'
  return Object.keys(parameterGroups).find(group=>parameterGroups[group].includes(spec.key))||'分析参数'
}

// 按工作流列出首屏参数。只匹配当前目录中的项，底层同名项按作用域区分。
const binningKeys=['method','max_n_bins','min_bin_size','min_n_bins','binning.monotonic','binning.missing_separate']
const commonByContext={
  model:['features','sample_key','model:*','cv','selector','selector_threshold','search','n_iter','search_spaces','threshold','scorecard','base_score','pdo'],
  estimator:['model:*'],
  single:[...binningKeys,'sample_key'],
  legacy_strategy:binningKeys,
  pair:['pair_binning.method_x','pair_binning.method_y','pair_binning.max_n_bins_2d',...binningKeys],
  binary:['tree_depth','tree_min_samples',...binningKeys],
  multiway:['tree_depth','tree_min_samples','multiway_tree.criterion',...binningKeys],
  ruleset:['date','amount','group','ruleset_analysis.filter_cols','ruleset_analysis.long_format'],
  third_party:['method','max_n_bins','min_bin_size','date','amount','freq','pictures','corr'],
  explore:['bins','freq','summary.psi_method','summary.max_n_bins','summary.percentiles'],
  explain:['sample_shap.max_display','sample_shap.background_size','sample_shap.value_precision'],
}

export function orderParameters(entries,context){
  const priority=commonByContext[context]||[]
  return entries.map(entry=>{
    const key=entry.group==='模型超参数'&&!entry.scope?'model:*':entry.id
    const rank=priority.indexOf(key)
    return {...entry,common:rank>=0,rank:rank>=0?rank:priority.length}
  }).sort((a,b)=>a.rank-b.rank)
}
