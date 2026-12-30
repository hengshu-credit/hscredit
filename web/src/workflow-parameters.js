// 页面参数只描述交互；拟合和报告使用服务端的 hscredit 接口。
import {computed,ref,shallowReactive,watch} from 'vue'
import {runningStatuses} from './exploration.js'
import {appendOutput,followOutput} from './task-output.js'
import {featureConsent,targetSources} from './job-config.js'

export const option=(key,label,description,defaultValue,settings={})=>({key,label,description,default:defaultValue,...settings})
export const choices=values=>values.map(value=>({value,label:String(value)}))
export const assets=datasets=>datasets.map(d=>({value:d.id,label:d.name}))
export const running=job=>runningStatuses.includes(job?.status)

// 提交响应已含配置。跟踪期间只合并状态，避免反复传输宽表字段、重算配置匹配。
export function useWorkflowOutput(job,api,onError,onSettled){
  const output=shallowReactive({outputText:'',outputError:'',preview:null})
  const pending=ref(false)
  const stopping=computed(()=>pending.value||job.value?.status==='停止中')
  watch(()=>job.value?.id,(id,_,cleanup)=>{
    output.outputText=output.outputError=''
    output.preview=null
    pending.value=false
    if(!running(job.value))return
    const controller=new AbortController(), {signal}=controller
    cleanup(()=>controller.abort())
    followOutput(id,api,signal,async(state,chunk)=>{
      if(!running(job.value))return
      if(!running(state)){
        // 详情读完再切换到报告，网络中断时保留进度和日志游标供重试。
        const record=await api('/jobs/'+id,{signal})
        if(signal.aborted)return
        job.value=record
        const {result,...metadata}=record
        onSettled(metadata)
      }else if(job.value.status!=='停止中'||state.status==='停止中'){
        Object.assign(job.value,state)
      }
      output.outputText=appendOutput(output.outputText,chunk)
      if(job.value.status!=='运行中')output.preview=null
      else if(chunk.preview)output.preview=chunk.preview
    },message=>{output.outputError=message})
  },{immediate:true,flush:'sync'})
  async function stop(){
    if(stopping.value||!running(job.value))return
    const id=job.value.id
    pending.value=true
    try{
      const record=await api('/jobs/'+id+'/stop',{method:'POST'})
      // 停止与自然完成可能恰好同时发生。停止接口不含报告，终态统一由跟踪请求接管。
      if(job.value?.id===id&&running(job.value)&&record.status==='停止中')Object.assign(job.value,record)
    }catch(e){if(job.value?.id===id)onError(e.message)}
    finally{if(job.value?.id===id)pending.value=false}
  }
  return {output,stop,stopping}
}

const parameterGroups = {
  '训练与验证':['features','selector','selector_threshold','cv','search','n_iter','search_spaces','use_holdout','test_size'],
  '预测与评分':['threshold','scorecard','base_score','pdo'],
  '分箱与规则':['method','min_n_bins','max_n_bins','min_bin_size','tree_depth','tree_min_samples','mining','min_lift','min_samples','top_n'],
  '报告统计':['date','freq','amount','group','dropna'],
  '报告输出':['pictures','corr','margins','long_format','explain'],
}
// 业务参数的名称、描述、约束和默认值来自 JobRequest 目录。这里只补控件和数据集相关选项。
export function workflowSpecs(catalog, context, columns=[], searchSchema=null){
  const report = context==='model' ? {group:'评估报告'} : {}
  const exploration=['explore','interaction'].includes(context)
  const pictures=catalog?.fields?.pictures
  const chartHint=pictures?.default?.map(key=>pictures.choices?.find(c=>c.value===key)?.label??key).join('、')
  const frequencies=[...(catalog?.fields?.freq?.choices||[])]
  if(exploration)for(const choice of [{value:'Y',label:'年'},{value:'h',label:'小时'}]){
    if(!frequencies.some(c=>c.value===choice.value))frequencies.push(choice)
  }
  const mining={when:d=>d.mining,requires:'请先启用挖掘规则'}
  const scoring={when:d=>d.scorecard,requires:'请先启用概率转评分'}
  const tuning={when:d=>d.search,requires:'请先启用超参数搜索'}
  const controls={
    sample_key:{fields:columns,group:'训练与验证'},
    features:{fields:columns,multi:true,limit:Object.hasOwn(catalog?.fields?.features||{},'workflow_limit')?catalog.fields.features.workflow_limit:catalog?.fields?.features?.limit,hint:'留空使用推荐特征或全部非标签来源字段'},
    date:{fields:columns.filter(c=>c.kind==='date'),...report},
    group:{fields:columns,...report}, amount:{fields:columns.filter(c=>c.kind==='numeric'),...report,
      ...(['binary','multiway'].includes(context)?{description:'选择金额字段后，按订单和金额两种口径对照展示同一棵决策树。'}:{})},
    freq:{custom:true,choices:frequencies,...(exploration
      ?{description:'日期字段的默认汇总周期。支持 pandas 频率，输入 2W、15D 或 W-MON 后按回车。单独设置的字段优先使用字段配置。'}
      :{when:d=>!!d.date,requires:'请先选择时间字段',...report})},
    explain:report,
    pictures:{hint:chartHint||'不选图表',multi:true},
    cv:{type:'cv',hint:'关闭'},threshold:{step:0.05},
    selector_threshold:{step:0.01,when:d=>d.selector!=='none',requires:'请先选择特征筛选方法'},
    n_iter:tuning,search_spaces:{type:'json',default:'{}',schema:searchSchema,...tuning},
    base_score:scoring,pdo:scoring,random_state:{group:'训练与验证'},
    min_lift:mining,min_samples:mining,top_n:mining,
    test_size:{step:0.05,when:d=>d.use_holdout,requires:'请先启用留出测试集'},
  }
  return (catalog?.forms?.[context]||[]).map(key=>{
    const binning=catalog.forms.binning.includes(key)
    // 用途用于定位已有控件，任务仍只接收一份顶层值。
    const formScope=binning?'binning':context==='third_party'?'feature_report':undefined
    return {...catalog.fields[key],...(binning?report:{}),...controls[key],formScope}
  })
}
export function taskParameterContext(config){
  return config.kind==='strategy'?(config.workflow?config.strategy_mode:'legacy_strategy'):config.kind
}

// 新建和重配都只排除新加入的标签来源，保留用户已主动勾选的字段。
export function featuresAfterTargetChange(config,payload){
  const old=new Set(targetSources(config))
  const added=new Set(targetSources(payload).filter(name=>!old.has(name)))
  return (config.features||[]).filter(name=>!added.has(name))
}

// 表单、完整配置切换与最终提交共用同一份生效参数，不修改草稿中的原值。
export function reconfiguredTask(draft){
  const config={...draft}
  if(['strategy','model','third_party'].includes(config.kind))config.include_target_features=featureConsent(config)
  if(config.kind==='model'){
    const selected=new Set(config.models||[])
    const keepSelected=options=>Object.fromEntries(Object.entries(options||{}).filter(([key])=>selected.has(key)))
    config.model_params=Object.fromEntries([...selected].map(key=>[key,config.model_params?.[key]||{}]))
    config.model_fit_params=keepSelected(config.model_fit_params)
    config.search_spaces=config.search?keepSelected(config.search_spaces):{}
  }
  if(config.kind==='explore'&&config.workflow&&config.features?.length){
    config.feature=config.features[0]
    config.other=null
    const names=new Set(config.features)
    config.axis_options=Object.fromEntries(Object.entries(config.axis_options||{}).filter(([key])=>names.has(key)))
  }
  return config
}
export function taskParameterSpecs(catalog,config,columns,searchSchema){
  const context=taskParameterContext(config)
  const form=context==='legacy_strategy'&&!catalog?.forms?.legacy_strategy?'binning':context
  const specs=workflowSpecs(catalog,form,columns,searchSchema)
  if(context!=='model')return specs
  if(!config.test_dataset)specs.push(...workflowSpecs(catalog,'holdout'))
  // 重配页的分析特征、模型构造和拟合参数由独立控件维护。
  const excluded=config.workflow?['features']:['features','scorecard','base_score','pdo','explain']
  return specs.filter(s=>!excluded.includes(s.key))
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
const binningKeys=['method','max_n_bins','min_bin_size','binning.target_bad_rates','binning.user_splits','binning.monotonic',
  'binning.missing_separate','binning.special_codes','min_n_bins','binning.user_splits_fixed','binning.strict_mode','binning.merge_empty_bins']
const modelControls=['fit.sample_weight','model.class_weight','model.early_stopping_rounds','model.eval_metric']
const treeReport=['amount','tree_report.leaf_only','tree_report.apply_rule_filter','tree_report.long_format','method','max_n_bins','min_bin_size','sample_key']
const commonByContext={
  model:['features','model:*','selector','selector_threshold','cv','threshold',...modelControls,
    'search','n_iter','search_spaces','use_holdout','test_size','sample_key','scorecard','base_score','pdo','explain',
    'model_report.metrics','model_report.binning_reference','model_excel.with_plots','random_state'],
  estimator:['model:*',...modelControls,'method.sample_weight','method.eval_metric','method.early_stopping_rounds',
    'algorithm.target_bad_rates','algorithm.min_bin_size','algorithm.min_n_bins','algorithm.monotonic','algorithm.missing_separate','algorithm.user_splits',
    'algorithm.handle_unknown','algorithm.pdo','algorithm.base_score'],
  'feature-selector':['filter.threshold','filter.iv_threshold','filter.psi_threshold','filter.k','filter.pattern','filter.strategy',
    'filter.method','filter.estimator','filter.estimator_params','filter.include','filter.exclude','filter.force_drop'],
  single:[...binningKeys,'bin_table.margins','bin_table.long_format','date','freq','amount','group','sample_key'],
  legacy_strategy:[...binningKeys,'mining','min_lift','min_samples','top_n'],
  pair:['pair_binning.method_x','pair_binning.method_y','pair_binning.max_n_bins_2d','pair_binning.max_n_bins_x','pair_binning.max_n_bins_y',
    'pair_binning.user_splits_x','pair_binning.user_splits_y','pair_binning.min_bin_size_x','pair_binning.min_bin_size_y',
    'pair_binning.missing_separate','method','max_n_bins','min_bin_size','min_n_bins','amount','bin_table.margins','sample_key'],
  binary:['tree_depth','tree_min_samples','binary_tree.criterion','binary_tree.min_samples_split','binary_tree.missing',...treeReport,'random_state'],
  multiway:['tree_depth','tree_min_samples','multiway_tree.criterion','multiway_tree.min_samples_split','multiway_tree.alpha','multiway_tree.missing_separate',...treeReport],
  ruleset:['ruleset_analysis.filter_cols','ruleset_analysis.long_format','rule_report.margins','rule_report.long_format',
    'swap_report.current_pass_rate','swap_report.features','date','freq','amount','group','method','max_n_bins','min_bin_size','sample_key'],
  third_party:['method','max_n_bins','min_bin_size','binning.target_bad_rates','binning.user_splits','pictures','long_format',
    'feature_report.score_direction','date','freq','amount','corr','margins','dropna','min_n_bins','binning.monotonic',
    'binning.missing_separate','binning.special_codes','feature_report.binning_fallback','feature_bins.return_cols','binning.strict_mode','binning.merge_empty_bins'],
  explore:['bins','freq','summary.method','summary.max_n_bins','summary.psi_method','summary.percentiles','summary.percentile_share',
    'summary.group','summary.date','summary.freq','summary.model_type','summary.model_params','summary.bin_params'],
  interaction:['bins','freq'],
  explain:['sample_shap.max_display','sample_shap.background_size','sample_shap.value_precision'],
}

// 底层签名可能把日志与并行开关放在业务选项之前；保留这些项在全部参数中可查。
const technicalKeys=new Set(['n_jobs','parallel_backend','verbose','verbosity','logging_level','history_policy','max_history','dpi','fontdict'])

// 库接口常仅提供英文参数名。常用项补展示名，不改变 JSON 和提交使用的键。
const commonLabels={
  method_x:'X 轴分箱方法',method_y:'Y 轴分箱方法',max_n_bins_x:'X 轴最多分箱数',max_n_bins_y:'Y 轴最多分箱数',
  min_bin_size_x:'X 轴每箱最少样本',min_bin_size_y:'Y 轴每箱最少样本',max_n_bins_2d:'二维合并后最多分箱数',
  monotonic:'单调性约束',missing_separate:'缺失值单独分箱',special_codes:'特殊值',target_bad_rates:'目标坏样本率',
  strict_mode:'严格模式',merge_empty_bins:'合并空箱',min_bin_size:'每箱最少样本',min_n_bins:'最少分箱数',
  sample_weight:'样本权重',class_weight:'类别权重',early_stopping_rounds:'早停轮数',eval_metric:'训练评估指标',
  metrics:'附加评估指标',binning_reference:'分箱基准',with_plots:'导出图表',score_direction:'评分方向',
  binning_fallback:'分箱失败时降级',return_cols:'分箱展示列',filter_cols:'报告展示列',long_format:'长表输出',margins:'合计行',
  min_samples_split:'分裂节点最少样本',criterion:'分裂准则',missing:'缺失填充值',leaf_only:'仅叶节点',apply_rule_filter:'应用规则筛选',
  alpha:'显著性水平',current_pass_rate:'当前通过率',features:'分析特征',max_display:'最多展示特征数',
  background_size:'背景样本数',value_precision:'数值精度',psi_method:'PSI 计算方式',percentiles:'分位点',percentile_share:'分位占比口径',
  model_type:'模型类型',model_params:'模型参数',bin_params:'分箱参数',max_n_bins:'最多分箱数',
  'summary.method':'概况分箱方法','summary.group':'PSI 分组字段','summary.date':'PSI 日期字段','summary.freq':'PSI 时间频率',
  threshold:'筛选阈值',iv_threshold:'IV 阈值',psi_threshold:'PSI 阈值',pattern:'匹配表达式',strategy:'筛选策略',
  estimator:'基础模型',estimator_params:'基础模型参数',include:'指定保留字段',exclude:'排除字段',force_drop:'强制删除字段',
  handle_unknown:'未知类别处理',pdo:'赔率翻倍分差 PDO',base_score:'基准分',
}

export function orderParameters(entries,context){
  const priority=commonByContext[context]||[]
  return entries.map(entry=>{
    const key=(entry.formScope==='model'||entry.group==='模型超参数')&&!entry.scope?'model:*':entry.id
    const rank=entry.unavailable?-1:priority.indexOf(key)
    const tail=entry.unavailable?2:technicalKeys.has(entry.key||key.split('.').at(-1))?1:0
    const item={...entry,common:rank>=0,rank:rank>=0?rank:priority.length+tail}
    if(item.common&&item.scope&&!item.label)item.label=commonLabels[item.id]||commonLabels[item.key]
    return item
  }).sort((a,b)=>a.rank-b.rank)
}
