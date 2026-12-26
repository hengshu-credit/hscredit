// 页面参数只描述交互；拟合和报告使用服务端的 hscredit 接口。
import {computed,ref,shallowReactive,watch} from 'vue'
import {runningStatuses} from './exploration.js'
import {appendOutput,followOutput} from './task-output.js'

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
  const mining={when:d=>d.mining,requires:'请先启用挖掘规则'}
  const scoring={when:d=>d.scorecard,requires:'请先启用概率转评分'}
  const tuning={when:d=>d.search,requires:'请先启用超参数搜索'}
  const controls={
    sample_key:{fields:columns,group:'训练与验证'},
    features:{fields:columns,multi:true,limit:Object.hasOwn(catalog?.fields?.features||{},'workflow_limit')?catalog.fields.features.workflow_limit:catalog?.fields?.features?.limit,hint:'留空使用推荐特征或全部非标签来源字段'},
    date:{fields:columns.filter(c=>c.kind==='date'),...report},
    group:{fields:columns,...report}, amount:{fields:columns.filter(c=>c.kind==='numeric'),...report},
    freq:exploration?{custom:true}:{when:d=>!!d.date,requires:'请先选择时间字段',...report}, explain:report,
    pictures:{hint:'分箱图、KS 曲线',multi:true},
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
const binningKeys=['method','max_n_bins','min_bin_size','min_n_bins','binning.monotonic','binning.missing_separate']
const commonByContext={
  model:['features','sample_key','model:*','cv','use_holdout','test_size','selector','selector_threshold','search','n_iter','search_spaces','threshold','scorecard','base_score','pdo'],
  estimator:['model:*'],
  single:[...binningKeys,'sample_key'],
  legacy_strategy:[...binningKeys,'mining','min_lift','min_samples','top_n'],
  pair:['pair_binning.method_x','pair_binning.method_y','pair_binning.max_n_bins_2d',...binningKeys],
  binary:['tree_depth','tree_min_samples',...binningKeys],
  multiway:['tree_depth','tree_min_samples','multiway_tree.criterion',...binningKeys],
  ruleset:['date','amount','group','ruleset_analysis.filter_cols','ruleset_analysis.long_format'],
  third_party:['method','max_n_bins','min_bin_size','long_format','margins','dropna','pictures','corr','date','amount','freq','min_n_bins','binning.target_bad_rates','binning.strict_mode','binning.merge_empty_bins'],
  explore:['bins','freq','summary.psi_method','summary.max_n_bins','summary.percentiles'],
  interaction:['bins','freq'],
  explain:['sample_shap.max_display','sample_shap.background_size','sample_shap.value_precision'],
}

export function orderParameters(entries,context){
  const priority=commonByContext[context]||[]
  return entries.map(entry=>{
    const key=(entry.formScope==='model'||entry.group==='模型超参数')&&!entry.scope?'model:*':entry.id
    const rank=priority.indexOf(key)
    return {...entry,common:rank>=0,rank:rank>=0?rank:priority.length}
  }).sort((a,b)=>a.rank-b.rank)
}
