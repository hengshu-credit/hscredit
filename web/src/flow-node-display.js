import {nodeSummary, optionLabels} from './flow-graph.js'
import {taskNodeSummary} from './task-flow.js'

// 两个算子对外都叫「CatBoost 编码」，分别使用有序目标统计和提升树。
export function operatorTitle(op,spec){
  return op==='CatBoostGBMEncoder'&&spec.label==='CatBoost 编码'?'CatBoost 提升树编码':spec.label
}

// 卡片只显示能区分同类节点的关键选择，完整参数仍由属性面板维护。
export function cardSummary(node,spec,sourceCaption,models){
  if(spec.task)return taskNodeSummary(node,sourceCaption,models)
  const {op}=node,p={...spec.defaults,...node.params}
  const percent=n=>Number((n*100).toFixed(2))+'%'
  const option=key=>Object.hasOwn(p.options||{},key)?p.options[key]:spec.class_options?.[key]?.default
  const features=p.features?.length?p.features.length+' 个字段':'沿用上游字段'
  if(spec.family==='split_dataset'){
    const parts=p.parts||[]
    if(spec.fixed.method==='condition')return parts.length+' 个条件分区'
    if(spec.fixed.method==='oot')return p.oot_start?'起始日 '+p.oot_start:'待设时间边界'
    if(p.time_mode==='cutoff')return (p.time_col||'时间')+' · '+parts.length+' 个分区'
    const ratios=parts.every(s=>Number.isFinite(s.ratio))?parts.map(s=>percent(s.ratio)).join(' / '):''
    return [p.stratify||p.time_col||p.group_col,ratios||parts.length+' 个分区'].filter(Boolean).join(' · ')
  }
  if(op==='split_graph')return '验证 '+percent(p.validation_ratio)+' · 测试 '+percent(p.test_ratio)
  if(op==='field_set')return p.fields?.length?(p.mode==='keep'?'保留 ':'剔除 ')+p.fields.length+' 个字段'
    :p.mode==='keep'?'待选择字段':'沿用上游字段'
  if(op==='define_rule'&&!p.expression)return '待填写规则表达式'
  if(op==='derive_feature'&&!p.expression)return '待填写衍生表达式'
  if(op==='regression_report')return p.metrics?.join(' · ')||'待选择指标'
  if(op==='graph_report')return p.bins+' 箱 · '+(p.with_plots?'含交互图':'无交互图')
  if(op==='evaluate_report')return (optionLabels[p.method]||p.method)+' · '+p.bins+' 箱'
  if(op==='exploration_report'&&p.features?.length>1)return features+' · '+p.bins+' 箱'
  if(spec.fixed?.model){
    const count=Object.keys(p.params||{}).length+Object.keys(p.fit_params||{}).length
    return [count?count+' 项自定义参数':'默认参数',p.seed!=null&&'种子 '+p.seed].filter(Boolean).join(' · ')
  }
  if(spec.family==='bin_features')return '最多 '+p.max_bins+' 箱'
  if(spec.family==='encode_features'){
    const count=Object.keys(p.options||{}).length
    return features+(count?' · '+count+' 项设置':'')
  }
  if(spec.family==='score_model'){
    if(option('base_score')!=null)return '基准 '+option('base_score')+' · PDO '+option('pdo')
    return ({descending:'概率越高分越低',ascending:'概率越高分越高'})[option('direction')]||'自动判断评分方向'
  }
  if(spec.family==='calibrate_model'&&option('n_bins'))return '校准评估 · '+option('n_bins')+' 箱'
  const summary=nodeSummary({...node,params:p},spec,sourceCaption,models)
  return spec.selector_options&&summary===op?features:summary
}

const shortLabels={
  上游数据:'数据',标签定义:'标签',标签规则:'规则',训练集:'训练',评估集:'评估',测试集:'测试',建模样本:'建模',
  左数据集:'左表',右数据集:'右表',左数据表:'左表',右数据表:'右表',独立评估集:'评估',追加评估样本:'追加',
  无标签预训练集:'预训',搜索配置:'调参',固定图划分:'划分',验证搜索:'调参',分类模型:'模型',独立校准集:'校准',
  对照集:'对照',拟合数据:'拟合',已拟合筛选器:'筛选',待筛数据集:'待筛',分析数据:'分析','PSI 对照表':'对照',
  评估制品:'制品',评估对象:'对象',评估样本:'样本',筛后数据:'数据',有效规则:'有效',全部叶规则:'全部'
}
export function portLabel(label,limit){
  if(limit<1||!label)return ''
  const key=label.split(/（| \/ /)[0]
  const short=Object.hasOwn(shortLabels,key)?shortLabels[key]:key.replace(/^数据 (\d+)$/,'表$1')
  const text=label.length<=limit?label:short
  if(text.length>limit&&/^表\d+$/.test(text))return text.slice(1)
  return text.length>limit?text.slice(0,limit-1)+'…':text
}

// 在输出端就能找到可连接的分析报告。分组内仍保留服务端算子顺序。
export function nextGroups(options,query){
  const term=query.trim().toLowerCase()
  const groups=new Map()
  for(const [op,spec] of options){
    if(term&&![op,spec.group,spec.subgroup,spec.class_name,spec.label,operatorTitle(op,spec)].join(' ').toLowerCase().includes(term))continue
    if(!groups.has(spec.group))groups.set(spec.group,[])
    groups.get(spec.group).push({op,spec})
  }
  return [...groups].sort(([a],[b])=>Number(b==='分析报告')-Number(a==='分析报告'))
}
