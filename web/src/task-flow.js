// 任务画布沿用流程画布的节点、端口和结果协议，算子由任务配置决定。
export const isTaskFlow=graph=>!!graph?.nodes?.some(node=>node.op==='task_result')

const categories={
  数据获取:['explore_snapshot','interaction_source','strategy_snapshot','strategy_samples','model_source','third_party_source','explanation_source'],
  样本划分:['model_samples','strategy_sample','strategy_labels','third_party_overdue','third_party_target'],
  特征筛选:['model_screen'],
  分箱器:['strategy_bins','strategy_pair','explore_binning'],
  规则:['strategy_single','strategy_mine','strategy_binary','strategy_multiway','ruleset_combine'],
  数据挖掘:['explore_summary','explore_interaction','explore_group_summary','interaction_statistics'],
  分类模型:['model_candidates','model_result']
}
const groups=Object.fromEntries(Object.entries(categories).flatMap(([group,ops])=>ops.map(op=>[op,group])))
const labels={
  kind:'任务类型',workflow:'工作台流程',dataset_id:'数据集',dataset_revision:'数据版本',psi_dataset:'PSI 对照样本',
  evaluation_datasets:'评估数据集',test_dataset:'测试数据集',features:'分析字段',feature:'主字段',other:'对照字段',
  target:'目标标签',targets:'目标标签',evaluation_targets:'评估标签',positive_label:'正类取值',positive_labels:'各标签正类取值',
  target_order:'标签顺序',primary_index:'主标签序号',label_mode:'标签模式',tag:'逾期字段',operator:'比较方式',dpd:'逾期天数',
  overdue:'逾期字段',dpds:'逾期阈值',overdue_operator:'逾期判断',del_grey:'剔除灰样本',handle_missing_target:'缺失标签处理',
  include_target_features:'允许标签来源入选',axis_options:'各字段设置',date:'日期字段',group:'分组字段',group_time:'时间分组',
  amount:'金额字段',freq:'时间频率',bins:'分布格数',library_params:'高级参数',method:'分箱方法',min_n_bins:'最少分箱数',
  max_n_bins:'最多分箱数',min_bin_size:'最小箱样本量或占比',strategy_mode:'挖掘模式',mining:'挖掘规则',min_lift:'最低提升度',
  min_samples:'最少命中样本数',top_n:'最多规则数',tree_depth:'树深度',tree_min_samples:'最小叶节点样本数',
  tree_edits:'手动调整',tree_node_order:'节点编号顺序',selected_rules:'已选规则',rule_logic:'组合逻辑',rule_name:'规则集名称',
  models:'候选模型',model_mode:'建模模式',model_params:'模型参数',model_fit_params:'拟合参数',sample_key:'样本隔离字段',
  selector:'特征筛选',selector_threshold:'筛选阈值',use_holdout:'划分留出集',test_size:'留出比例',threshold:'分类阈值',
  random_state:'随机种子',cv:'交叉验证折数',search:'参数搜索',search_spaces:'参数搜索空间',n_iter:'搜索次数',
  scorecard:'评分转换',pdo:'分数刻度',base_score:'基准分',explain:'模型解释',source_job:'来源任务',model_file:'模型文件',
  sample_rows:'样本行号',pictures:'图表类型',corr:'相关性分析',dropna:'去除缺失值',margins:'显示合计',long_format:'长表格式'
}
export const taskParamLabel=key=>Object.hasOwn(labels,key)?labels[key]:key

// 首节点还保存重配时需要的其他表单默认值。主视图只列出本步骤的配置，原值仍保留在完整参数中。
const sourceFields={
  explore_snapshot:['psi_dataset'],interaction_source:[],strategy_samples:['features','test_dataset','evaluation_datasets','sample_key'],
  strategy_snapshot:['features'],model_source:['features','test_dataset','evaluation_datasets'],
  model_screen:['selector','selector_threshold'],third_party_source:['features'],explanation_source:['source_job','model_file']
}
export function taskFieldKeys(node){
  const p=node.params||{}
  const preferred=sourceFields[node.op]
  if(preferred)return ['dataset_id','dataset_revision',...preferred,'library_params'].filter(k=>Object.hasOwn(p,k))
  return Object.keys(p).filter(k=>!['kind','workflow'].includes(k))
}

export function taskFlowCatalog(graph){
  const upstream=new Set(graph.edges.map(e=>e.target))
  return Object.fromEntries(graph.nodes.map(n=>{
    const input=upstream.has(n.id),group=groups[n.op]||'分析报告'
    return [n.op,{
      task:true,label:n.title||'分析步骤',group,category:group,data_source:!!n.params?.dataset_id,
      defaults:{},fixed:{},params:{},inputs:input?['data']:[],output:n.op==='task_result'?'report':'data',
      input_ports:input?[{id:'in',label:'上游结果',binding:'输入',types:['data']}]:[]
    }]
  }))
}

export function taskNodeSummary(node,sourceCaption,models){
  const p=node.params||{}
  if(p.dataset_id)return [sourceCaption||'数据集快照','v'+(p.dataset_revision||1)].join(' · ')
  if(node.op==='model_candidates')return (p.models||[]).map(k=>models?.[k]?.name||k).join('、')||'拟合与预测'
  if(node.op==='task_result')return '结果表与工作簿'
  if(p.label_mode==='overdue')return (p.overdue||[]).join('、')+' '+(p.overdue_operator||'>')+' '+(p.dpds||[]).join('、')+' 天'
  if(p.targets?.length)return p.targets.join('、')
  if(p.target)return typeof p.target==='string'?'目标 · '+p.target:Object.keys(p.target).join('、')
  if(p.features?.length)return p.features.length+' 个字段'
  if(p.max_n_bins)return '最多 '+p.max_n_bins+' 箱'
  if(p.group)return '按 '+p.group+' 分组'
  if(p.tree_depth)return '最大深度 '+p.tree_depth
  if(p.selected_rules?.length)return p.selected_rules.length+' 条规则'
  if(p.bins)return p.bins+' 个分布区间'
  const count=taskFieldKeys(node).length
  return count?count+' 项配置':'使用上游结果'
}
