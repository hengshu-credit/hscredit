import test from 'node:test'
import assert from 'node:assert/strict'
import * as workflow from '../src/workflow-parameters.js'

test('图表默认提示取自任务目录，报告、探索和交互均允许自定义时间频率',()=>{
  const fields={
    freq:{key:'freq',default:'M',choices:[{value:'M',label:'月'}]},
    pictures:{key:'pictures',default:['hist'],choices:[{value:'hist',label:'分布直方图'}]},
  }
  const catalog={forms:{binning:[],third_party:['pictures','freq'],explore:['freq'],interaction:['freq']},fields}
  const [pictures,freq]=workflow.workflowSpecs(catalog,'third_party')
  assert.equal(pictures.hint,'分布直方图')
  assert.equal(freq.when({date:null}),false)
  assert.equal(freq.when({date:'放款时间'}),true)
  assert.equal(freq.custom,true)
  for(const kind of ['explore','interaction']){
    const [entry]=workflow.taskParameterSpecs(catalog,{kind})
    assert.equal(entry.custom,true)
    assert.deepEqual(entry.choices.map(c=>c.value),['M','Y','h'])
  }
  assert.deepEqual(fields.freq.choices,[{value:'M',label:'月'}])
})

test('重配修改坏样本取值时保留原有手选特征，仅取消新增的标签来源',()=>{
  const original={kind:'third_party',target:'FPD',positive_label:1,features:['FPD','MOB1','青云24']}
  assert.deepEqual(workflow.featuresAfterTargetChange(original,{target:'FPD',positive_label:0}),original.features)
  assert.deepEqual(workflow.featuresAfterTargetChange(original,{label_mode:'overdue',overdue:['MOB1']}),['FPD','青云24'])
  assert.deepEqual(workflow.featuresAfterTargetChange(original,{target:{首逾:{field:'FPD'},逾期:{field:'MOB1'}}}),['FPD','青云24'])
  assert.deepEqual(original.features,['FPD','MOB1','青云24'])
})

test('重配实验保留显式模型设置、样本绑定和参数作用域，删除未选模型不会给当前模型补默认值',()=>{
  const original={kind:'model',workflow:true,model_mode:'experiment',models:['logistic'],features:['评分'],
    model_params:{logistic:{C:0.3},random_forest:{max_depth:4}},model_fit_params:{logistic:{sample_weight:'金额'},random_forest:{}},
    search:true,search_spaces:{logistic:{C:[0.1,1]},random_forest:{max_depth:[1,3]}},
    test_dataset:{id:'其他',revision:2},evaluation_datasets:[{id:'验证',revision:3}],library_params:{binning:{missing_separate:false}}}
  const config=workflow.reconfiguredTask(original)
  assert.deepEqual(config.model_params,{logistic:{C:0.3}})
  assert.deepEqual(config.model_fit_params,{logistic:{sample_weight:'金额'}})
  assert.deepEqual(config.search_spaces,{logistic:{C:[0.1,1]}})
  for(const key of ['test_dataset','evaluation_datasets','library_params'])assert.deepEqual(config[key],original[key])
  assert.ok(original.model_params.random_forest)
  assert.deepEqual(workflow.reconfiguredTask({...original,models:['xgboost'],search:false}).model_params,{xgboost:{}})
})

test('探索字段重排使主字段同步，过滤未选择字段的单独设置，不移除其它参数',()=>{
  const original={kind:'explore',workflow:true,features:['青云24','放款时间'],feature:'渠道',axis_options:{渠道:{top_n:5},青云24:{bins:8},放款时间:{freq:'2W'}},bins:20,freq:'M'}
  const config=workflow.reconfiguredTask(original)
  assert.equal(config.feature,'青云24')
  assert.deepEqual(config.axis_options,{青云24:{bins:8},放款时间:{freq:'2W'}})
  assert.equal(config.bins,20)
  assert.equal(config.freq,'M')
  assert.equal(original.axis_options.渠道.top_n,5)
})

function order(context,ids){
  const entries=ids.map(id=>{
    const [scope,key]=id.split('.')
    if(key)return {id,scope,key}
    return {id,key:id,formScope:id.startsWith('model:')?'model':undefined}
  })
  const sorted=workflow.orderParameters(entries,context)
  assert.deepEqual(sorted.map(s=>s.id).sort(),[...ids].sort())
  return sorted.filter(s=>s.common).map(s=>s.id)
}

test('单模型和对比行先列核心超参数和权重，日志、并行、拟合与构造的同名项不挤占首屏',()=>{
  const model=['model.verbose','model.n_jobs','model.class_weight','model.early_stopping_rounds','fit.sample_weight','fit.eval_metric','model.eval_metric','model:n_estimators','model:max_depth','model:learning_rate']
  const core=['model:n_estimators','model:max_depth','model:learning_rate']
  assert.deepEqual(order('estimator',model),[...core,'fit.sample_weight','model.class_weight','model.early_stopping_rounds','model.eval_metric'])
  const common=order('model',['sample_key','features','selector','cv','model_report.metrics','model_excel.with_plots','random_state',...model])
  assert.deepEqual(common.slice(0,4),['features',...core])
  for(const key of ['fit.sample_weight','model.class_weight','model_report.metrics','model_excel.with_plots'])assert.ok(common.includes(key))
  assert.ok(common.indexOf('selector')<common.indexOf('sample_key'))
})

test('三方、单变量和二维分箱优先展示各自的切点与分箱设置',()=>{
  const source=['method','max_n_bins','min_bin_size','binning.user_splits','binning.special_codes','binning.target_bad_rates','binning.parallel_backend']
  for(const mode of ['third_party','single']){
    const common=order(mode,[...source,'bin_table.margins','pictures','feature_report.score_direction','feature_report.binning_fallback'])
    assert.ok(common.indexOf('binning.target_bad_rates')>=0&&common.indexOf('binning.target_bad_rates')<4)
    assert.ok(common.includes('binning.user_splits')&&common.includes('binning.special_codes'))
    assert.ok(!common.includes('binning.parallel_backend'))
    if(mode==='third_party')assert.ok(common.includes('feature_report.score_direction')&&common.includes('feature_report.binning_fallback'))
    else assert.ok(common.includes('bin_table.margins'))
  }
  const pair=order('pair',[...source,'pair_binning.max_n_bins_x','pair_binning.max_n_bins_y','pair_binning.method_y','pair_binning.method_x','pair_binning.user_splits_x','pair_binning.user_splits_y'])
  assert.deepEqual(pair.slice(0,4),['pair_binning.method_x','pair_binning.method_y','pair_binning.max_n_bins_x','pair_binning.max_n_bins_y'])
  assert.ok(pair.includes('pair_binning.user_splits_x')&&pair.includes('pair_binning.user_splits_y'))
  assert.deepEqual(order('pair',['sample_key','amount','bin_table.margins']),['amount','bin_table.margins','sample_key'])
})

test('树、规则、探索与画布优先列出当前用途的业务选项，完整目录保留全部条目',()=>{
  const cases={
    binary:['tree_depth','tree_min_samples','binary_tree.criterion','amount','tree_report.leaf_only'],
    multiway:['tree_depth','tree_min_samples','multiway_tree.criterion','multiway_tree.min_samples_split','amount'],
    ruleset:['ruleset_analysis.filter_cols','ruleset_analysis.long_format','rule_report.margins','swap_report.current_pass_rate'],
    explore:['bins','freq','summary.method','summary.max_n_bins','summary.psi_method','summary.percentiles'],
    'feature-selector':['filter.threshold','filter.estimator','filter.include','filter.exclude'],
    estimator:['method.sample_weight','method.eval_metric'],
  }
  for(const [mode,keys] of Object.entries(cases)){
    assert.deepEqual(order(mode,['model.verbose',...keys.slice().reverse(),'summary.parallel_backend']),keys,mode)
  }
  const sorted=workflow.orderParameters([{id:'summary.n_jobs'},{id:'summary.fillna'},{id:'summary.max_n_bins',unavailable:true}],'explore')
  assert.equal(sorted[0].id,'summary.fillna')
  assert.equal(sorted.length,3)
  assert.ok(!sorted.some(s=>s.common))
})

test('常用扩展项补中文检索名称，目录已有名称与实际参数键保持原样',()=>{
  const entries=[
    {id:'pair_binning.method_x',key:'method_x',scope:'pair_binning'},
    {id:'pair_binning.method_y',key:'method_y',scope:'pair_binning',label:'已有名称'},
  ]
  const [x,y]=workflow.orderParameters(entries,'pair')
  assert.equal(x.label,'X 轴分箱方法')
  assert.equal(x.key,'method_x')
  assert.equal(y.label,'已有名称')
  assert.equal(entries[0].label,undefined)
})
