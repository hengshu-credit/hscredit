import test from 'node:test'
import assert from 'node:assert/strict'
import {
  emptyField, inspectorSchema, inspectorSections, parameterHint, quickSettings, requiredField,
} from '../src/flow-inspector.js'

test('报告参数按用途编排，目录新增字段也可编辑，且每个字段只显示一次', () => {
  const fields = ['group_col', 'features', 'bins', 'min_n_bins', 'min_bin_size', 'method', 'pictures',
    'corr', 'margins', 'dropna', 'long_format', 'freq', 'future_option']
  const groups = inspectorSections('feature_batch_report', fields)
  assert.deepEqual(groups[0].keys, ['features', 'group_col'])
  assert.deepEqual(groups[1].keys, ['method', 'bins'])
  assert.ok(groups.find(g => g.title === '报告内容').keys.includes('long_format'))
  assert.deepEqual(groups.find(g => g.advanced).keys, ['min_n_bins', 'min_bin_size', 'dropna', 'freq'])
  assert.deepEqual(groups.flatMap(g => g.keys).sort(), fields.slice().sort())
  assert.deepEqual(inspectorSections('comparison_report', []), [])
})

test('只编排当前启用的字段，模型训练、回归、分区和搜索的关联配置不丢失', () => {
  const names = (op, fields) => inspectorSections(op, fields).map(g => g.keys)
  assert.deepEqual(names('train_model', ['params','fit_params','seed']), [['params'], ['fit_params','seed']])
  assert.deepEqual(names('train_regression', ['params','features','seed']), [['features','params'], ['seed']])
  assert.deepEqual(names('split_dataset', ['parts','time_col','time_mode','cutoffs','gap']),
    [['time_col','time_mode'], ['parts','cutoffs'], ['gap']])
  assert.deepEqual(names('configure_search', ['sampler','sampler_kwargs','metric','metric_code','metric_direction']),
    [['sampler'], ['metric','metric_code','metric_direction'], ['sampler_kwargs']])
})

test('时序构图常用设置区分必填字段、可选逐笔回溯和全局快照', () => {
  const op='temporal_graph'
  const fields=['time_col','cutoff_col','target','user_col','features','freq','cutoff','max_neighbors','report_fields']
  assert.deepEqual(inspectorSections(op,fields).map(g=>g.keys),[
    ['target','user_col','features'],['time_col','cutoff_col','cutoff','freq','max_neighbors'],['report_fields'],
  ])
  assert.deepEqual(fields.filter(key=>requiredField(key,op,{},{})),['time_col','target','features','freq'])
})

test('图报告沿用评估分箱目录并识别可空的整数与范围，原始目录不变', () => {
  const spec = {output:'report', params:{
    method:{type:'string',default:'quantile'}, report_class:{anyOf:[{type:'integer',minimum:0},{type:'null'}],default:null},
  }}
  const catalog = {evaluate_report:{params:{method:{enum:['quantile','tree']}}}}
  const fields = inspectorSchema(spec,catalog)
  assert.deepEqual(fields.method.enum,['quantile','tree'])
  assert.equal(fields.report_class.type,'integer')
  assert.equal(fields.report_class.minimum,0)
  assert.equal(fields.report_class.default,null)
  assert.equal(spec.params.method.enum,undefined)
  assert.equal(spec.params.report_class.type,undefined)
})

test('必填提示跟随字段筛选和分区方式，合法的零与关闭状态不算空值', () => {
  assert.equal(requiredField('fields','field_set',{}, {mode:'keep'}),true)
  assert.equal(requiredField('fields','field_set',{}, {mode:'exclude'}),false)
  assert.equal(requiredField('stratify','split_stratified',{}, {},'stratified'),true)
  assert.equal(requiredField('stratify','split_dataset',{}, {},'random'),false)
  assert.equal(requiredField('group_col','exploration_report',{}, {}),false)
  assert.equal(requiredField('group_col','split_group',{}, {},'group'),true)
  assert.equal(requiredField('metrics','regression_report',{minItems:1},{}),true)
  for (const value of [null,undefined,' ',[],['2025-01-01',''],{}]) assert.equal(emptyField(value),true)
  for (const value of [0,false,'0',['FPD'],{C:[0.01]}]) assert.equal(emptyField(value),false)
})

test('分区总和与分箱上下限在对应控件附近提示，时间边界不提示比例', () => {
  const parts = [{ratio:0.6},{ratio:0.3}]
  assert.match(parameterHint('parts','split_dataset',{parts},'random'), /90%/)
  assert.equal(parameterHint('parts','split_dataset',{parts,time_mode:'cutoff'},'time'),'')
  assert.match(parameterHint('min_n_bins','feature_batch_report',{min_n_bins:6,bins:5}),/不能超过/)
  assert.equal(parameterHint('min_n_bins','feature_batch_report',{min_n_bins:5,bins:5}),'')
  assert.match(parameterHint('features','exploration_report',{}),/前 3 个/)
})

test('筛选器、图学习器与编码器显示可直接编辑的参数，同时保留实际值和后端选项', () => {
  const spec = {selector_options:{threshold:{default:0.02},include:{default:null},method:{default:'pearson',choices:['pearson','spearman']}}}
  const settings = quickSettings(spec)
  assert.deepEqual(settings.map(s => s.key),['threshold','method'])
  assert.equal(settings[0].default,0.02)
  assert.deepEqual(settings[1].choices.map(c => c.value),['pearson','spearman'])
  const graph = quickSettings({family:'train_graph',defaults:{params:{max_epochs:12,hidden_dim:32}}})
  assert.deepEqual(graph.map(s => s.default),[12,32])
  const encoder = quickSettings({class_options:{training_mode:{default:'oof'},normalize:{default:false}}})
  assert.deepEqual(encoder[0].choices.map(c => c.value),['in_sample','oof'])
  assert.equal(encoder[1].default,false)
  assert.equal(quickSettings({},[{key:'fit_intercept',label:'fit_intercept',default:true}])[0].label,'拟合截距')
})
