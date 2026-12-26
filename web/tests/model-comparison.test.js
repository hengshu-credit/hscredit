import test from 'node:test'
import assert from 'node:assert/strict'
import {modelParameterSpecs,selectedModelParameters,modelParameterGroups,editedModelParameters} from '../src/model-options.js'
import {parameterDocument,readParameterDocument} from '../src/parameter-overrides.js'

test('多模型对比按模型标识合并默认值和独立配置，只提交当前选中的模型',()=>{
  const catalog={
    random_forest:{params:{n_estimators:100,max_depth:6}},
    extra_trees:{params:{n_estimators:100,max_depth:6}},
  }
  const overrides={random_forest:{max_depth:3},extra_trees:{n_estimators:50},logistic:{C:2}}
  const params=selectedModelParameters(['extra_trees','random_forest'],catalog,overrides)
  assert.deepEqual(params,{extra_trees:{n_estimators:50,max_depth:6},random_forest:{n_estimators:100,max_depth:3}})
  assert.deepEqual(Object.keys(params),['extra_trees','random_forest'])
  params.extra_trees.max_depth=9
  assert.equal(catalog.extra_trees.params.max_depth,6)
  assert.equal(params.random_forest.max_depth,3)
  assert.deepEqual(selectedModelParameters([],catalog,overrides),{})
})

test('单模型行的编辑器只包含该模型支持的参数和可选值',()=>{
  const specs=modelParameterSpecs({params:{C:1,kernel:'rbf'},choices:{kernel:['rbf','linear']}})
  assert.deepEqual(specs.map(s=>s.key),['C','kernel'])
  assert.deepEqual(specs[1].choices.map(c=>c.value),['rbf','linear'])
  assert.deepEqual(modelParameterSpecs({params:{}}),[])
})

test('模型构造与拟合参数可按模型分别手填，同名参数独立往返 JSON',()=>{
  const model={params:{n_estimators:100},extra_params:{verbose:{default:false}},fit_params:{verbose:{}}}
  const groups=modelParameterGroups('lightgbm',model)
  for(const group of Object.values(groups)){
    assert.equal(group.modelKey,'lightgbm')
    assert.equal(group.custom,true)
  }
  const specs=modelParameterSpecs(model)
  const extra={model:{cat_smooth:8,verbose:false},fit:{verbose:true,sample_weight:'权重'}}
  const json=parameterDocument(specs,model.params,extra,groups)
  assert.equal(json['model.verbose'],false)
  assert.equal(json['fit.verbose'],true)
  const restored=readParameterDocument(JSON.stringify(json),specs,groups)
  assert.deepEqual(JSON.parse(JSON.stringify(restored.overrides)),extra)
  assert.equal(modelParameterGroups('rulesclassifier',{fit_params:{}}).fit,undefined)
})

test('重配保留原有显式默认值，重置能删除扩展参数，不替用户新增未改动的默认值',()=>{
  const defaults={max_depth:6,n_estimators:100,min_samples_leaf:5}
  const original={n_estimators:100,min_samples_leaf:3,max_history:7}
  const values={...defaults,min_samples_leaf:0.15}
  assert.deepEqual(editedModelParameters(defaults,original,values,{bootstrap:false}),{n_estimators:100,min_samples_leaf:0.15,bootstrap:false})
  assert.deepEqual(editedModelParameters(defaults,{},defaults,{}),{})
})
