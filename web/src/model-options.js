import {option, choices} from './workflow-parameters.js'

export function modelOptions(catalog) {
  const groups = new Map()
  for (const [key, model] of Object.entries(catalog)) {
    const label = model.group || '其他模型'
    if (!groups.has(label)) groups.set(label, [])
    groups.get(label).push({
      value: key,
      label: model.name,
      disabled: !model.available,
      reason: model.reason,
    })
  }
  return Array.from(groups, ([label, children]) => ({value: label, label, children}))
    .filter(group => group.children.length > 0)
}

export function modelDescription(model) {
  return model.description || model.note || model.group
}

export function modelParameterSpecs(model) {
  return Object.entries(model?.params || {}).map(([key,value]) =>
    option(key,model.parameter_specs?.[key]?.label || key,model.parameter_specs?.[key]?.description || '训练时传给模型的参数',value,{
      group:'模型超参数', formScope:'model', jsonValue:['max_depth','min_samples_leaf'].includes(key), ...(model.choices?.[key] ? {choices:choices(model.choices[key])} : {}),
    }))
}

export function selectedModelParameters(keys,catalog,overrides={}) {
  return Object.fromEntries(keys.map(key=>[key,{...catalog[key]?.params,...overrides[key]}]))
}

const modelLabels={
  sample_weight:'样本权重',class_weight:'类别权重',class_weights:'类别权重',scale_pos_weight:'正样本权重',
  early_stopping_rounds:'早停轮数',eval_metric:'训练评估指标',fit_intercept:'拟合截距',
  max_history:'最多保留训练记录数',history_policy:'训练记录保留策略',bootstrap:'有放回抽样',
  max_leaf_nodes:'最大叶节点数',min_child_samples:'叶节点最少样本数',tol:'收敛容差',
}
function labeledModelParams(params) {
  return Object.fromEntries(Object.entries(params||{}).map(([key,spec])=>
    [key,modelLabels[key]?{label:modelLabels[key],...spec}:spec]))
}

// 新建、重配与对比行共用同一组用途。参数名最终由该模型的后端目录和原生接口校验。
export function modelParameterGroups(modelKey,model) {
  const groups={model:{label:'模型构造参数',params:labeledModelParams(model?.extra_params),modelKey,custom:true}}
  if(Object.keys(model?.fit_params||{}).length){
    groups.fit={label:'模型拟合参数',params:labeledModelParams(model.fit_params),modelKey,custom:true}
  }
  return groups
}

export function editedModelParameters(defaults,original,values,extra) {
  const basic=Object.entries(values).filter(([key,value])=>
    Object.hasOwn(original,key)||value!==defaults[key])
  return {...Object.fromEntries(basic),...extra}
}
