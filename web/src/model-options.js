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
