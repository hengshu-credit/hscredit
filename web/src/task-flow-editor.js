import {parseParameterJson} from './parameter-overrides.js'
import {taskFieldKeys,taskParamLabel} from './task-flow.js'

// 参数分散在各计算步骤。只在展示控件依赖时合并，保存和执行仍提交独立的节点配置。
export function taskConfiguration(graph){
  const config={},library_params={}
  for(const {params} of graph.nodes){
    Object.assign(config,params)
    Object.assign(library_params,params.library_params)
  }
  return {...config,library_params}
}

// 自动画布的结果只与实际步骤和参数对应，移动节点、改名或 JSON 键换序不改变运行内容。
export function taskExecutionKey(graph){
  return JSON.stringify(graph.nodes.map(({id,op,params})=>[id,op,params]),(_,value)=>
    value&&typeof value==='object'&&!Array.isArray(value)
      ?Object.fromEntries(Object.keys(value).sort().map(key=>[key,value[key]])):value)
}

export function taskEditorKeys(node,config){
  const keys=new Set(taskFieldKeys(node))
  // 未启用的可选分支，其开关在首节点中。开启后按预览返回的新归属显示。
  if(config.kind==='model'&&config.workflow&&Object.hasOwn(node.params,'model_mode'))keys.add('model_mode')
  if(config.kind==='strategy'&&!config.workflow&&Object.hasOwn(node.params,'mining'))keys.add('mining')
  if(config.kind==='explore'&&config.workflow){
    if(Object.hasOwn(node.params,'features'))keys.add('features')
    if(config.features?.length&&Object.hasOwn(node.params,'group'))keys.add('group')
  }
  return [...keys]
}

export function readNodeParameters(text,node,graph){
  let values
  try{values=parseParameterJson(text)}catch(e){throw e instanceof SyntaxError?Error('请检查节点参数的 JSON 格式'):e}
  if(!values||typeof values!=='object'||Array.isArray(values))throw Error('节点参数需要填写 JSON 对象')
  for(const key of ['kind','workflow']){
    if(values[key]!==node.params[key])throw Error('请保留原任务的'+taskParamLabel(key))
  }
  for(const other of graph.nodes){
    if(other.id===node.id)continue
    const conflicts=Object.keys(values).filter(k=>k!=='library_params'&&Object.hasOwn(other.params,k))
    const scopes=Object.keys(values.library_params||{}).filter(k=>Object.hasOwn(other.params.library_params||{},k))
    if(conflicts.length||scopes.length)throw Error('请在「'+other.title+'」节点编辑'+[...conflicts.map(taskParamLabel),...scopes].join('、'))
  }
  for(const [key,v] of Object.entries(values)){
    if(Array.isArray(node.params[key])&&!Array.isArray(v))throw Error(taskParamLabel(key)+'需要填写数组')
    if(['library_params','model_params','model_fit_params','search_spaces','axis_options'].includes(key)&&(!v||typeof v!=='object'||Array.isArray(v)))throw Error(taskParamLabel(key)+'需要填写对象')
  }
  return values
}

export function selectModels(params,models){
  const next={models}
  for(const key of ['model_params','model_fit_params','search_spaces']){
    next[key]=Object.fromEntries(Object.entries(params[key]||{}).filter(([name])=>models.includes(name)))
  }
  return next
}
