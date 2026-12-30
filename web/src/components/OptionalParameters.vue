<script setup>
import {computed,inject,nextTick,onBeforeUnmount,ref,watch} from 'vue'
import {Plus,Search,Setting,Star,StarFilled} from '@element-plus/icons-vue'
import {api} from '../api'
import {readDraft,writeDraft} from '../form-drafts'
import ParameterControl from './ParameterControl.vue'
import TableFrame from './TableFrame.vue'
import {adjustedValues,adjustmentOrder,emptyLabel,monotonicLabels,optionLabel,splitExample} from '../parameter-adjustments'
import CodeEditor from './CodeEditor.vue'
import {acceptsParameter,availableParameters,findParameters,mergeParameterPatch,parameterCheckRequest,parameterSchema,parameterSections,parameterRows,parameterText,parseParameterValue,parseParameterJson,parseRows,parameterDocument,readParameterDocument,validateFormValue} from '../parameter-overrides'
import {orderParameters,parameterGroup} from '../workflow-parameters'
import {isSplitParameter,normalizeBinningJson} from '../binning-input'
const props=defineProps({context:{type:String,required:true},specs:{type:Array,required:true},values:{type:Object,required:true},title:{type:String,default:'运行参数'},rowEditor:Boolean,inlineTarget:String,extensions:{type:Object,default:()=>({})},overrides:{type:Object,default:()=>({})}})
const emit=defineEmits(['change','apply','update:overrides','pending'])
const opened=ref(false), filter=ref(''), query=ref(''), draft=ref({}), rows=ref([])
const view=ref('common'), scrollArea=ref(null)
const mode=ref('form'), jsonText=ref('')
const adding=ref(false), newScope=ref(''), newName=ref(''), newText=ref(''), addError=ref('')
const batch=ref(false), batchText=ref(''), nameInput=ref(null), valueInput=ref(null)
const checking=ref(false), checkError=ref('')
const pinKey=computed(()=>['parameter-pins',props.context,props.extensions.model?.modelKey||(['estimator','feature-selector'].includes(props.context)?props.title:'')].join('/'))
const pins=ref([])
function togglePin(id){
  pins.value=pins.value.includes(id)?pins.value.filter(key=>key!==id):[id,...pins.value]
  writeDraft(pinKey.value,pins.value)
}
let request
const clone=v=>v==null?v:JSON.parse(JSON.stringify(v))
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
const value=s=>props.values[s.key]===undefined?s.default:props.values[s.key]
const display=v=>v===undefined?'由底层决定':JSON.stringify(v)
const splitLabels={user_splits:'手工分箱',user_splits_x:'X 轴手工分箱',user_splits_y:'Y 轴手工分箱',user_splits_fixed:'固定手工切点或类别组'}
const frequencies=computed(()=>props.specs.find(item=>item.key==='freq')?.choices||[])
const splitHelp=`支持单、双引号。np.nan、None、null 表示缺失。类别中 '' 和 "" 表示空字符串，'"' 表示一个双引号，'""' 表示两个双引号，'np.nan' 是普通文本。`
function samplerOf(rows){
  const row=rows.find(r=>r.scope==='tuner'&&r.name==='sampler')
  try{return row?parseParameterValue(row.text,row.name):'random'}catch{return 'random'}
}
const sampler=computed(()=>samplerOf(rows.value))
function parameterEntries(values,activeRows){
  const entries=props.specs.map(spec=>({...spec,group:props.extensions[spec.formScope]?.label||parameterGroup(spec),id:spec.key}))
  const activeSampler=samplerOf(activeRows)
  for(const [scope,group] of Object.entries(props.extensions)){
    const params=availableParameters(group,values.method,activeSampler)
    for(const r of activeRows.filter(r=>r.scope===scope)){
      if(!Object.hasOwn(params,r.name))params[r.name]=acceptsParameter(group,params,r.name)
        ?{manual:true,description:'手动添加的参数，应用时由当前接口校验。'}
        :{unavailable:true,description:'当前配置不使用此参数，请删除覆盖值或切回原方法'}
    }
    for(const [key,spec] of Object.entries(params)){
      entries.push({label:splitLabels[key]||monotonicLabels[key],...spec,id:scope+'.'+key,group:group.label,key,scope})
    }
  }
  for(const r of activeRows){
    if(!Object.hasOwn(props.extensions,r.scope))entries.push({id:r.scope+'.'+r.name,key:r.name,scope:r.scope,group:r.scope,unavailable:true,description:'原任务参数已不适用，可删除后继续。'})
  }
  return orderParameters(entries,props.context)
}
const entries=computed(()=>parameterEntries(draft.value,rows.value))
const groups=computed(()=>Array.from(new Set(entries.value.map(s=>s.group))))
const common=computed(()=>entries.value.filter(s=>pins.value.includes(s.id)||(s.common&&(!s.when||s.when(draft.value)))))
const overridesById=computed(()=>new Map(rows.value.map(row=>[row.scope+'.'+row.name,row])))
const modified=computed(()=>entries.value.filter(s=>s.scope?overridesById.value.has(s.id):!same(draft.value[s.key],s.jsonValue?JSON.stringify(s.default):s.default)))
const views=computed(()=>[
  ...(common.value.length?[{id:'common',label:'常用参数',items:common.value}]:[]),
  {id:'all',label:'全部参数',items:entries.value},
  {id:'modified',label:'已调整',items:modified.value},
])
const visible=computed(()=>{
  const items=views.value.find(v=>v.id===view.value)?.items??entries.value
  return findParameters(filter.value?items.filter(s=>s.group===filter.value):items,query.value,pins.value)
})
watch([view,filter,query],()=>{if(scrollArea.value)scrollArea.value.scrollTop=0})
function selectView(id){view.value=id;filter.value='';query.value=''}
function search(value){query.value=value;if(value.trim())view.value='all'}
function selectGroup(value){filter.value=value;view.value='all'}
function defaultLabel(s){
  if(s.hint)return s.hint
  if(s.default===null&&!s.jsonValue)return emptyLabel(s)
  if(s.type==='json')return s.default
  if(s.key==='freq')return frequencies.value.find(c=>c.value===s.default)?.label||s.default
  if(s.choices&&Object.hasOwn(monotonicLabels,s.key))return optionLabel(s,s.default)
  if(typeof s.default==='boolean')return s.default?'开启':'关闭'
  if(!s.scope&&s.choices&&!Array.isArray(s.default))return s.choices.find(c=>c.value===s.default)?.label??display(s.default)
  return display(s.default)
}
const touched=new Set()
function touch(id){
  touched.delete(id)
  touched.add(id)
}
function updateDraft(s,value){
  touch(s.id)
  if(s.scope)setRow(rows.value,s.scope,s.key,value||undefined)
  else draft.value[s.key]=value
}
function setRow(list,scope,name,text){
  const index=list.findIndex(row=>row.scope===scope&&row.name===name)
  if(text===undefined){if(index!==-1)list.splice(index,1);return}
  if(index===-1)list.push({scope,name,text})
  else list[index].text=text
}
const sections=computed(()=>parameterSections(entries.value,props.extensions))
const section=computed(()=>sections.value.get(newScope.value))
const suggestion=computed(()=>section.value?.params.get(newName.value.trim()))
const schema=computed(()=>parameterSchema(props.specs,props.extensions,draft.value.method,sampler.value))
const scopeLabels=computed(()=>Array.from(sections.value,([key,s])=>({key,label:key.startsWith('$')?s.label:s.label+' · '+key})))
function suggest(text,done){
  const term=text.trim().toLowerCase()
  done(Array.from(section.value?.params||[],([value,s])=>({value,label:s.label,description:s.description}))
    .filter(item=>[item.value,item.label,item.description].join(' ').toLowerCase().includes(term)))
}
function clearAddition(){newName.value='';newText.value='';batchText.value='';addError.value=''}
function focusAddition(){nextTick(()=>{(batch.value?valueInput:nameInput).value?.focus()})}
function startAdding(multiple=false){
  const options=[...sections.value]
  const [prefix,parameter]=query.value.trim().split('.')
  const preferred=props.context==='third_party'?'feature_report':'model'
  newScope.value=(parameter&&sections.value.has(prefix)?prefix:null)||options.find(([,g])=>g.label===filter.value)?.[0]
    ||options.find(([,g])=>g.params.has(prefix))?.[0]||(sections.value.has(preferred)?preferred:null)
    ||options.find(([,g])=>g.custom)?.[0]||options[0][0]
  clearAddition();batch.value=multiple;adding.value=true
  const name=parameter||prefix
  if(/^[a-zA-Z]\w*$/.test(name))newName.value=name
  focusAddition()
}
function prefill(item){
  newName.value=item.value
  addError.value=''
  const s=suggestion.value
  if(!s){newText.value='';return}
  if(s.scope)newText.value=overridesById.value.get(s.id)?.text??(s.default==null?'':parameterText(s.default))
  else newText.value=s.jsonValue||s.type==='json'?draft.value[s.key]:parameterText(draft.value[s.key])
  nextTick(()=>valueInput.value?.focus())
}
function add(again=false){
  const name=newName.value.trim()
  try{
    if(snapshot.value.error)throw Error(snapshot.value.error)
    if(!batch.value&&!name)throw Error('请输入参数名')
    const literal=suggestion.value?.choices?.find(c=>c?.value===newText.value.trim())
    const patch=batch.value?parseParameterJson(batchText.value):{[name]:literal?literal.value:parseParameterValue(newText.value,name)}
    if(newScope.value.startsWith('$')&&Object.keys(patch||{}).some(k=>!section.value.params.has(k))){
      throw Error('当前分组仅配置任务字段。请切换到对应的底层用途后输入参数名。')
    }
    const result=mergeParameterPatch(newScope.value,patch,props.specs,props.extensions,snapshot.value)
    for(const key of Object.keys(patch))touch(section.value.params.get(key)?.id||newScope.value+'.'+key)
    loadForm(result.values,result.overrides)
    selectView('modified')
    if(again){clearAddition();focusAddition()}else adding.value=false
    return true
  }
  catch(e){addError.value=e instanceof SyntaxError?'请输入有效的 JSON 对象':e.message;return false}
}
const changed=computed(()=>props.specs.filter(s=>adjusted.value.has(s.key)))
const overrideCount=computed(()=>adjusted.value.size-changed.value.length)
function formSnapshot(source,list){
  try{
    const values={...source}
    for(const s of props.specs.filter(s=>s.jsonValue||s.type==='json')){
      let parsed
      try{parsed=parseParameterValue(values[s.key],s.label)}catch{throw Error(s.label+' 需要有效的 JSON 值')}
      if(s.jsonValue){
        validateFormValue(s,parsed)
        values[s.key]=parsed
      }else if(!parsed||typeof parsed!=='object'||Array.isArray(parsed))throw Error(s.label+' 需要 JSON 对象')
      else values[s.key]=normalizeBinningJson(values[s.key])
    }
    for(const s of props.specs)if(typeof s.default==='number'&&!s.jsonValue)validateFormValue(s,values[s.key])
    return {values,overrides:parseRows(list,props.extensions,values.method)}
  }catch(e){return {error:e.message}}
}
const snapshot=computed(()=>{
  if(mode.value!=='json')return formSnapshot(draft.value,rows.value)
  try{return readParameterDocument(jsonText.value,props.specs,props.extensions)}
  catch(e){return {error:e.message}}
})
function validate({values,overrides,error}){
  if(error)return error
  if(overrides.selector&&values.selector==='none')return '请先选择特征筛选方法'
  if(overrides.selector&&('regularization' in overrides.selector||'bin_params' in overrides.selector)&&values.selector==='null')return 'regularization 和 bin_params 用于 IV 筛选'
  if(overrides.score_transform&&values.scorecard===false)return '请先启用概率转评分'
  if(overrides.importance&&values.explain===false)return '请启用 SHAP 与变量交互，或删除模型解释图覆盖值'
  if(props.context==='model'){
    if(values.selector==='iv_batch'&&(values.cv||values.search||props.extensions.comparison))return '分批 IV 预筛仅用于单模型直接训练，请关闭交叉验证和调参，或改用折内 IV 筛选'
    if((overrides.tuner||overrides.sampler)&&!values.cv&&!values.search&&!props.extensions.comparison)return '配置调参或采样器参数时，请先启用交叉验证或超参数搜索'
  }
  if(values.min_n_bins>values.max_n_bins)return '最少分箱数不能超过最多分箱数'
  return ''
}
const validation=computed(()=>validate(snapshot.value))
function formValues(values){
  return Object.fromEntries(props.specs.map(s=>[s.key,s.jsonValue?JSON.stringify(values[s.key]):clone(values[s.key])]))
}
function loadForm(values,overrides){
  draft.value=formValues(values)
  rows.value=parameterRows(overrides)
}
function edit(){
  abortCheck()
  mode.value='form';checkError.value=''
  const stored=readDraft(pinKey.value)
  pins.value=Array.isArray(stored)?stored:[]
  touched.clear()
  if(inlineChanges.value.size){
    draft.value=clone(inlineDraft.value.values)
    rows.value=clone(inlineDraft.value.list)
    for(const id of inlineChanges.value.keys())touch(id)
  }else loadForm(applied.value.values,props.overrides)
  selectView(common.value.length?'common':'all');adding.value=false;opened.value=true
}
function switchMode(next){
  if(next===mode.value||adding.value||snapshot.value.error)return
  const {values,overrides}=snapshot.value
  if(next==='json'){
    lastDocument=adjustedValues(props.specs,{values,overrides})
    jsonText.value=JSON.stringify(parameterDocument(props.specs,values,overrides,props.extensions),null,2)
  }
  else {
    loadForm(values,overrides)
    selectView(modified.value.length?'modified':common.value.length?'common':'all')
  }
  mode.value=next
}
function resetVisible(){
  for(const s of visible.value){
    if(s.scope)setRow(rows.value,s.scope,s.key,undefined)
    else draft.value[s.key]=s.jsonValue?JSON.stringify(s.default):clone(s.default)
  }
}
// 仅记录顺序。生效的参数仍由父表单按样本版本保存，调整表不向任务配置附加私有字段。
const dataset=inject('fieldPickerDataset',ref(null))
const tableEnabled=computed(()=>!props.rowEditor||!!props.inlineTarget)
const orderKey=computed(()=>JSON.stringify(['parameter-order',dataset.value?.id,dataset.value?.revision||1,
  props.context,props.title,props.extensions.model?.modelKey,!!props.extensions.comparison]))
const savedOrder=ref([]),inlineChanges=ref(new Map())
const applied=computed(()=>({values:Object.fromEntries(props.specs.map(s=>[s.key,value(s)])),overrides:props.overrides}))
const adjusted=computed(()=>adjustedValues(props.specs,applied.value))
const tableRows=computed(()=>{
  if(!tableEnabled.value||!adjusted.value.size)return []
  const entries=parameterEntries(applied.value.values,parameterRows(props.overrides))
  const byId=new Map(entries.map(entry=>[entry.id,entry]))
  return adjustmentOrder(savedOrder.value,adjusted.value,adjusted.value).map(id=>byId.get(id)).filter(Boolean)
})
const inlineDraft=computed(()=>{
  const values=formValues(applied.value.values),list=parameterRows(props.overrides)
  for(const {spec,value} of inlineChanges.value.values()){
    if(spec.scope)setRow(list,spec.scope,spec.key,value)
    else values[spec.key]=value
  }
  return {values,list}
})
function inlineValue(s){
  if(inlineChanges.value.has(s.id))return inlineChanges.value.get(s.id).value
  return s.scope?parameterText(props.overrides[s.scope][s.key]):inlineDraft.value.values[s.key]
}
function abortCheck(){request?.abort();checking.value=false;checkError.value=''}
function discardChanges(){
  abortCheck()
  inlineChanges.value.clear()
}
watch(orderKey,key=>{
  discardChanges()
  const previous=readDraft(key)
  savedOrder.value=Array.isArray(previous)?previous:[]
  opened.value=false
},{immediate:true})
let lastDocument
watch([opened,snapshot],([visible,state])=>{
  abortCheck()
  if(!visible||mode.value!=='json'||state.error)return
  const next=adjustedValues(props.specs,state)
  for(const [id,value] of next)if(!same(lastDocument?.get(id),value))touch(id)
  lastDocument=next
},{flush:'sync'})
// 暂存值在校验通过后才写入父表单。期间不允许使用旧值直接提交任务。
watch(()=>inlineChanges.value.size>0,pending=>emit('pending',pending))
onBeforeUnmount(()=>{
  abortCheck()
  if(inlineChanges.value.size)emit('pending',false)
})
async function publish(state,ids){
  const {values,overrides}=clone(state)
  const body=parameterCheckRequest(props.context,props.specs,props.extensions,{values,overrides},props.values)
  if(body){
    const controller=request=new AbortController()
    checking.value=true;checkError.value=''
    try{
      await api('/parameters/validate',{method:'POST',body:JSON.stringify(body),signal:controller.signal})
    }catch(e){
      if(!controller.signal.aborted)checkError.value=e.message
      return
    }finally{if(!controller.signal.aborted)checking.value=false}
    if(controller.signal.aborted)return
  }
  if(tableEnabled.value){
    const next=adjustedValues(props.specs,{values,overrides})
    savedOrder.value=adjustmentOrder(savedOrder.value,adjusted.value,next,ids)
    writeDraft(orderKey.value,savedOrder.value)
  }
  if(!same(overrides,props.overrides))emit('update:overrides',overrides)
  emit('apply',values,overrides)
  if(!props.rowEditor)for(const s of props.specs)if(!same(value(s),values[s.key]))emit('change',s.key,values[s.key])
  inlineChanges.value.clear()
  opened.value=false
}
function setInline(s,value){
  abortCheck()
  inlineChanges.value.delete(s.id)
  inlineChanges.value.set(s.id,{spec:s,value})
}
function applyInline(){
  if(!inlineChanges.value.size||checking.value||opened.value)return
  const {values,list}=inlineDraft.value
  const proposed=formSnapshot(values,list)
  checkError.value=validate(proposed)
  if(checkError.value)return
  if(same(proposed,applied.value)){discardChanges();return}
  return publish(proposed,[...inlineChanges.value.keys()])
}
function reset(s){
  setInline(s,s.scope?undefined:s.jsonValue?JSON.stringify(s.default):clone(s.default))
  applyInline()
}
function apply(){
  if(checking.value||validation.value)return
  if(adding.value&&!add())return
  if(!validation.value)return publish(snapshot.value,[...touched])
}
watch(()=>props.specs.map(s=>s.key).join('|'),()=>{opened.value=false;discardChanges()})
</script>
<template>
  <el-button v-if="rowEditor" link type="primary" :aria-label="'配置'+title" @click="edit">配置参数</el-button>
  <div v-else class="config-summary"><div><strong>{{title}}</strong><small>可选</small><span :title="changed.map(s=>s.label).join('、')">{{changed.length?'已调整 '+changed.slice(0,2).map(s=>s.label).join('、')+(changed.length>2?' 等 '+changed.length+' 项':''):overrideCount?'':'使用默认参数'}}{{overrideCount?' 底层参数 '+overrideCount+' 项':''}}</span></div>
    <el-button plain :icon="Setting" @click="edit">配置{{title}}</el-button></div>
  <Teleport v-if="tableRows.length" defer :disabled="!inlineTarget" :to="inlineTarget||'body'">
    <section class="adjusted-parameters" :aria-label="'已调整的'+title">
      <TableFrame v-slot="{viewportStyle}">
        <div class="adjusted-scroll" :style="viewportStyle">
          <table class="params-table" :aria-label="title+'配置表'">
            <thead><tr><th>参数</th><th>作用说明</th><th>配置值</th><th>操作</th></tr></thead>
            <tbody>
              <tr v-for="s in tableRows" :key="s.id" :data-parameter="s.id" :class="{'pending-parameter':inlineChanges.has(s.id)}">
                <th scope="row"><strong>{{s.label||s.key}}</strong><code v-if="s.label&&s.label!==(s.apiName||s.key)">{{s.apiName||s.key}}</code><small>{{s.group}}</small></th>
                <td class="param-description"><span class="param-help-preview" :title="s.description">{{s.description||'当前接口未提供说明'}}</span></td>
                <td class="param-control">
                  <ParameterControl inline :s="s" :values="inlineDraft.values" :frequencies="frequencies"
                    :model-value="inlineValue(s)" @update:model-value="v=>setInline(s,v)" @commit="applyInline"/>
                </td>
                <td><el-button link type="primary" :aria-label="'重置 '+s.id" :title="'默认值 · '+defaultLabel(s)" @click="reset(s)">重置</el-button></td>
              </tr>
            </tbody>
          </table>
        </div>
      </TableFrame>
      <div v-if="inlineChanges.size&&!opened" class="adjusted-status">
        <span v-if="checkError" role="alert">{{checkError}}</span>
        <small v-else class="muted">{{checking?'正在校验参数…':'修改尚未生效，移开焦点后校验。'}}</small>
        <el-button link type="primary" @click="discardChanges">放弃修改</el-button>
      </div>
    </section>
  </Teleport>
  <el-dialog v-model="opened" :title="'配置'+title" class="parameter-dialog" width="min(1060px, 96vw)" align-center append-to-body destroy-on-close :close-on-click-modal="false">
    <div class="param-mode-row">
    <el-radio-group :model-value="mode" aria-label="参数编辑方式" class="parameter-mode" @update:model-value="switchMode">
      <el-radio-button value="form" :disabled="mode==='json'&&!!snapshot.error">表单</el-radio-button>
      <el-radio-button value="json" :disabled="mode==='form'&&(adding||!!snapshot.error)">JSON 编辑器</el-radio-button>
    </el-radio-group>
    <div v-if="mode==='form'&&sections.size" class="param-add-actions">
      <el-button :disabled="adding" @click="startAdding(true)">批量添加</el-button>
      <el-button :icon="Plus" type="primary" plain :disabled="adding" @click="startAdding(false)">添加自定义参数</el-button>
    </div>
    </div>
    <template v-if="mode==='form'">
    <div class="parameter-views" role="group" aria-label="参数范围">
      <button v-for="v in views" :key="v.id" type="button" :aria-pressed="v.id===view" @click="selectView(v.id)">{{v.label}} <span>{{v.items.length}}</span></button>
    </div>
    <div class="params-toolbar">
      <el-input :model-value="query" @update:model-value="search" :prefix-icon="Search" clearable placeholder="搜索中文、参数名或说明，支持多个关键词" aria-label="搜索参数"/>
      <el-select :model-value="filter" @update:model-value="selectGroup" placeholder="全部分组" aria-label="筛选参数分组" filterable clearable>
        <el-option label="全部分组" value=""/><el-option v-for="name in groups" :key="name" :value="name" :label="name"/>
      </el-select>
      <span v-if="query||filter" role="status">{{visible.length}} 项</span>
      <span v-else class="muted">点击星标，置顶到常用参数</span>
    </div>
    <div v-if="adding" class="custom-parameter">
      <el-select v-model="newScope" aria-label="自定义参数用途" filterable @change="addError=''">
        <el-option v-for="g in scopeLabels" :key="g.key" :label="g.label" :value="g.key"/>
      </el-select>
      <el-input v-if="batch" ref="valueInput" v-model="batchText" class="batch-input" type="textarea" :autosize="{minRows:2,maxRows:5}"
        aria-label="批量参数 JSON" placeholder='粘贴该用途的 JSON 对象，如 {"参数名": 0.5, "另一个参数": true}' @input="addError=''" @keydown.ctrl.enter.prevent="add()"/>
      <template v-else>
        <el-autocomplete ref="nameInput" v-model="newName" aria-label="自定义参数名" :fetch-suggestions="suggest" :debounce="60" :trigger-on-focus="false"
          placeholder="输入参数名或从建议中选择" clearable @input="addError=''" @select="prefill">
          <template #default="{item}">{{item.value}}<span v-if="item.label&&item.label!==item.value" class="muted"> · {{item.label}}</span></template>
        </el-autocomplete>
        <el-input ref="valueInput" v-model="newText" :type="isSplitParameter(newName)?'textarea':'text'" :autosize="{minRows:2,maxRows:6}" aria-label="自定义参数值"
          :placeholder="isSplitParameter(newName)?splitExample(newName):'值，如 false、0.5 或 auto'" @input="addError=''" @keyup.enter="!isSplitParameter(newName)&&add()"/>
      </template>
      <div class="param-add-actions">
        <el-button type="primary" @click="add()">{{batch?'合并参数':'添加'}}</el-button>
        <el-button v-if="!batch" @click="add(true)">添加并继续</el-button>
        <el-button link @click="adding=false">取消添加</el-button>
      </div>
      <small v-if="addError" role="alert">{{addError}}</small>
      <small v-else class="muted">{{batch?'仅更新填写的参数，其他设置保持不变。':section?.custom?'可直接输入目录外参数名。应用时校验当前接口是否支持。':'该分组使用任务字段，可输入名称或选择建议。'}}</small>
    </div>
    <div ref="scrollArea" class="params-scroll">
      <table class="params-table" :aria-label="title+'总表'">
        <thead><tr><th scope="col">参数</th><th scope="col">作用说明</th><th scope="col">配置值</th></tr></thead>
        <tbody><tr v-for="s in visible" :key="s.id" :class="{'param-changed':s.scope?overridesById.has(s.id):modified.includes(s)}">
          <th scope="row">
            <button v-if="!s.unavailable" type="button" class="param-pin" :aria-pressed="pins.includes(s.id)"
              :aria-label="(pins.includes(s.id)?'取消置顶 ':'置顶 ')+s.id" :title="pins.includes(s.id)?'取消置顶':'置顶到常用参数'" @click="togglePin(s.id)">
              <el-icon><StarFilled v-if="pins.includes(s.id)"/><Star v-else/></el-icon>
            </button>
            <strong>{{s.label||s.key}}</strong><code v-if="s.label&&s.label!==(s.apiName||s.key)">{{s.apiName||s.key}}</code>
            <small>{{s.group}}</small></th>
          <td class="param-description">
            <el-tooltip v-if="s.description?.length>90" placement="top" :show-after="180" popper-class="parameter-help-popper" :content="s.description">
              <span class="param-help-preview" tabindex="0">{{s.description}}</span>
            </el-tooltip>
            <template v-else>{{s.description||'当前接口未提供说明'}}</template>
          </td>
          <td class="param-control">
            <ParameterControl :s="s" :values="draft" :frequencies="frequencies"
              :model-value="s.scope?overridesById.get(s.id)?.text:draft[s.key]" @update:model-value="v=>updateDraft(s,v)"/>
          <small class="param-default">默认值 · {{defaultLabel(s)}}</small></td>
        </tr></tbody>
      </table>
      <div v-if="!visible.length" class="params-empty">{{view==='modified'?'暂无已调整的参数':'没有匹配的参数'}}
        <el-button v-if="query&&sections.size&&!adding" type="primary" link @click="startAdding(false)">手动添加</el-button>
      </div>
    </div>
    <small v-if="adding?isSplitParameter(newName):visible.some(s=>isSplitParameter(s.key)&&overridesById.has(s.id))" class="params-note muted">{{splitHelp}}</small>
    <small v-else-if="visible.some(s=>s.scope&&!s.choices)||adding" class="params-note muted">文本可直接输入，数组和对象使用 JSON。清空覆盖值可恢复默认值。</small>
    </template>
    <template v-else>
      <CodeEditor v-model="jsonText" :label="title+' JSON'" :schema="schema" :rows="15" resize="horizontal" binning-input/>
      <small v-if="extensions.binning||extensions.pair_binning" class="params-note muted">手工分箱{{splitHelp}}</small>
      <small class="params-note muted">支持“用途.参数名”和按用途嵌套的 JSON 对象。删除参数可恢复默认值。</small>
    </template>
    <el-alert v-if="validation||checkError" :title="validation||checkError" type="error" :closable="false"/>
    <template #footer><div class="parameter-footer"><el-button v-if="mode==='form'" link :disabled="!visible.length" @click="resetVisible">恢复当前列表默认值</el-button><span/><el-button @click="opened=false">取消</el-button><el-button type="primary" :loading="checking" :disabled="!!validation" @click="apply">应用配置</el-button></div></template>
    <WindowResizeHandle/>
  </el-dialog>
</template>

<style scoped>
.param-mode-row,.param-add-actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.param-mode-row{justify-content:space-between;margin-bottom:8px}
.param-add-actions .el-button{margin:0}
.parameter-views{display:flex;gap:18px;border-bottom:1px solid var(--border);margin-bottom:8px}
.parameter-views button{display:inline-flex;gap:6px;align-items:baseline;border:0;border-bottom:2px solid transparent;background:transparent;padding:4px 2px 9px;color:var(--muted);font:inherit;font-weight:600;cursor:pointer}
.parameter-views button[aria-pressed=true]{color:var(--accent-text);border-bottom-color:currentColor}
.parameter-views button span{font-size:12px;font-variant-numeric:tabular-nums}
.params-toolbar,.custom-parameter{display:flex;align-items:center;gap:8px}
.params-toolbar{margin-bottom:8px;flex-wrap:wrap}
.params-toolbar>.el-input{width:min(355px,100%)}.params-toolbar>.el-select{width:180px}
.params-toolbar>span{margin-left:auto;color:var(--muted);font-size:12px}
.custom-parameter{flex-wrap:wrap;margin-bottom:12px;background:var(--soft);padding:12px;border:1px solid var(--line-soft);border-radius:var(--radius)}
.custom-parameter>.el-select,.custom-parameter>.el-input,.custom-parameter>.el-autocomplete,.custom-parameter>.el-textarea{flex:1;min-width:150px}
.custom-parameter>.el-select{flex-basis:80px}
.custom-parameter>.batch-input{flex:2 1 280px}
.custom-parameter small{width:100%}.custom-parameter [role=alert]{color:var(--el-color-danger)}
.param-pin{display:inline-grid;place-items:center;border:0;background:none;color:var(--muted);font-size:16px;padding:4px;position:absolute;left:5px;top:calc(50% - 12px)}
.param-pin:hover,.param-pin[aria-pressed=true]{color:var(--accent-text)}
.param-changed th{box-shadow:inset 3px 0 var(--el-color-primary)}
.params-table tbody th{position:relative;padding-left:35px}
.params-scroll{height:100%;resize:vertical;scrollbar-gutter:stable;overflow:auto;min-height:min(110px,20dvh);border:1px solid var(--border);border-radius:var(--radius)}
.params-table{width:100%;border-collapse:separate;border-spacing:0;table-layout:fixed;text-align:left;font-size:13px}
.params-table th,.params-table td{padding:6px 12px;overflow-wrap:anywhere;border-bottom:1px solid var(--line-soft);vertical-align:middle}
.params-table tbody tr:last-child>:is(th,td){border-bottom:0}
.params-table thead th{position:sticky;top:0;z-index:2;background:var(--table-head);color:var(--muted);font-size:12px}
.params-table thead th:first-child{width:25%}.params-table thead th:nth-child(2){width:39%}
.params-table tbody th{font-weight:400}.params-table th>strong,.param-default{display:block}
.params-table th>code{margin-right:8px}
.params-table th>code,.params-table small{color:var(--muted);font-size:var(--font-caption);line-height:1.5}
.param-description{line-height:1.6}.param-default{margin-top:3px}
.adjusted-parameters{min-width:0;grid-column:1/-1;margin-top:12px}
.adjusted-scroll{max-height:308px;overflow:auto;border-block:2px solid var(--table-rule)}
.adjusted-scroll .params-table{min-width:740px}
.adjusted-scroll .params-table thead th{background:var(--table-head);color:var(--text);height:var(--table-header-height)}
.adjusted-scroll .params-table th:first-child{width:23%;padding-left:12px}
.adjusted-scroll .params-table th:nth-child(2){width:32%}
.adjusted-scroll .params-table tr>:last-child{width:76px;text-align:center}
.adjusted-scroll .params-table tbody tr:nth-child(even){background:var(--table-stripe)}
.adjusted-scroll .params-table tbody tr:hover{background:var(--table-hover)}
.pending-parameter th{box-shadow:inset 3px 0 var(--accent-text)}
.adjusted-status{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:6px}
.adjusted-status [role=alert]{color:var(--danger);font-size:var(--font-caption);overflow-wrap:anywhere}
.param-help-preview{display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;cursor:help}
.params-note{margin-top:6px}.params-empty{padding:14px;text-align:center;color:var(--muted)}
.parameter-footer{width:100%}
@media(max-width:680px){
  .custom-parameter>.el-select,.custom-parameter>.el-autocomplete,.custom-parameter>.el-input{flex-basis:100%}
  .params-toolbar>span{display:none}
  .parameter-footer{flex-wrap:wrap;justify-content:flex-end}
  .parameter-views{gap:12px}.params-toolbar>.el-input,.params-toolbar>.el-select{width:auto;flex:1 1 125px}
  .adjusted-scroll .params-table{min-width:0}.adjusted-scroll .params-table tr>:last-child{width:100%;text-align:right}.adjusted-scroll .params-table th:first-child{width:100%;padding-left:0}
  .params-table,.params-table tbody{display:block}.params-table thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
  .params-table tbody tr{display:grid;gap:5px;padding:10px 12px;border-bottom:1px solid var(--border)}
  .params-table tbody th,.params-table tbody td{display:block;border:0;padding:0}.params-table tbody th>:is(strong,code,small){display:inline;margin-right:7px}
  .params-table tbody th{padding-left:30px}.param-pin{left:3px}
  .param-help-preview{display:block}
}
</style>

<style>
.parameter-dialog.el-dialog{height:min(820px,92dvh)}
.parameter-dialog>.el-dialog__header{margin-bottom:8px;padding-bottom:8px}
.parameter-dialog>.el-dialog__body{display:flex;flex-direction:column;min-height:0;overflow:auto}
.parameter-dialog>.el-dialog__body>:not(.params-scroll,.code-editor){flex:none}
.parameter-dialog>.el-dialog__body>.code-editor{flex:1;min-height:120px;display:flex;flex-direction:column}
.parameter-dialog>.el-dialog__body>.code-editor>.code-editor-surface{flex:1;min-height:0}
.parameter-dialog>.el-dialog__footer{padding-top:10px;margin-top:10px}
.parameter-help-popper{max-width:min(520px,90vw);white-space:pre-line;line-height:1.55}
</style>
