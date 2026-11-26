<script setup>
import {computed,nextTick,onMounted,provide,ref,shallowRef,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {Close,CopyDocument,Plus,Delete} from '@element-plus/icons-vue'
import FlowPalette from './FlowPalette.vue'
import FlowResizablePanel from './FlowResizablePanel.vue'
import HeightResizeHandle from './HeightResizeHandle.vue'
import {api,download} from '../api'
import {readDraft,writeDraft} from '../form-drafts'
import {windowMessageBox} from '../window-message-box'
import {exampleSource,templateGraph,nodeParams,clone,normalizeCanvas} from '../flow-graph'
import {dictionaryCode} from '../flow-target-code'
import {flowDatasetForNode,inputFieldRequests} from '../flow-schema'
import {categoryName,categoryStyle} from '../flow-categories'
import FlowSourceImport from './FlowSourceImport.vue'
import FlowImplementation from './FlowImplementation.vue'
import CodeEditor from './CodeEditor.vue'
import FlowCanvas from './FlowCanvas.vue'
import FlowToolbar from './FlowToolbar.vue'
import FlowOperatorGuide from './FlowOperatorGuide.vue'
import FlowInspector from './FlowInspector.vue'
import TaskDetail from './TaskDetail.vue'
const props=defineProps({datasets:Array,models:Object,jobs:Array,stopping:Array,restoreId:String})
const emit=defineEmits(['created','stop','open'])
const workspaceArea=ref(null)
const heightKey='flow-workspace-height',savedHeight=readDraft(heightKey)
const workspaceHeight=ref(Number.isFinite(savedHeight)&&savedHeight>0?savedHeight:null)
const paletteDrafts=new Map(),preview=ref(null)
function editProperties(id){preview.value=null;selected.value=id}
function closeProperties(){editProperties('')}
const catalog=shallowRef(null), dataset=shallowRef(null),graph=shallowRef(null), board=ref(),selected=ref(''),mode=ref('graph'),query=ref('')
const error=ref(''),validation=ref(''),code=ref(''),checking=ref(false),submitting=ref(false),jobId=ref(''),retry=ref(0)
const scriptDraft=ref(null),scriptOpened=ref(false),frameFields=shallowRef({})
const scriptText=computed({
  get:()=>scriptDraft.value??code.value,
  set:value=>{scriptDraft.value=value===code.value?null:value}
})
watch(mode,value=>{if(value==='code')scriptOpened.value=true})
const scriptPlaceholder=computed(()=>validation.value||(rulesOnly.value?'将标签定义连接到业务节点后可预览代码':!graph.value?.nodes.length?'请添加流程节点':executionSource.value?'正在生成代码…':'接入上游数据后可预览执行代码'))
const pythonContext=computed(()=>({fields:dataset.value?.columns||snapshots.value.get(executionSource.value?.id+'/'+executionSource.value?.revision)?.columns||[],frames:frameFields.value}))
provide('fieldPickerDataset',dataset)
const node=computed(()=>preview.value||graph.value?.nodes.find(n=>n.id===selected.value))
// 字典校验跟随画布节点，关闭属性窗后仍可更新下游的标签和字段提示。
const dictionaryInfo=shallowRef(new Map())
provide('flowDictionaryInfo',dictionaryInfo)
const dictionaryInputs=computed(()=>{
  const list=[...(graph.value?.nodes||[]),...(preview.value?[preview.value]:[])]
  return JSON.stringify(list.filter(n=>['label_definition','define_labels'].includes(n.op)&&
    (n.params.label_mode==='python'||n===node.value&&(n.params.label_mode==='dict'||n.params.target&&typeof n.params.target==='object')))
    .map(n=>[n.id,dictionaryCode(n.params)]))
})
watch(dictionaryInputs,(text,_,cleanup)=>{
  const entries=JSON.parse(text),ctl=new AbortController()
  const cache=new Map(entries.map(([,code])=>[code,dictionaryInfo.value.get(code)]))
  dictionaryInfo.value=cache
  const timer=setTimeout(async()=>{
    for(const code of cache.keys()){
      let info=cache.get(code)
      if(!info||info.error){
        try{info=await api('/flow/label-dictionary',{method:'POST',body:JSON.stringify({code}),signal:ctl.signal})}
        catch(e){if(ctl.signal.aborted)return;info={error:e.message}}
        if(ctl.signal.aborted)return
        cache.set(code,info)
        dictionaryInfo.value=new Map(cache)
      }
      if(info.error)continue
      for(const [id,source] of entries){
        if(source!==code)continue
        const draft=preview.value?.id===id, item=draft?preview.value:graph.value.nodes.find(n=>n.id===id)
        const p=item?.params
        if(p?.label_mode!=='python'||p.target_code!==source)continue
        if(JSON.stringify(info.names)===JSON.stringify(p.target_order)&&
           JSON.stringify(info.sources)===JSON.stringify(p.inferred_sources)&&info.opaque===p.opaque_sources)continue
        const primary=Math.max(0,info.names.indexOf(p.target_order?.[p.primary_index||0]))
        const params={...p,target_order:info.names,primary_index:p.target_order?.length?primary:Math.min(p.primary_index||0,info.names.length-1),
          inferred_sources:info.sources,opaque_sources:info.opaque}
        if(draft)preview.value.params=params
        else board.value?.update(id,params)
      }
    }
  },180)
  cleanup(()=>{clearTimeout(timer);ctl.abort()})
})
const legendCategories=computed(()=>[...new Set(Object.values(catalog.value||{}).map(categoryName))])
const isSource=n=>catalog.value?.[n.op]?.data_source
const snapshots=ref(new Map())
const sourceNames=computed(()=>Object.fromEntries([...snapshots.value].map(([key,d])=>[key,d.name])))
const snapshotKey=p=>p.dataset_id+'/'+p.revision
const sourceBindings=computed(()=>JSON.stringify((graph.value?.nodes||[]).filter(n=>(isSource(n)||n.op==='custom_source')&&n.params.dataset_id).map(n=>[n.params.dataset_id,n.params.revision])))
watch(sourceBindings,async(text,_,cleanup)=>{
  const ctl=new AbortController();cleanup(()=>ctl.abort())
  for(const [id,rev] of JSON.parse(text)){
    const key=id+'/'+rev
    if(snapshots.value.has(key))continue
    try{const d=await api('/datasets/'+encodeURIComponent(id)+'?revision='+rev,{signal:ctl.signal});if(!ctl.signal.aborted)snapshots.value.set(key,d)}
    catch(e){if(!ctl.signal.aborted)error.value=e.message}
  }
})
function bindSource(id,d,acquisition={}){
  const dialog=node.value
  if(dialog?.id!==id)return
  if(preview.value?.id===dialog.id){
    preview.value.params={dataset_id:d.id,revision:d.revision||1,acquisition}
    snapshots.value.set(snapshotKey(preview.value.params),d)
    emit('created')
    return
  }
  const source=graph.value?.nodes.find(n=>n.id===dialog.id&&n.op===dialog.op)
  if(!source||!board.value)return
  const params={dataset_id:d.id,revision:d.revision||1,acquisition}
  snapshots.value.set(snapshotKey(params),d)
  board.value.update(source.id,params)
  board.value.select(source.id);selected.value=source.id
  emit('created')
}
const lastJob=computed(()=>props.jobs.find(j=>j.id===jobId.value))
const customKey='flow-custom-library'
const customLibrary=ref(readDraft(customKey)||[])
const selectedCanvasId=ref('')
const activePaletteKey=computed(()=>{
  if(preview.value)return preview.value.key
  const current=graph.value?.nodes.find(n=>n.id===selectedCanvasId.value)
  if(!current)return ''
  const preset=current.title && customLibrary.value.find(item=>item.op===current.op && item.label===current.title)
  return preset?.id || current.op
})
function selectCanvasNode(id){
  selectedCanvasId.value=id
  if(id!==selected.value)selected.value=''
}
function storeCustom(items){
  writeDraft(customKey,items)
  if(JSON.stringify(readDraft(customKey))!==JSON.stringify(items)){ElMessage.error('浏览器未能保存自定义算子');return}
  customLibrary.value=items
  return true
}
async function saveCustom(){
  const current=node.value
  if(!catalog.value[current?.op]?.custom)return
  const params=clone(current.params)
  try{
    const {value}=await windowMessageBox.prompt('保存在此浏览器中，可在其他画布复用。相同名称会更新模板。','保存自定义算子',{
      inputValue:current.title||'',inputValidator:v=>!!v?.trim()&&v.trim().length<=80||'请输入 1 至 80 个字符',confirmButtonText:'保存',cancelButtonText:'取消'})
    const label=value.trim(),items=readDraft(customKey)||[],prior=items.find(s=>s.op===current.op&&s.label===label)
    const saved=storeCustom([...items.filter(s=>s!==prior),{id:prior?.id||crypto.randomUUID(),label,op:current.op,params}])
    if(saved)ElMessage.success('已保存到「自定义算子」')
  }catch{/* 用户取消保存。 */}
}
async function forgetCustom(id){
  try{await windowMessageBox.confirm('从可复用算子中移除这个模板？已添加到画布的节点仍保留。','移除模板',{confirmButtonText:'移除',cancelButtonText:'取消'})}catch{return}
  storeCustom((readDraft(customKey)||[]).filter(s=>s.id!==id))
}
const groups=computed(()=>{
  const out={}
  const search=query.value.trim().toLowerCase()
  for(const [op,s] of Object.entries(catalog.value||{})){
    if(!s.legacy && [s.label,op,s.group,s.subgroup,s.class_name,s.custom?'自定义算子':''].join(' ').toLowerCase().includes(search))
      (out[s.group]??=[]).push({op,...s})
  }
  for(const item of customLibrary.value){
    const spec=catalog.value?.[item.op]
    if(spec?.custom&&(item.label+' 自定义算子 '+spec.group+' '+spec.label).toLowerCase().includes(query.value.trim().toLowerCase()))
      (out[spec.group]??=[]).push({op:item.op,label:item.label,presetId:item.id,custom:true})
  }
  return out
})
const canvasKey='flow-workbench/v2'
const hintSelection=ref(null)
const legacyBinding=ref(null)
const file=shallowRef(null),baseline=ref(null),canvasGeneration=ref(0)
const saving=ref(false),opening=ref(false),listOpen=ref(false),listing=ref(false),library=ref([]),libraryError=ref('')
let listRequest=0
const newFileId=()=>crypto.randomUUID().replaceAll('-','')
let untitledId=newFileId()
const fileContent=computed(()=>({
  graph:graph.value,hint:hintSelection.value,legacy_binding:legacyBinding.value,job_id:jobId.value,script_draft:scriptDraft.value
}))
const signature=computed(()=>JSON.stringify(fileContent.value))
const dirty=computed(()=>graph.value && (baseline.value===null
  ? !!(file.value||graph.value.nodes.length||graph.value.edges.length||graph.value.groups?.length||hintSelection.value||jobId.value||scriptDraft.value!==null)
  : signature.value!==baseline.value))
let hintRequest=0
async function selectHint(id,revision,restoring=false){
  const request=++hintRequest
  if(!id){hintSelection.value=null;dataset.value=null;return}
  revision=revision||props.datasets.find(item=>item.id===id)?.revision||1
  hintSelection.value={id,revision}
  try{
    const d=await api('/datasets/'+encodeURIComponent(id)+(revision?'?revision='+revision:''))
    if(request!==hintRequest)return
    dataset.value=d
    hintSelection.value={id:d.id,revision:d.revision}
    snapshots.value.set(d.id+'/'+d.revision,d)
  }catch(e){
    if(request!==hintRequest)return
    if(!restoring)hintSelection.value=dataset.value?{id:dataset.value.id,revision:dataset.value.revision}:null
    error.value=e.message
  }
}
function previousCanvas(){
  const saved=readDraft(canvasKey)
  if(saved)return saved
  const last=readDraft('flow-last-dataset')
  const key=last?.id?'flow-canvas/v1/'+last.id+'/'+(last.revision||1):'flow-canvas/unbound/v1'
  const draft=readDraft(key)
  return draft?{...draft,hint:last?.id?last:null,legacyBinding:last?.id?last:null}:{}
}
async function init(){
  try{
    catalog.value=await api('/flow/operators')
    let saved=previousCanvas()
    if(props.restoreId){
      const job=await api('/jobs/'+encodeURIComponent(props.restoreId))
      if(job.kind!=='flow')throw Error('请选择流程画布任务')
      saved={graph:job.config.flow_graph,jobId:job.id,hint:saved.hint,legacyBinding:{id:job.dataset_id,revision:job.dataset_revision}}
    }
    await showCanvas(saved)
  }catch(e){error.value=e.message}
}
onMounted(init)
async function showCanvas(saved={}){
  const next=normalizeCanvas(saved.graph||{version:2,direction:'LR',nodes:[],edges:[],groups:[]},catalog.value)
  closeProperties();selectedCanvasId.value='';paletteDrafts.clear()
  mode.value='graph';error.value='';scriptOpened.value=false;scriptDraft.value=saved.scriptDraft??null
  legacyBinding.value=saved.legacyBinding||null
  jobId.value=saved.jobId||''
  dataset.value=null
  selectHint(saved.hint?.id,saved.hint?.revision,true)
  file.value=saved.file||null
  untitledId=newFileId()
  canvasGeneration.value++
  code.value=''
  graph.value=next
  retry.value++
  baseline.value=null
  await nextTick()
  syncCanvas()
  if(!saved.graph||(file.value&&!saved.dirty))baseline.value=signature.value
}
function syncCanvas(){
  if(board.value)changed(board.value.snapshot())
}
function useCanvasRoute(){
  if(location.hash.startsWith('#flow/'))history.replaceState(history.state,'',location.pathname+location.search+'#flow')
}
async function saveCanvas(copy=false){
  if(saving.value||!graph.value)return false
  saving.value=true
  try{
    const prior=copy?null:file.value
    let name=prior?.name
    if(!name){
      const result=await windowMessageBox.prompt('流程将保存在当前平台工作空间。','保存流程',{
        inputPlaceholder:'输入流程名称',inputValue:copy?file.value.name+' 副本':'',
        inputValidator:v=>!!v?.trim()&&v.trim().length<=80||'请输入 1 至 80 个字符',
        confirmButtonText:'保存',cancelButtonText:'取消'})
      name=result.value.trim()
    }
    syncCanvas()
    const content=fileContent.value, savedSignature=signature.value
    const id=prior?.id||(copy?newFileId():untitledId)
    file.value=await api('/flows/'+id,{method:'PUT',body:JSON.stringify({...content,name,expected_revision:prior?.revision||0})})
    baseline.value=savedSignature
    useCanvasRoute()
    ElMessage.success('已保存「'+name+'」')
    return true
  }catch(e){
    if(e instanceof Error)ElMessage.error(e.message)
    return false
  }finally{saving.value=false}
}
async function canSwitch(){
  syncCanvas()
  if(!dirty.value)return true
  try{
    await windowMessageBox.confirm('当前画布有未保存的更改。是否保存后继续？','切换流程',{
      confirmButtonText:'保存并继续',cancelButtonText:'放弃更改',distinguishCancelAndClose:true,closeOnClickModal:false})
    return await saveCanvas()&&!dirty.value
  }catch(action){return action==='cancel'}
}
async function newCanvas(){
  if(await canSwitch()){await showCanvas();useCanvasRoute()}
}
async function listFlows(){
  const seq=++listRequest
  listOpen.value=true;listing.value=true;libraryError.value=''
  try{
    const items=await api('/flows')
    if(seq===listRequest)library.value=items
  }catch(e){if(seq===listRequest)libraryError.value=e.message}
  finally{if(seq===listRequest)listing.value=false}
}
async function openCanvas(id){
  if(opening.value)return
  opening.value=true;libraryError.value=''
  try{
    if(!await canSwitch())return
    const saved=await api('/flows/'+id)
    if(!listOpen.value)return
    await showCanvas({graph:saved.graph,hint:saved.hint,legacyBinding:saved.legacy_binding,jobId:saved.job_id,scriptDraft:saved.script_draft,
      file:{id:saved.id,name:saved.name,revision:saved.revision}})
    listOpen.value=false
    useCanvasRoute()
  }catch(e){libraryError.value=e.message}
  finally{opening.value=false}
}
function changed(g){
  if(JSON.stringify(g)===JSON.stringify(graph.value))return
  graph.value=g
  if(!g.nodes.some(n=>n.id===selected.value))selected.value=''
}
watch([graph,jobId,hintSelection,file,dirty,scriptDraft],()=>{
  if(graph.value)writeDraft(canvasKey,{graph:graph.value,jobId:jobId.value,hint:hintSelection.value,legacyBinding:legacyBinding.value,file:file.value,dirty:dirty.value,scriptDraft:scriptDraft.value})
},{flush:'post'})
function executableGraph(g){
  if(!g)return g
  const used=new Set(g.edges.flatMap(e=>[e.source,e.target]))
  return [g.nodes.filter(n=>n.op!=='label_definition'||used.has(n.id)).map(({id,op,params})=>({id,op,params})),
    g.edges.map(e=>[e.source,e.source_port||'out',e.target,e.target_port||'in'])]
}
const executionSource=computed(()=>{
  const nodes=graph.value?.nodes||[]
  if(graph.value?.version!==2&&nodes.some(n=>(n.op==='custom_source'&&!n.params.dataset_id||n.op==='read_source'&&!graph.value.edges.some(e=>e.target===n.id)))&&legacyBinding.value)
    return legacyBinding.value
  const source=nodes.find(n=>(isSource(n)||n.op==='custom_source')&&n.params.dataset_id)
  return source?{id:source.params.dataset_id,revision:source.params.revision||1}:null
})
const specKey=computed(()=>JSON.stringify([executionSource.value,executableGraph(graph.value)]))
const rulesOnly=computed(()=>graph.value?.nodes.length>0&&graph.value.nodes.every(n=>n.op==='label_definition'))
const draftChanged=computed(()=>lastJob.value && JSON.stringify(executableGraph(normalizeCanvas(lastJob.value.config.flow_graph,catalog.value)))!==JSON.stringify(executableGraph(graph.value)))
function body(){
  return {dataset_id:executionSource.value.id,dataset_revision:executionSource.value.revision,flow_graph:graph.value}
}
const fieldCache=ref(new Map())
const fieldRequests=computed(()=>JSON.stringify(inputFieldRequests(node.value,graph.value,catalog.value)))
const portColumns=computed(()=>{
  const result=new Map()
  for(const request of JSON.parse(fieldRequests.value)){
    const cached=fieldCache.value.get(JSON.stringify(request))
    if(cached)result.set(JSON.stringify([request.source,request.source_port]),cached)
  }
  return result
})
watch(fieldRequests,(serialized,_,cleanup)=>{
  const controller=new AbortController()
  const timer=setTimeout(async()=>{
    for(const request of JSON.parse(serialized)){
      const key=JSON.stringify(request)
      if(controller.signal.aborted)return
      if(fieldCache.value.has(key))continue
      try{
        const data=await api('/flow/fields',{method:'POST',body:key,signal:controller.signal})
        if(controller.signal.aborted)return
        if(fieldCache.value.size>=8)fieldCache.value.delete(fieldCache.value.keys().next().value)
        fieldCache.value.set(key,data.columns)
      }catch{/* 配置未完成时沿用端口声明的字段，流程校验显示具体错误。 */}
    }
  },180)
  cleanup(()=>{clearTimeout(timer);controller.abort()})
})
function datasetForNode(n,forOutput=false,port='out'){
  return flowDatasetForNode(n,{graph:graph.value,catalog:catalog.value,hint:dataset.value,snapshots:snapshots.value,legacyBinding:legacyBinding.value,portColumns:portColumns.value},forOutput,port)
}
const nodeDataset=computed(()=>datasetForNode(node.value))
function addNext(id,op,port,slot){
  const source=graph.value.nodes.find(n=>n.id===id)
  board.value.addNext(id,op,nodeParams(op,catalog.value,datasetForNode(source,true,port)||dataset.value||{}),port,slot)
}
watch([specKey,retry],(_,__,cleanup)=>{
  if(!graph.value)return
  frameFields.value={}
  if(!graph.value.nodes.length||rulesOnly.value){
    checking.value=false;code.value='';validation.value='';return
  }
  if(!executionSource.value){
    checking.value=false;code.value='';validation.value=''
    return
  }
  const ctl=new AbortController();checking.value=true;validation.value=''
  const timer=setTimeout(async()=>{
    try{
      const out=await api('/flow/preview',{method:'POST',body:JSON.stringify(body()),signal:ctl.signal})
      if(!ctl.signal.aborted){code.value=out.code;frameFields.value=out.frame_fields||{};validation.value=out.error||''}
    }catch(e){if(!ctl.signal.aborted){validation.value=e.message;code.value=''}}
    finally{if(!ctl.signal.aborted)checking.value=false}
  },180)
  cleanup(()=>{clearTimeout(timer);ctl.abort()})
},{flush:'sync'})
function paletteTemplate(op,presetId){
  const key=presetId||op
  const preset=customLibrary.value.find(s=>s.id===presetId&&s.op===op)
  return paletteDrafts.get(key)||{id:'preview:'+key,key,op,title:preset?.label,params:preset?clone(preset.params):nodeParams(op,catalog.value,dataset.value||{})}
}
function previewOperator(op,presetId){
  mode.value='graph'
  const draft=paletteTemplate(op,presetId)
  paletteDrafts.set(draft.key,draft)
  selected.value='';preview.value=draft
}
function add(op,event,presetId){
  const draft=paletteTemplate(op,presetId),params=clone(draft.params)
  const g=graph.value
  const fields=catalog.value[op].data_source&&!g.nodes.some(isSource)&&g.nodes.find(n=>n.op==='read_source'&&!g.edges.some(e=>e.target===n.id))
  mode.value='graph';nextTick(()=>{
    if(!board.value)return
    const id=board.value.add(op,params,event,draft.title,draft.rule_inputs)
    if(fields)board.value.inputs(fields.id,[JSON.stringify([id,'out'])])
  })
}
const loadingExample=ref(false)
async function example(kind){
  if(loadingExample.value)return
  loadingExample.value=true
  try{
    syncCanvas()
    if(graph.value.nodes.length)try{
      await windowMessageBox.confirm('按当前数据分支的节点配置生成示例，并替换画布？可通过撤销恢复。','载入流程示例',{confirmButtonText:'载入',cancelButtonText:'取消'})
    }catch{return}
    const current=graph.value,selectedId=selectedCanvasId.value
    const source=exampleSource(current,catalog.value,selectedId)
    let hints=dataset.value
    if(source?.params.dataset_id){
      const revision=source.params.revision||1,key=source.params.dataset_id+'/'+revision
      hints=snapshots.value.get(key)||await api('/datasets/'+encodeURIComponent(source.params.dataset_id)+'?revision='+revision)
      snapshots.value.set(key,hints)
    }
    if(graph.value!==current)return
    const columnsFor=(id,port)=>{
      const n=current.nodes.find(n=>n.id===id)
      return n?datasetForNode(n,true,port)?.columns:undefined
    }
    const next=templateGraph(kind,catalog.value,hints||{},source,current.direction,{current,selectedId,columnsFor})
    mode.value='graph';await nextTick();board.value.render(next,false);changed(next);closeProperties()
  }catch(e){ElMessage.error(e.message)}
  finally{loadingExample.value=false}
}
async function run(){
  if(!code.value||validation.value||checking.value||submitting.value)return
  submitting.value=true;error.value=''
  try{const job=await api('/jobs',{method:'POST',body:JSON.stringify({...body(),kind:'flow'})});jobId.value=job.id;emit('created',job);ElMessage.success('流程已提交')}
  catch(e){error.value=e.message}finally{submitting.value=false}
}
async function restoreGenerated(){
  try{await windowMessageBox.confirm('用当前画布生成的代码替换手动编辑的脚本？','恢复生成代码',{confirmButtonText:'恢复',cancelButtonText:'取消'})}catch{return}
  scriptDraft.value=null
}
async function copy(){try{await navigator.clipboard.writeText(scriptText.value);ElMessage.success('已复制 Python 代码')}catch{ElMessage.error('请从代码视图中复制')}}
</script>
<template>
  <section class="panel flow-panel" :style="{'--flow-workspace-height':workspaceHeight==null?undefined:workspaceHeight+'px'}">
    <header class="flow-filebar">
      <div class="flow-file-info">
        <h2>流程画布</h2>
        <span class="flow-filename" :title="file?.name||'未命名流程'">{{file?.name||'未命名流程'}}</span>
        <small v-if="dirty||file" class="muted">{{dirty?'未保存':'已保存'}}</small>
      </div>
      <el-radio-group v-model="mode" class="flow-view-switch" size="small" aria-label="画布视图" :disabled="!graph">
        <el-radio-button value="graph">可视化</el-radio-button><el-radio-button value="code">Python 代码</el-radio-button>
      </el-radio-group>
      <div class="flow-file-actions">
        <el-select :model-value="hintSelection?.id" :disabled="!catalog" aria-label="字段提示数据集" title="未连接数据时使用此数据集的字段提示" clearable filterable placeholder="字段提示数据集（可选）" @change="id=>selectHint(id)">
          <el-option v-for="d in datasets" :key="d.id" :value="d.id" :label="d.name+' · v'+(d.revision||1)"/>
        </el-select>
        <el-dropdown v-if="graph" :disabled="loadingExample" trigger="click" @command="example"><el-button :loading="loadingExample">载入示例 ▾</el-button><template #dropdown><el-dropdown-menu><el-dropdown-item command="datasets">数据拆分与合并</el-dropdown-item><el-dropdown-item command="selection">特征筛选与建模</el-dropdown-item><el-dropdown-item command="model">模型评估流程</el-dropdown-item><el-dropdown-item command="rules">规则策略流程</el-dropdown-item></el-dropdown-menu></template></el-dropdown>
        <el-button :disabled="!graph||saving||opening||submitting" @click="newCanvas">新建</el-button>
        <el-button :disabled="!graph||saving||opening||submitting" @click="listFlows">打开</el-button>
        <el-button type="primary" plain :disabled="!graph||opening||submitting" :loading="saving" @click="saveCanvas()">保存</el-button>
        <el-button v-if="file" :disabled="saving||opening||submitting" @click="saveCanvas(true)">另存为</el-button>
        <el-button v-if="graph" type="primary" :disabled="checking||!code||!!validation" :loading="submitting" @click="run">运行流程</el-button>
      </div>
    </header>
    <el-alert v-if="error" :title="error" type="error" closable @close="error=''"/>
    <div v-if="!graph&&!error" class="flow-empty muted">正在读取流程…</div>
    <template v-if="graph">
      <div ref="workspaceArea" class="flow-layout">
        <FlowPalette v-model:query="query" :groups="groups" :active-key="activePaletteKey" @preview="previewOperator" @add="add" @forget-custom="forgetCustom"/>
        <div class="flow-workspace">
          <div class="flow-board" :class="{'show-code':mode==='code'}">
            <div class="flow-view-controls">
              <FlowToolbar v-if="board" class="flow-toolbar" :aria-hidden="mode==='code'" :inert="mode==='code'" :tools="board.tools"
                @action="(key,v)=>board.action(key,v)" @focus-canvas="board.focus()"/>
            </div>
            <div class="flow-pane flow-graph-pane" :inert="mode!=='graph'" :aria-hidden="mode!=='graph'">
              <FlowCanvas :key="canvasGeneration" ref="board" :source-names="sourceNames" :models="models" :initial="graph" :catalog="catalog" @change="changed"
                @select="selectCanvasNode" @edit-properties="editProperties" @palette-drop="add"
                @next-node="addNext" @error="msg=>ElMessage.warning(msg)"/>
              <div class="flow-drawer-area" :class="{'with-minimap':board?.tools.map}">
                <Transition name="flow-drawer">
                  <FlowResizablePanel v-if="node" class="flow-properties" role="dialog" aria-label="节点属性"
                    storage-key="flow-properties-width" resize-label="调整节点属性面板宽度" edge="left" :default-width="360" :min-width="240"
                    @keydown.esc="closeProperties();board.focus()">
                    <header>
                      <h3 :title="(node.title||catalog[node.op].label)+(preview?' · 初始配置':'')">{{node.title||catalog[node.op].label}}{{preview?' · 初始配置':''}}</h3>
                      <div class="flow-property-actions">
                        <el-button size="small" type="primary" plain :icon="Plus" :disabled="!preview||!!catalog[node.op].unavailable"
                          aria-label="添加到画布" title="添加到画布" @click="preview&&add(node.op,null,node.key===node.op?null:node.key)">添加到画布</el-button>
                        <el-button size="small" type="danger" plain :icon="Delete" :disabled="!!preview" aria-label="移除节点" title="移除节点"
                          @click="!preview&&board.remove(node.id)">移除节点</el-button>
                        <el-button link :icon="Close" aria-label="关闭节点属性" title="关闭节点属性" @click="closeProperties();board.focus()"/>
                      </div>
                    </header>
                    <div :key="node.id" class="flow-property-body">
                      <p v-if="preview&&catalog[node.op].unavailable" class="muted">{{catalog[node.op].unavailable}}</p>
                      <div v-if="isSource(node)" class="flow-source-info">
                        <p v-if="node.params.dataset_id">{{nodeDataset?.name||'数据集快照'}} · v{{node.params.revision}}</p><p v-else class="muted">待配置数据来源</p><p v-if="nodeDataset" class="muted">{{nodeDataset.rows}} 行 × {{nodeDataset.columns.length}} 列 · pandas DataFrame</p>
                        <FlowSourceImport :key="node.id" :op="node.op" :datasets="datasets" :node-id="node.id" :bound-id="node.params.dataset_id" :preset="node.params.acquisition" @loaded="bindSource"/>
                        <FlowOperatorGuide :node="node" :catalog="catalog" :graph="graph"/>
                        <FlowImplementation :source="catalog[node.op].implementation"/>
                      </div>
                      <FlowInspector v-else :key="node.id+':'+node.op" :preview="!!preview" :node="node" :catalog="catalog" :graph="graph" :dataset="nodeDataset" :models="models" :snapshots="snapshots" :datasets="datasets"
                        @update="p=>{if(preview)preview.params=p;else board.update(node.id,p)}" @inputs="(ids,port)=>board.inputs(node.id,ids,port)" @rule-inputs="count=>{if(preview)preview.rule_inputs=count;else board.ruleInputs(node.id,count)}" @save-custom="saveCustom"/>
                    </div>
                  </FlowResizablePanel>
                </Transition>
              </div>
            </div>
            <div class="flow-pane flow-code-pane" :inert="mode!=='code'" :aria-hidden="mode!=='code'">
              <div class="flow-code">
                <CodeEditor v-if="scriptOpened" :key="canvasGeneration" v-model="scriptText" language="python" label="流程 Python 代码" fill resize="none"
                  :placeholder="scriptPlaceholder" :python-context="pythonContext">
                  <template #actions><el-button size="small" class="flow-copy" aria-label="复制代码" title="复制代码" :icon="CopyDocument"
                    :disabled="!scriptText" @click="copy">复制代码</el-button></template>
                </CodeEditor>
              </div>
            </div>
          </div>
          <ul :class="{'legend-hidden':mode==='code'}" :aria-hidden="mode==='code'" class="flow-legend" aria-label="节点分类图例">
            <li v-for="name in legendCategories" :key="name"><i aria-hidden="true" :style="{backgroundColor:categoryStyle(name).color}"/>{{name}}</li>
          </ul>
        </div>
      </div>
      <div class="flow-status" role="status"><span>{{graph.nodes.length}} 个节点 · {{graph.edges.length}} 条连线</span>
        <span v-if="mode==='code'&&scriptDraft!==null" class="flow-draft-status">脚本已编辑 · 运行流程使用画布配置
          <el-button link @click="restoreGenerated">恢复生成代码</el-button></span>
        <span :class="{'flow-error':validation}">{{checking?'正在校验…':validation||(rulesOnly?'标签规则待连接':graph.nodes.length?(executionSource?'流程可运行':'待接入上游数据'):'从左侧添加流程节点')}} <el-button v-if="executionSource&&validation&&!code" link @click="retry++">重试</el-button></span></div>
      <HeightResizeHandle v-model="workspaceHeight" :target="workspaceArea" label="调整画布高度" @commit="value=>writeDraft(heightKey,value)"/>
    </template>
  </section>
  <el-dialog v-model="listOpen" title="打开流程" width="min(520px,94vw)" :close-on-click-modal="!opening" :close-on-press-escape="!opening" :show-close="!opening">
    <el-alert v-if="libraryError" type="error" :closable="false" :title="libraryError"/>
    <p v-if="listing" role="status">正在读取已保存的流程…</p>
    <p v-else-if="!library.length&&!libraryError" class="muted">还没有已保存的流程。</p>
    <div v-else class="flow-library">
      <button v-for="item in library" :key="item.id" type="button" :disabled="opening||saving" @click="openCanvas(item.id)">
        <strong>{{item.name}}</strong><small>v{{item.revision}} · {{new Date(item.updated_at).toLocaleString()}}</small>
      </button>
    </div>
    <template #footer><el-button v-if="libraryError" :disabled="opening" @click="listFlows">重新读取</el-button><el-button :disabled="opening" @click="listOpen=false">关闭</el-button></template>
  </el-dialog>
  <div v-if="lastJob?.status==='成功'" class="panel flow-downloads"><h2>上次运行制品</h2>
    <el-button v-for="file in lastJob.artifacts.filter(f=>!f.endsWith('.xlsx'))" :key="file" link type="primary" @click="download(jobId,file).catch(e=>ElMessage.error(e.message))">{{file}}</el-button>
  </div>
  <p v-if="draftChanged" class="muted" role="status">当前画布已修改，下方报告对应上次提交的流程。</p>
  <TaskDetail v-if="jobId" :key="jobId" :id="jobId" :jobs="jobs" :stopping="stopping" embedded @stop="j=>emit('stop',j)" @open="j=>emit('open',j)"/>
</template>
<style scoped>
.flow-empty{padding:16px}.flow-source-info p{overflow-wrap:anywhere}
.flow-panel{min-width:0;padding:0;container-type:inline-size}
.flow-filebar{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);align-items:center;gap:8px;padding:10px 14px;border-bottom:1px solid var(--border);white-space:nowrap}
.flow-file-info,.flow-file-actions{display:flex;min-width:0;align-items:center;overflow-x:auto}
.flow-file-info{gap:8px}.flow-filebar h2{flex:none;margin:0 6px 0 0}.flow-filename{min-width:0;max-width:24em;overflow:hidden;text-overflow:ellipsis}
.flow-view-switch{display:grid;grid-template-columns:repeat(2,1fr);justify-self:center;width:max-content}
.flow-view-switch :deep(.el-radio-button__inner){box-sizing:border-box;width:100%}
.flow-file-actions{gap:6px}.flow-file-actions>:first-child{margin-inline-start:auto}.flow-file-actions>*{flex:none}
.flow-file-actions>.el-select{flex:0 1 240px;min-width:145px}.flow-file-actions .el-button+.el-button{margin:0}
.flow-library{display:grid;gap:6px;max-height:50vh;overflow:auto}.flow-library button{display:flex;align-items:center;justify-content:space-between;gap:12px;text-align:left;padding:8px 12px;background:var(--surface);color:var(--text);border:1px solid var(--border);cursor:pointer}
.flow-library button:hover,.flow-library button:focus-visible{border-color:var(--accent-text)}.flow-library strong{overflow-wrap:anywhere}.flow-library small{color:var(--muted);white-space:nowrap}
.flow-layout{min-height:280px}
.flow-layout{--flow-palette-seed:color-mix(in srgb,var(--accent) 80%,var(--chart-secondary));display:flex;height:var(--flow-workspace-height,max(430px,calc(100dvh - 172px)))}
.flow-workspace{display:flex;flex-direction:column;flex:1;min-width:0;min-height:0}
.flow-legend{flex:none;display:flex;gap:12px;align-items:center;justify-content:safe center;overflow-x:auto;list-style:none;margin:0;padding:4px 10px;color:var(--muted);font-size:11px;line-height:16px}
.flow-legend li{display:flex;align-items:center;flex:none;gap:4px;white-space:nowrap}
.flow-legend i{width:10px;height:6px}
.flow-board{position:relative;isolation:isolate;display:grid;grid-template: auto minmax(0,1fr) / minmax(0,1fr);flex:1;min-height:0;min-width:0;overflow:clip;container-type:inline-size}
.flow-view-controls{grid-area:1/1;z-index:2;display:grid;grid-template-columns:minmax(0,1fr);align-items:start;padding:12px 12px 10px;pointer-events:none}
.flow-toolbar{pointer-events:auto}
.flow-toolbar{grid-area:1/1;justify-self:center;align-self:start}
.show-code .flow-toolbar,.legend-hidden{visibility:hidden}
.flow-pane{position:relative;grid-area:1/1/3/2;display:grid;grid-template-rows:subgrid;min-width:0;min-height:0;transition:transform 240ms cubic-bezier(.22,.61,.36,1);overflow:clip}
.flow-graph-pane{transform:translateX(0)}.flow-code-pane{background:var(--surface);transform:translateX(100%)}
.show-code .flow-graph-pane{transform:translateX(-100%)}.show-code .flow-code-pane{transform:translateX(0)}
.flow-graph-pane :deep(.flow-surface){position:absolute;inset:0}
.flow-drawer-area{position:relative;grid-row:2;min-height:0;display:flex;justify-content:flex-end;pointer-events:none}
@container(max-width:360px){.flow-copy{padding:0;width:30px}.flow-copy :deep(span){display:none}}
@media(prefers-reduced-motion:reduce){.flow-pane{transition:none}}
/* 小地图为 160 × 100，加上内边距、画布边距及面板拖动手柄的间距。 */
.flow-drawer-area.with-minimap{margin-left:192px}
@container(max-width:432px){.flow-drawer-area.with-minimap{margin-left:0;margin-bottom:132px}}
.flow-properties{display:flex;flex-direction:column;min-height:0;width:min(var(--flow-panel-width),100%);pointer-events:auto;background:var(--surface);border:1px solid var(--border);box-shadow:0 6px 24px var(--shadow);border-radius:var(--radius)}
.flow-drawer-enter-active,.flow-drawer-leave-active{transition:transform .2s ease-out}
.flow-drawer-enter-from,.flow-drawer-leave-to{transform:translateX(100%)}
.flow-drawer-leave-active{pointer-events:none}
@media(prefers-reduced-motion:reduce){.flow-drawer-enter-active,.flow-drawer-leave-active{transition:none}}
.flow-properties>header{container:flow-property-header / inline-size;flex:none;display:flex;align-items:center;justify-content:space-between;gap:8px;padding:9px 8px;border-bottom:1px solid var(--line-soft)}
.flow-properties h3{flex:1;min-width:0;margin:0;font-size:var(--font-title);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.flow-property-actions{display:flex;flex:none;align-items:center;gap:6px}
.flow-property-actions .el-button{margin:0;padding-inline:8px}.flow-property-actions .el-button.is-link{padding-inline:2px}
@container flow-property-header (max-width:290px){
  .flow-property-actions .el-button:not(.is-link){width:var(--control-height-small,28px);padding-inline:0}
  .flow-property-actions :deep(.el-button:not(.is-link)>span){display:none}
}
.flow-property-body{
  --font-body:var(--font-caption);
  --el-font-size-base:var(--font-body);
  flex:1;min-height:0;overflow:auto;overscroll-behavior:contain;padding:12px 14px;font-size:var(--font-body)
}
/* 部分控件按组件尺寸固定字号，面板内的值与字段标签使用同一主题字号。 */
.flow-property-body :deep(:is(.el-select__wrapper,.el-select__input,.el-input,.el-textarea,.el-checkbox__label,
  .el-radio__label,.el-radio-button__inner,.el-switch__label,.el-form-item__label,.el-form-item__content,.el-button,.el-tag)){
  font-size:var(--font-body)
}
.flow-status{display:flex;align-items:center;flex-wrap:wrap;gap:8px;padding:8px 14px;border-top:1px solid var(--border);color:var(--muted);font-size:12px;justify-content:space-between}.flow-error{color:var(--danger)}
.flow-code{grid-row:1/-1;min-width:0;min-height:0;overflow:hidden}
.flow-draft-status{display:inline-flex;align-items:center;gap:8px}
@container(max-width:540px){.flow-layout{min-height:420px;flex-direction:column;height:var(--flow-workspace-height,max(560px,70dvh))}}
</style>
