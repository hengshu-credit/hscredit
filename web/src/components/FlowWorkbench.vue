<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {computed,nextTick,onMounted,provide,ref,shallowRef,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {Close,CopyDocument,Plus,Delete,VideoPlay,Files} from '@element-plus/icons-vue'
import FlowPalette from './FlowPalette.vue'
import FlowResizablePanel from './FlowResizablePanel.vue'
import HeightResizeHandle from './HeightResizeHandle.vue'
import {api} from '../api'
import {flowCanvasDraftKey as canvasKey,readDraft,writeDraft} from '../form-drafts'
import {windowMessageBox} from '../window-message-box'
import {labelSource,nodeParams,clone,normalizeCanvas,graphLearningCanvas} from '../flow-graph'
import {dictionaryCode} from '../flow-target-code'
import {flowDatasetForNode,inputFieldRequests} from '../flow-schema'
import {annotatedColumns} from '../field-labels'
import {categoryName,categoryStyle} from '../flow-categories'
import {expectedOutput,flowNodeStates,nodeName,outputPaths} from '../flow-results'
import {operatorTitle} from '../flow-node-display'
import {runningStatuses} from '../exploration'
import {taskModule,taskUrl,taskName} from '../task-center'
import {isTaskFlow,taskFlowCatalog} from '../task-flow'
import {taskConfiguration,taskExecutionKey} from '../task-flow-editor'
import FlowSourceImport from './FlowSourceImport.vue'
import FlowImplementation from './FlowImplementation.vue'
import CodeEditor from './CodeEditor.vue'
import FlowCanvas from './FlowCanvas.vue'
import FlowToolbar from './FlowToolbar.vue'
import FlowOperatorGuide from './FlowOperatorGuide.vue'
import FlowInspector from './FlowInspector.vue'
import TaskFlowInspector from './TaskFlowInspector.vue'
import FlowNodeResult from './FlowNodeResult.vue'
import FlowResultBrowser from './FlowResultBrowser.vue'
import FlowOutputPaths from './FlowOutputPaths.vue'
import FlowStart from './FlowStart.vue'
import TaskDetail from './TaskDetail.vue'
import TaskRunBar from './TaskRunBar.vue'
const {datasetLabel}=useDatasetLabels()
const props=defineProps({datasets:Array,models:Object,parameterCatalog:Object,jobs:Array,stopping:Array,restoreId:String,savedId:String,startNew:Boolean,resumeCanvas:Boolean})
const emit=defineEmits(['created','stop','open'])
const workspaceArea=ref(null)
const heightKey='flow-workspace-height',savedHeight=readDraft(heightKey)
const workspaceHeight=ref(Number.isFinite(savedHeight)&&savedHeight>0?savedHeight:null)
const paletteDrafts=new Map(),preview=ref(null)
const section=ref('config'),resultBrowser=ref()
function editProperties(id,tab='config'){
  preview.value=null
  selected.value=id
  section.value=tab
}
function locate(id){
  mode.value='graph'
  editProperties(id,outputs.value?.[id]?'output':'config')
  board.value?.reveal(id)
}
function closeProperties(){editProperties('')}
const catalog=shallowRef(null), dataset=shallowRef(null),graph=shallowRef(null), board=ref(),selected=ref(''),mode=ref('graph'),query=ref('')
let manualCatalog
const automatic=computed(()=>isTaskFlow(graph.value))
const taskConfig=computed(()=>automatic.value?taskConfiguration(graph.value):null)
const taskTitle=computed(()=>taskConfig.value&&taskName({kind:taskConfig.value.kind,config:taskConfig.value}))
const error=ref(''),validation=ref(''),code=ref(''),checking=ref(false),submitting=ref(false),jobId=ref(''),retry=ref(0)
const scriptDraft=ref(null),scriptOpened=ref(false),frameFields=shallowRef({})
const scriptText=computed({
  get:()=>scriptDraft.value??code.value,
  set:value=>{scriptDraft.value=value===code.value?null:value}
})
watch(mode,value=>{if(value==='code')scriptOpened.value=true})
const scriptPlaceholder=computed(()=>validation.value||(rulesOnly.value?'将标签定义连接到业务节点后可预览代码':!graph.value?.nodes.length?'请添加流程节点':executionSource.value?'正在生成代码…':'接入上游数据后可预览执行代码'))
const frameNodes=shallowRef({})
const pythonContext=computed(()=>{
  const source=snapshots.value.get(executionSource.value?.id+'/'+executionSource.value?.revision)||dataset.value
  if(!source?.dictionary?.length&&![...snapshots.value.values()].some(d=>d.dictionary?.length)){
    return {fields:source?.columns||[],frames:frameFields.value}
  }
  const frames={}
  for(const [variable,names] of Object.entries(frameFields.value)){
    const id=frameNodes.value[variable.split('.')[0]]
    const sourceNode=graph.value?.nodes.find(n=>n.id===id)
    const columns=sourceNode?annotatedColumns(datasetForNode(sourceNode,true)):[]
    const byName=new Map(columns.map(c=>[c.name,c]))
    frames[variable]=names.map(name=>byName.get(name)||name)
  }
  return {fields:annotatedColumns(source),frames}
})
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
const spec=computed(()=>catalog.value?.[node.value?.op])
const category=computed(()=>spec.value&&categoryName(spec.value))
const primaryReport=computed(()=>{
  if(preview.value||!['artifact','regression_artifact','graph_model','rules'].includes(spec.value?.output))return
  const path=outputPaths(node.value,graph.value,catalog.value)[0]
  if(!path||path.linked.some(n=>catalog.value[n.op]?.output==='report'||n.op==='combine_rules'))return
  const item=path.suggestions[0]
  if(item)return {...item,port:path.id}
})
const isSource=n=>catalog.value?.[n.op]?.data_source
const snapshots=ref(new Map())
const sourceNames=computed(()=>Object.fromEntries([...snapshots.value].map(([key,d])=>[key,datasetLabel(d)])))
const snapshotKey=p=>p.dataset_id+'/'+p.revision
const sourceBindings=computed(()=>JSON.stringify((graph.value?.nodes||[]).filter(n=>(isSource(n)||n.op==='custom_source')&&n.params.dataset_id).map(n=>[n.params.dataset_id,n.params.dataset_revision??n.params.revision])))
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
    return
  }
  const source=graph.value?.nodes.find(n=>n.id===dialog.id&&n.op===dialog.op)
  if(!source||!board.value)return
  const params={dataset_id:d.id,revision:d.revision||1,acquisition}
  snapshots.value.set(snapshotKey(params),d)
  board.value.update(source.id,params)
  board.value.select(source.id);selected.value=source.id
}
const runDetail=shallowRef(null),progress=shallowRef(null)
const lastJob=computed(()=>runDetail.value?.id===jobId.value?runDetail.value:props.jobs.find(j=>j.id===jobId.value))
const runState=computed(()=>{
  if(lastJob.value&&!runningStatuses.includes(lastJob.value.status))return lastJob.value
  return progress.value?.id===jobId.value?progress.value:lastJob.value
})
const taskRun=shallowRef(null)
watch([automatic,jobId,()=>runState.value?.status,()=>runState.value?.flow_execution?.completed?.length],async([task,id,status,completed],_,cleanup)=>{
  if(!task||!id){taskRun.value=null;return}
  const last=taskRun.value?.job
  if(last?.id===id&&(!status||last.status===status)&&(completed==null||last.flow_execution?.completed?.length===completed))return
  const ctl=new AbortController()
  cleanup(()=>ctl.abort())
  try{
    const data=await api('/jobs/'+encodeURIComponent(id)+'/canvas',{signal:ctl.signal})
    if(!ctl.signal.aborted)taskRun.value=data
  }catch(e){if(!ctl.signal.aborted)error.value=e.message}
})
const resultJob=computed(()=>{
  const job=automatic.value?taskRun.value?.job:runDetail.value
  if(!job||job.id!==jobId.value||draftChanged.value)return null
  return job.status==='成功'||automatic.value&&Object.keys(job.result?.node_outputs||{}).length?job:null
})
const outputs=computed(()=>resultJob.value?.result?.node_outputs)
const nodeStates=computed(()=>{
  if(!graph.value||draftChanged.value)return
  if(automatic.value&&taskRun.value?.job.id===jobId.value&&taskRun.value.reconstructed&&!runState.value?.flow_execution)
    return Object.fromEntries(graph.value.nodes.map(n=>[n.id,outputs.value?.[n.id]?'有结果':'无记录']))
  return flowNodeStates(graph.value,runState.value?.status,runState.value?.flow_execution)
})
const nodeState=computed(()=>nodeStates.value?.[selected.value])
const currentOutput=computed(()=>!preview.value&&outputs.value?.[selected.value])
const running=computed(()=>runningStatuses.includes(runState.value?.status))
function viewResults(){
  if(resultJob.value&&!running.value)resultBrowser.value?.open()
  else if(jobId.value)openReport({id:jobId.value,kind:taskConfig.value?.kind})
}
function openReport(job){
  if(automatic.value)location.hash=taskUrl(taskModule(job),job.id)
  else emit('open',job)
}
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
    if(!s.legacy && [s.label,operatorTitle(op,s),op,s.group,s.subgroup,s.class_name,s.guide?.purpose,s.custom?'自定义算子':''].join(' ').toLowerCase().includes(search))
      (out[s.group]??=[]).push({op,...s})
  }
  for(const item of customLibrary.value){
    const spec=catalog.value?.[item.op]
    if(spec?.custom&&(item.label+' 自定义算子 '+spec.group+' '+spec.label).toLowerCase().includes(query.value.trim().toLowerCase()))
      (out[spec.group]??=[]).push({op:item.op,label:item.label,presetId:item.id,custom:true})
  }
  return out
})
const hintSelection=ref(null)
const legacyBinding=ref(null)
const file=shallowRef(null),baseline=ref(null),canvasGeneration=ref(0)
const saving=ref(false)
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
    let saved=previousCanvas()
    if(props.resumeCanvas && saved.graph && (props.restoreId && props.restoreId===saved.restoreId || props.savedId && props.savedId===saved.file?.id)){
      await showCanvas(saved)
      return
    }
    if(props.savedId||props.startNew){
      if(props.savedId&&saved.dirty&&saved.file?.id===props.savedId){
        await showCanvas(saved)
        return
      }
      if(saved.dirty){
        await showCanvas(saved)
        if(!await canSwitch()){useCanvasRoute();return}
      }
      if(props.startNew){
        const query=new URLSearchParams(location.hash.split('?')[1])
        const id=query.get('graph')
        if(id){
          const revision=Number(query.get('revision'))
          const asset=await api('/datasets/'+encodeURIComponent(id)+'?revision='+revision)
          if(asset.kind!=='graph')throw Error('请选择图快照创建图流程')
          await showCanvas({graph:graphLearningCanvas(asset),hint:{id,revision}})
        }else await showCanvas()
        useCanvasRoute()
        return
      }
      saved=await readNamedCanvas(props.savedId)
    }else if(props.restoreId){
      if(saved.dirty&&saved.restoreId!==props.restoreId){
        await showCanvas(saved)
        if(!await canSwitch()){useCanvasRoute();return}
      }
      const snapshot=await api('/jobs/'+encodeURIComponent(props.restoreId)+'/canvas')
      const {job,graph}=snapshot
      if(job.kind!=='flow')taskRun.value=snapshot
      saved={graph,jobId:job.id,...(job.kind==='flow'?{hint:saved.hint,legacyBinding:{id:job.dataset_id,revision:job.dataset_revision}}:{})}
    }
    await showCanvas(saved)
  }catch(e){error.value=e.message}
}
onMounted(init)
async function showCanvas(saved={}){
  if(isTaskFlow(saved.graph))catalog.value=taskFlowCatalog(saved.graph)
  else{
    manualCatalog??=await api('/flow/operators')
    catalog.value=manualCatalog
  }
  const next=normalizeCanvas(saved.graph||{version:2,direction:'LR',nodes:[],edges:[],groups:[]},catalog.value)
  closeProperties();selectedCanvasId.value='';paletteDrafts.clear()
  mode.value='graph';error.value='';scriptOpened.value=false;scriptDraft.value=saved.scriptDraft??null
  legacyBinding.value=saved.legacyBinding||null
  jobId.value=saved.jobId||''
  dataset.value=null
  selectHint(isTaskFlow(next)?null:saved.hint?.id,saved.hint?.revision,true)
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
  if(location.hash.startsWith('#flow/'))history.replaceState(history.state,'',location.pathname+location.search+'#flow/editor')
}
async function saveCanvas(copy=false){
  if(saving.value||!graph.value)return false
  saving.value=true
  try{
    const prior=copy?null:file.value
    const {value}=await windowMessageBox.prompt('请输入画布名称',copy?'另存为新画布':'保存画布',{
      inputPlaceholder:'画布名称',inputValue:copy?file.value.name.slice(0,77)+' 副本':prior?.name||'',
      inputValidator:v=>!!v?.trim()&&v.trim().length<=80||'请输入 1 至 80 个字符',
      confirmButtonText:'保存',cancelButtonText:'取消',closeOnClickModal:false})
    const name=value.trim()
    syncCanvas()
    const content={...fileContent.value,job_id:copy?'':jobId.value}, savedSignature=JSON.stringify(content)
    const id=prior?.id||(copy?newFileId():untitledId)
    file.value=await api('/flows/'+id,{method:'PUT',body:JSON.stringify({...content,name,expected_revision:prior?.revision||0})})
    if(copy)jobId.value=''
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
async function readNamedCanvas(id){
  const saved=await api('/flows/'+encodeURIComponent(id))
  return {graph:saved.graph,hint:saved.hint,legacyBinding:saved.legacy_binding,jobId:saved.job_id,scriptDraft:saved.script_draft,
    file:{id:saved.id,name:saved.name,revision:saved.revision}}
}
function changed(g){
  if(JSON.stringify(g)===JSON.stringify(graph.value))return
  graph.value=g
  if(!g.nodes.some(n=>n.id===selected.value))selected.value=''
}
function updateTask(id,patch,replace=false){
  const current=graph.value.nodes.find(n=>n.id===id)
  if(!current||!automatic.value)return
  board.value.update(id,replace?patch:{...current.params,...patch})
}
watch([graph,jobId,hintSelection,file,dirty,scriptDraft],()=>{
  if(graph.value)writeDraft(canvasKey,{graph:graph.value,restoreId:props.restoreId,jobId:jobId.value,hint:hintSelection.value,legacyBinding:legacyBinding.value,file:file.value,dirty:dirty.value,scriptDraft:scriptDraft.value})
},{flush:'post'})
function executableGraph(g){
  if(!g)return g
  const used=new Set(g.edges.flatMap(e=>[e.source,e.target]))
  return [g.nodes.filter(n=>n.op!=='label_definition'||used.has(n.id)).map(({id,op,params})=>({id,op,params})),
    g.edges.map(e=>[e.source,e.source_port||'out',e.target,e.target_port||'in',e.input_order])]
}
const executionSource=computed(()=>{
  const nodes=graph.value?.nodes||[]
  if(automatic.value){
    const config=taskConfig.value
    return config.dataset_id?{id:config.dataset_id,revision:config.dataset_revision||1}:null
  }
  if(graph.value?.version!==2&&nodes.some(n=>(n.op==='custom_source'&&!n.params.dataset_id||n.op==='read_source'&&!graph.value.edges.some(e=>e.target===n.id)))&&legacyBinding.value)
    return legacyBinding.value
  const source=nodes.find(n=>(isSource(n)||n.op==='custom_source')&&n.params.dataset_id)
  return source?{id:source.params.dataset_id,revision:source.params.revision||1}:null
})
const specKey=computed(()=>automatic.value?taskExecutionKey(graph.value):JSON.stringify([executionSource.value,executableGraph(graph.value)]))
const rulesOnly=computed(()=>graph.value?.nodes.length>0&&graph.value.nodes.every(n=>n.op==='label_definition'))
const draftChanged=computed(()=>{
  if(automatic.value)return !!(taskRun.value?.job.id===jobId.value&&taskExecutionKey(taskRun.value.graph)!==specKey.value)
  const submitted=lastJob.value?.config?.flow_graph
  if(!submitted||!graph.value)return false
  const fingerprint=g=>JSON.stringify(executableGraph(normalizeCanvas(g,catalog.value)))
  return fingerprint(submitted)!==fingerprint(graph.value)
})
function body(){
  return {dataset_id:executionSource.value.id,dataset_revision:executionSource.value.revision,flow_graph:graph.value}
}
const fieldCache=ref(new Map())
const fieldRequests=computed(()=>automatic.value?'[]':JSON.stringify(inputFieldRequests(node.value,graph.value,catalog.value)))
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
const nodeDataset=computed(()=>automatic.value?snapshots.value.get(executionSource.value?.id+'/'+executionSource.value?.revision):datasetForNode(node.value))
function labelDataset(source,port){
  const origin=labelSource(graph.value,catalog.value,source,port)
  if(origin===null)return null
  const id=origin?origin.params.dataset_id:hintSelection.value?.id
  const revision=(origin?origin.params.revision:hintSelection.value?.revision)||1
  if(!id)return null
  // 以数据源绑定的版本为准。历史快照不能借用最新版的目标定义。
  const meta=props.datasets.find(d=>d.id===id&&(d.revision||1)===revision)
  if(!meta)return null
  if(!source||source===origin)return meta
  return {...meta,columns:datasetForNode(source,true,port)?.columns||[]}
}
function addNext(id,op,port,slot){
  const source=graph.value.nodes.find(n=>n.id===id)
  const current=op==='label_definition'?labelDataset(source,port):datasetForNode(source,true,port)||dataset.value
  board.value.addNext(id,op,nodeParams(op,catalog.value,current||{}),port,slot)
}
async function applyTaskPreview(next,signal){
  if(!next||taskExecutionKey(next)===specKey.value)return
  // 参数改变时服务端可能增减步骤。保留此前的算子定义，撤销时仍能恢复旧分支。
  catalog.value={...catalog.value,...taskFlowCatalog(next)}
  await nextTick()
  if(signal.aborted||!board.value)return
  const current=board.value.snapshot(),positions=new Map(current.nodes.map(n=>[n.id,n]))
  const structural=current.nodes.length!==next.nodes.length||next.nodes.some(n=>!positions.has(n.id))
  const active=selected.value
  for(const node of next.nodes){
    const prior=positions.get(node.id)
    if(!prior)continue
    Object.assign(node,{width:prior.width,height:prior.height,title:prior.title})
    if(!structural)Object.assign(node,{x:prior.x,y:prior.y})
  }
  if(!structural)next.direction=current.direction
  board.value.render(next,false,structural)
  syncCanvas()
  if(active&&next.nodes.some(n=>n.id===active)){
    board.value.reveal(active)
    editProperties(active)
  }
}
watch([specKey,retry],(_,__,cleanup)=>{
  if(!graph.value)return
  frameFields.value={}
  if(!graph.value.nodes.length||rulesOnly.value){
    checking.value=false;code.value='';validation.value='';return
  }
  if(!automatic.value&&!executionSource.value){
    checking.value=false;code.value='';validation.value=''
    return
  }
  const ctl=new AbortController();checking.value=true;validation.value=''
  const timer=setTimeout(async()=>{
    try{
      if(automatic.value){
        const out=await api('/flow/task-preview',{method:'POST',body:JSON.stringify({flow_graph:graph.value}),signal:ctl.signal})
        if(!ctl.signal.aborted){
          validation.value=out.error||''
          if(!out.error)await applyTaskPreview(out.graph,ctl.signal)
        }
        return
      }
      const out=await api('/flow/preview',{method:'POST',body:JSON.stringify(body()),signal:ctl.signal})
      if(!ctl.signal.aborted){code.value=out.code;frameNodes.value=out.frame_nodes||{};frameFields.value=out.frame_fields||{};validation.value=out.error||''}
    }catch(e){if(!ctl.signal.aborted){validation.value=e.message;code.value=''}}
    finally{if(!ctl.signal.aborted)checking.value=false}
  },180)
  cleanup(()=>{clearTimeout(timer);ctl.abort()})
},{flush:'sync'})
function paletteTemplate(op,presetId){
  const key=presetId||op
  const preset=customLibrary.value.find(s=>s.id===presetId&&s.op===op)
  const current=op==='label_definition'?labelDataset():dataset.value
  const scope=op==='label_definition'?JSON.stringify([current?.id,current?.revision,current?.target_revision]):null
  const saved=paletteDrafts.get(key)
  if(saved&&saved.scope===scope)return saved
  return {id:'preview:'+key,key,scope,op,title:preset?.label,params:preset?clone(preset.params):nodeParams(op,catalog.value,current||{})}
}
function previewOperator(op,presetId){
  mode.value='graph'
  section.value='config'
  const draft=paletteTemplate(op,presetId)
  paletteDrafts.set(draft.key,draft)
  selected.value='';preview.value=draft
}
function startGraph(next){
  if(graph.value.nodes.length)return
  closeProperties()
  board.value.render(next,false)
  syncCanvas()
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
const canRun=computed(()=>!saving.value&&!checking.value&&!validation.value&&!!(automatic.value?executionSource.value:code.value))
async function run(){
  syncCanvas()
  if(!canRun.value||submitting.value)return
  submitting.value=true;error.value=''
  try{
    let job
    if(automatic.value&&file.value&&!dirty.value){
      const {id,revision}=file.value
      const submitted=await api('/flows/'+id+'/run?expected_revision='+revision,{method:'POST'})
      job=submitted.job
      file.value=submitted.flow
      if(!dirty.value)baseline.value=JSON.stringify({...fileContent.value,job_id:job.id})
    }else job=await api('/jobs',{method:'POST',body:JSON.stringify({...body(),kind:'flow'})})
    jobId.value=job.id
    emit('created',job)
    ElMessage.success('流程已提交')
  }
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
      <span v-if="automatic" class="flow-view-switch muted">{{taskTitle}} · 连线随配置更新</span>
      <el-radio-group v-else v-model="mode" class="flow-view-switch" size="small" aria-label="画布视图" :disabled="!graph">
        <el-radio-button value="graph">可视化</el-radio-button><el-radio-button value="code">Python 代码</el-radio-button>
      </el-radio-group>
      <div class="flow-file-actions">
        <el-select v-if="!automatic" :model-value="hintSelection?.id" :disabled="!catalog" aria-label="字段提示数据集" title="未连接数据时使用此数据集的字段提示" clearable filterable placeholder="字段提示数据集（可选）" @change="id=>selectHint(id)">
          <el-option v-for="d in datasets" :key="d.id" :value="d.id" :label="datasetLabel(d)+' · v'+(d.revision||1)"/>
        </el-select>
        <el-button type="primary" plain :disabled="!graph||submitting||automatic&&checking" :loading="saving" @click="saveCanvas()">保存</el-button>
        <el-button v-if="file" :disabled="saving||submitting||automatic&&checking" @click="saveCanvas(true)">另存为</el-button>
      </div>
    </header>
    <el-alert v-if="error" :title="error" type="error" closable @close="error=''"/>
    <div v-if="!graph&&!error" class="flow-empty muted">正在读取流程…</div>
    <template v-if="graph">
      <div ref="workspaceArea" class="flow-layout">
        <FlowPalette v-if="!automatic" v-model:query="query" :groups="groups" :active-key="activePaletteKey" @preview="previewOperator" @add="add" @forget-custom="forgetCustom"/>
        <div class="flow-workspace">
          <div class="flow-board" :class="{'show-code':mode==='code'}">
            <div class="flow-view-controls">
              <FlowToolbar v-if="board" class="flow-toolbar" :fixed-topology="automatic" :aria-hidden="mode==='code'" :inert="mode==='code'" :tools="board.tools"
                @action="(key,v)=>board.action(key,v)" @focus-canvas="board.focus()"/>
            </div>
            <div class="flow-pane flow-graph-pane" :inert="mode!=='graph'" :aria-hidden="mode!=='graph'">
              <FlowCanvas :key="canvasGeneration" ref="board" :fixed-topology="automatic" :source-names="sourceNames" :models="models" :initial="graph" :catalog="catalog" @change="changed"
                :outputs="outputs" :node-states="nodeStates" :running="running&&!draftChanged" @results="id=>editProperties(id,'output')"
                @select="selectCanvasNode" @edit-properties="editProperties" @palette-drop="add"
                @next-node="addNext" @error="msg=>ElMessage.warning(msg)"/>
              <FlowStart v-if="!graph.nodes.length&&!graph.groups?.length&&!node" :catalog="catalog" :datasets="datasets" :hint="dataset" :direction="graph.direction"
                @add="add" @start="startGraph" @created="emit('created')" @dragover.prevent @drop.prevent="event=>board.drop(event)"/>
              <div class="flow-drawer-area" :class="{'with-minimap':board?.tools.map}">
                <Transition name="flow-drawer">
                  <FlowResizablePanel v-if="node" class="flow-properties" role="dialog" aria-label="节点属性"
                    storage-key="flow-properties-width" resize-label="调整节点属性面板宽度" edge="left" :default-width="438" :min-width="300"
                    @keydown.esc="!$event.defaultPrevented&&(closeProperties(),board.focus())">
                    <header>
                      <span class="category-icon" :style="{'--color':categoryStyle(category).color}"><el-icon><component :is="categoryStyle(category).icon"/></el-icon></span>
                      <div class="flow-property-name">
                        <small>{{category}}{{preview?' · 初始配置':''}}{{nodeState?' · '+nodeState:''}}</small>
                        <h3 :title="nodeName(node,catalog)">{{nodeName(node,catalog)}}</h3>
                      </div>
                      <div class="flow-property-actions">
                        <el-button v-if="preview" size="small" type="primary" :icon="Plus" :disabled="!!spec.unavailable"
                          aria-label="添加到画布" title="添加到画布" @click="add(node.op,null,node.key===node.op?null:node.key)">添加到画布</el-button>
                        <el-button v-else-if="!automatic" link :icon="Delete" aria-label="移除节点" title="移除节点" @click="board.remove(node.id)"/>
                        <el-button link :icon="Close" aria-label="关闭节点属性" title="关闭节点属性" @click="closeProperties();board.focus()"/>
                      </div>
                    </header>
                    <nav class="property-tabs" aria-label="节点属性分区">
                      <button v-for="(label,key) in automatic?{config:'配置',output:'输出与结果'}:{config:'配置',output:preview?'输出':'输出与结果',guide:'使用说明'}" :key="key" type="button"
                        :aria-pressed="section===key" @click="section=key">{{label}}<i v-if="key==='output'&&currentOutput"/></button>
                    </nav>
                    <div v-show="section==='config'" :key="node.id" class="flow-property-body">
                      <TaskFlowInspector v-if="automatic" :node="node" :graph="graph" :datasets="datasets" :dataset="nodeDataset" :models="models"
                        :parameter-catalog="parameterCatalog" @change="patch=>updateTask(node.id,patch)" @replace="params=>updateTask(node.id,params,true)"/>
                      <template v-else>
                      <p v-if="spec.guide?.purpose" class="purpose">{{spec.guide.purpose}}</p>
                      <div class="output-note">
                        <span>输出 · {{expectedOutput(node,spec)}}</span>
                        <el-button v-if="currentOutput" link type="primary" @click="section='output'">查看结果</el-button>
                        <el-button v-else-if="primaryReport" link type="primary" :icon="Plus" @click="addNext(node.id,primaryReport.op,primaryReport.port,primaryReport.slot)">{{primaryReport.label}}</el-button>
                      </div>
                      <p v-if="spec.unavailable" class="muted">{{spec.unavailable}}</p>
                      <p v-if="!preview&&validation.startsWith((node.title||spec.label)+'：')" class="node-error" role="alert">{{validation.slice(validation.indexOf('：')+1)}}</p>
                      <div v-if="isSource(node)" class="flow-source-info">
                        <p v-if="node.params.dataset_id">{{datasetLabel(nodeDataset)||'数据集快照'}} · v{{node.params.revision}}</p><p v-else class="muted">待配置数据来源</p>
                        <p v-if="nodeDataset?.graph" class="muted">{{nodeDataset.graph.nodes}} 个节点 · {{nodeDataset.graph.edges}} 条有向边 · {{nodeDataset.rows}} 个监督目标</p>
                        <p v-else-if="nodeDataset" class="muted">{{nodeDataset.rows}} 行 × {{nodeDataset.columns.length}} 列 · pandas DataFrame</p>
                        <FlowSourceImport :key="node.id" :op="node.op" :datasets="datasets" :node-id="node.id" :bound-id="node.params.dataset_id" :bound-revision="node.params.revision" :bound-name="datasetLabel(nodeDataset)" :preset="node.params.acquisition" @loaded="bindSource" @created="emit('created')"/>
                      </div>
                      <FlowInspector v-else :key="node.id+':'+node.op" :preview="!!preview" :node="node" :catalog="catalog" :graph="graph" :dataset="nodeDataset" :models="models" :snapshots="snapshots" :datasets="datasets"
                        @update="p=>{if(preview)preview.params=p;else board.update(node.id,p)}" @inputs="(ids,port)=>board.inputs(node.id,ids,port)" @rule-inputs="count=>{if(preview)preview.rule_inputs=count;else board.ruleInputs(node.id,count)}" @save-custom="saveCustom"/>
                      </template>
                    </div>
                    <div v-if="section==='output'" :key="'output:'+node.id" class="flow-property-body">
                      <FlowNodeResult v-if="currentOutput" :key="jobId+':'+resultJob.status" :job="resultJob" :node-id="node.id" :output="currentOutput"/>
                      <div v-else-if="!preview" class="result-notice" role="status">
                        <template v-if="draftChanged">配置或连线已变更，重新运行后显示新结果。<el-button link type="primary" @click="viewResults">上次运行</el-button></template>
                        <template v-else-if="nodeState==='未参与'">此标签未连接，本次未参与运行。</template>
                        <template v-else-if="running">{{nodeState}} · 流程结束后可查看结果</template>
                        <template v-else-if="jobId">{{resultJob?'此历史任务没有对应的节点记录。':runState?.message||'正在读取本次运行…'}} <el-button link type="primary" @click="viewResults">查看运行详情</el-button></template>
                        <template v-else>运行流程后，可在这里查看本节点的结果。</template>
                      </div>
                      <FlowOutputPaths v-if="!automatic" :node="node" :graph="graph" :catalog="catalog" :preview="!!preview" :outputs="outputs" @next="addNext" @locate="locate"/>
                    </div>
                    <div v-if="section==='guide'" :key="'guide:'+node.id" class="flow-property-body">
                      <FlowOperatorGuide :node="node" :catalog="catalog" :graph="graph"/>
                      <FlowImplementation v-if="!spec.custom&&spec.implementation" :source="spec.implementation" :model-info="spec.model_info||models?.[spec.fixed?.model||node.params.model]"/>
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
        </div>
      </div>
      <HeightResizeHandle v-model="workspaceHeight" :target="workspaceArea" label="调整画布高度" @commit="value=>writeDraft(heightKey,value)"/>
      <TaskRunBar class="flow-run">
        <template #summary>
          <div class="flow-status" role="status">
            <span>{{graph.nodes.length}} 个节点 · {{graph.edges.length}} 条连线</span>
            <span v-if="mode==='code'&&scriptDraft!==null" class="flow-draft-status">脚本已编辑 · 运行流程使用画布配置
              <el-button link @click="restoreGenerated">恢复生成代码</el-button></span>
            <span :class="{'flow-error':validation}">{{checking?'正在校验…':validation||(rulesOnly?'标签规则待连接':graph.nodes.length?(executionSource?'流程可运行':'待接入上游数据'):'从左侧添加流程节点')}} <el-button v-if="executionSource&&validation&&!code" link @click="retry++">重试</el-button></span>
            <span v-if="jobId">{{draftChanged?'配置已更改':running?runState.status+' '+(runState.progress||0)+'% · '+(runState.message||''):runState?.status}}</span>
          </div>
        </template>
        <el-button v-if="jobId" :icon="Files" @click="viewResults">{{draftChanged?'上次运行':running?'运行详情':'运行结果'}}</el-button>
        <el-button type="primary" :icon="VideoPlay" :disabled="!canRun" :loading="submitting" @click="run">运行流程</el-button>
      </TaskRunBar>
    </template>
  </section>
  <FlowResultBrowser v-if="resultJob" ref="resultBrowser" :job="resultJob" :graph="graph" :catalog="catalog" locatable @locate="locate"/>
  <TaskDetail canvas-editor @loaded="runDetail=$event" @progress="progress=$event" v-if="jobId&&!draftChanged" :key="jobId" :id="jobId" :jobs="jobs" :stopping="stopping" embedded @stop="j=>emit('stop',j)" @open="openReport"/>
</template>
<style scoped>
.flow-empty{padding:16px}.flow-source-info p{overflow-wrap:anywhere}
.flow-panel{min-width:0;padding:0;container-type:inline-size}
.flow-filebar{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1.7fr);align-items:center;gap:12px;padding:10px 14px;border-bottom:1px solid var(--border);white-space:nowrap}
.flow-file-info,.flow-file-actions{display:flex;min-width:0;align-items:center;overflow-x:auto}
.flow-file-info{gap:8px}.flow-filebar h2{flex:none;margin:0 6px 0 0}.flow-filename{min-width:0;max-width:24em;overflow:hidden;text-overflow:ellipsis}
.flow-view-switch{display:grid;grid-template-columns:repeat(2,1fr);justify-self:center;width:max-content}
span.flow-view-switch{display:block;font-size:var(--font-caption)}
.flow-view-switch :deep(.el-radio-button__inner){box-sizing:border-box;width:100%}
.flow-file-actions{gap:6px}.flow-file-actions>:first-child{margin-inline-start:auto}.flow-file-actions>*{flex:none}
.flow-file-actions>.el-select{flex:0 1 240px;min-width:145px}.flow-file-actions .el-button+.el-button{margin:0}

.flow-layout{min-height:280px}
.flow-layout{--flow-palette-seed:color-mix(in srgb,var(--accent) 80%,var(--chart-secondary));display:flex;height:var(--flow-workspace-height,max(430px,calc(100dvh - 172px)))}
.flow-workspace{display:flex;flex-direction:column;flex:1;min-width:0;min-height:0}
@container (max-width:960px){
  .flow-filebar{grid-template-columns:minmax(0,1fr) auto;gap:6px}
  .flow-file-actions{grid-column:1/-1;flex-wrap:wrap;justify-content:flex-end;row-gap:6px}
  .flow-file-actions>.el-select{flex:1 1 150px}
  .flow-file-actions>.el-button{padding-inline:8px}
}
@container (max-width:460px){
  .flow-file-info{grid-column:1/-1}
  .flow-view-switch{grid-column:1/-1;justify-self:start}
}
.flow-board{position:relative;isolation:isolate;display:grid;grid-template: auto minmax(0,1fr) / minmax(0,1fr);flex:1;min-height:0;min-width:0;overflow:clip;container-type:inline-size}
.flow-view-controls{grid-area:1/1;z-index:2;display:grid;grid-template-columns:minmax(0,1fr);align-items:start;padding:12px 12px 10px;pointer-events:none}
.flow-toolbar{pointer-events:auto}
.flow-toolbar{grid-area:1/1;justify-self:center;align-self:start}
.show-code .flow-toolbar{visibility:hidden}
.flow-pane{position:relative;grid-area:1/1/3/2;display:grid;grid-template-rows:subgrid;min-width:0;min-height:0;transition:transform 240ms cubic-bezier(.22,.61,.36,1);overflow:clip}
.flow-graph-pane{transform:translateX(0)}.flow-code-pane{background:var(--surface);transform:translateX(100%)}
.show-code .flow-graph-pane{transform:translateX(-100%)}.show-code .flow-code-pane{transform:translateX(0)}
.flow-graph-pane :deep(.flow-surface){position:absolute;inset:0}
.flow-drawer-area{position:relative;grid-row:2;grid-column:1;min-height:0;display:flex;justify-content:flex-end;pointer-events:none;margin:0 10px 10px 0}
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
.flow-properties>header{container:flow-property-header / inline-size;flex:none;display:flex;align-items:center;gap:10px;padding:12px 14px 6px}
.category-icon{display:grid;flex:none;place-items:center;font-size:18px;height:34px;width:34px;border-radius:var(--radius);color:color-mix(in srgb,var(--color) 67%,var(--text));background:color-mix(in srgb,var(--color) 12%,var(--surface))}
.flow-property-name{flex:1;min-width:0}
.flow-property-name small{display:block;font-size:11px;color:var(--muted);margin-bottom:2px}
.property-tabs{display:flex;gap:18px;padding:0 14px;border-bottom:1px solid var(--border);flex:none}
.property-tabs button{padding:9px 0;cursor:pointer;font:inherit;font-size:13px;color:var(--muted);background:transparent;border:0;border-bottom:2px solid transparent}
.property-tabs button[aria-pressed=true]{border-color:var(--accent-text);color:var(--accent-text);font-weight:600}
.property-tabs button:hover{color:var(--accent-text)}
.property-tabs i{display:inline-block;width:6px;height:6px;border-radius:50%;margin-left:5px;vertical-align:middle;background:var(--el-color-success)}
.purpose,.output-note,.result-notice{line-height:1.6;color:var(--muted);margin:0 0 10px;overflow-wrap:anywhere}
.node-error{color:var(--danger);overflow-wrap:anywhere}
.output-note,.result-notice{padding:8px 10px;border-radius:var(--radius);background:var(--soft);margin-bottom:14px}
.output-note{display:flex;flex-wrap:wrap;gap:4px 8px;justify-content:space-between;align-items:center}
.flow-property-body :deep(.node-result){margin-bottom:16px}
.flow-properties h3{flex:1;min-width:0;margin:0;font-size:var(--font-title);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.flow-property-actions{display:flex;flex:none;align-items:center;gap:6px}
.flow-property-actions .el-button{margin:0;padding-inline:8px}.flow-property-actions .el-button.is-link{padding-inline:2px}
@container flow-property-header (max-width:290px){
  .flow-property-actions .el-button:not(.is-link){width:var(--control-height-small,28px);padding-inline:0}
  .flow-property-actions :deep(.el-button:not(.is-link)>span){display:none}
}
.flow-property-body :deep(.flow-section-title){color:var(--accent-text)}
.flow-property-body{
  --font-body:max(13px,var(--font-caption));
  --el-font-size-base:var(--font-body);
  flex:1;min-height:0;overflow:auto;overscroll-behavior:contain;padding:12px 14px;font-size:var(--font-body)
}
/* 部分控件按组件尺寸固定字号，面板内的值与字段标签使用同一主题字号。 */
.flow-property-body :deep(:is(.el-select__wrapper,.el-select__input,.el-input,.el-textarea,.el-checkbox__label,
  .el-radio__label,.el-radio-button__inner,.el-switch__label,.el-form-item__label,.el-form-item__content,.el-button,.el-tag)){
  font-size:var(--font-body)
}
.flow-run{padding:10px 14px;margin:0;border:0}
.flow-status{display:flex;align-items:center;flex-wrap:wrap;gap:8px 16px}.flow-error{color:var(--danger)}
.flow-code{grid-row:1/-1;min-width:0;min-height:0;overflow:hidden}
.flow-draft-status{display:inline-flex;align-items:center;gap:8px}
@container(max-width:540px){.flow-layout{min-height:420px;flex-direction:column;height:var(--flow-workspace-height,max(560px,70dvh))}}
</style>
