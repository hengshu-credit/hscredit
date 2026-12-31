<script setup>
import TableFrame from './components/TableFrame.vue'
import {addFields} from './field-selection'
import FieldSelect from "./components/FieldSelect.vue"
import SamplePlan from './components/SamplePlan.vue'
import {provideDatasetLabels} from './dataset-labels'
import {useSamplePlan} from './sample-plan'
import TargetConfig from './components/TargetConfig.vue'
import TargetStatistics from './components/TargetStatistics.vue'
import {useTargetConfig} from './target-config'
import {computed,defineAsyncComponent,onMounted,onBeforeUnmount,provide,reactive,ref,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {windowMessageBox} from './window-message-box'
import {Coin,DataLine,Filter,Cpu,DocumentChecked,Share,Cloudy,Calendar,FolderOpened,DataAnalysis,Setting,InfoFilled,Upload,ArrowRight,Refresh,List,Operation,Notebook,Tickets,CircleCheck} from '@element-plus/icons-vue'
import TianshuAiLogo from './components/TianshuAiLogo.vue'
import {api} from './api'
import {useExploration,useFieldPreview,runningStatuses} from './exploration'
import {defaultGroupTime} from './explore-fields'
import {chosenFormat,columnKind,fieldChoices,pairChoices} from './explore-formats'
import {THEME_KEY,normalizeTheme,applyTheme} from './theme'
import ThemeSettings from './components/ThemeSettings.vue'
import AssistantHost from './components/AssistantHost.vue'
import JupyterLab from './components/JupyterLab.vue'
import {assistantSource} from './assistant-navigation'
import DatasetCorrelation from './components/DatasetCorrelation.vue'
import TaskCenter from './components/TaskCenter.vue'
import TaskDetail from './components/TaskDetail.vue'
import {flowReportUrl, flowReturnUrl, taskModule, taskModules, taskUrl} from './task-center'
import PlatformSidebar from './components/PlatformSidebar.vue'
import {SIDEBAR_MIN_WIDTH,SIDEBAR_COMPACT_THRESHOLD,clampSidebarWidth} from './layout'
import PlatformFooter from './components/PlatformFooter.vue'
import DatasetProcessing from './components/DatasetProcessing.vue'
import DatasetSplit from './components/DatasetSplit.vue'
import DatasetImport from './components/DatasetImport.vue'
import {useFieldLabels} from './use-field-labels'
import DatasetDictionary from './components/DatasetDictionary.vue'
import DatasetTarget from './components/DatasetTarget.vue'
import DeferredPanel from './components/DeferredPanel.vue'
import DatasetSummary from './components/DatasetSummary.vue'
import {assetHierarchy,datasetHierarchy} from './split-editor'
import DatasetPreview from './components/DatasetPreview.vue'
import './processing.css'
import StrategyWorkbench from './components/StrategyWorkbench.vue'
import ModelWorkbench from './components/ModelWorkbench.vue'
import ServiceWorkbench from './components/ServiceWorkbench.vue'
import OptionalParameters from './components/OptionalParameters.vue'
import {scopeOptions} from './parameter-overrides'
import {workflowDefaults,workflowSpecs} from './workflow-parameters'
import {matchesJob} from './job-config'
import InteractionExplorer from './components/InteractionExplorer.vue'
import ExploreFieldStatistics from './components/ExploreFieldStatistics.vue'
import ExploreBinning from './components/ExploreBinning.vue'
import ExploreAxisSettings from './components/ExploreAxisSettings.vue'
import ExploreFieldBoard from './components/ExploreFieldBoard.vue'
import BatchResultPicker from './components/BatchResultPicker.vue'
import TaskRunBar from './components/TaskRunBar.vue'
import WorkbookReport from './components/WorkbookReport.vue'
import {submitDatasetRuns} from './dataset-runs'
import {datasetDraftKey,readDraft,writeDraft} from './form-drafts'

const FlowWorkbench=defineAsyncComponent(()=>import('./components/FlowWorkbench.vue'))
const FlowLibrary=defineAsyncComponent(()=>import('./components/FlowLibrary.vue'))
const flowSection=ref(''), savedFlowId=ref('')
const libraryRunId=ref(''), reportOrigin=ref('#flow'), reportId=ref(''), resumeCanvas=ref(false)
const flowJobId=ref(''), serviceSource=ref(null)
const assistantOpen=ref(false),assistantSpace=ref(0),businessSource=ref(assistantSource(location.hash))
const labOpened=ref(false),snippetsOpen=ref(false)
watch(assistantOpen,open=>{if(open)snippetsOpen.value=false})
function toggleSnippets(){
  snippetsOpen.value=!snippetsOpen.value
  if(snippetsOpen.value)assistantOpen.value=false
}
const topbar=ref(null)
const recentPages=ref([businessSource.value])
const referenceTarget=ref(null)
const referenceTab=id=>referenceTarget.value?.hash==='#'+id?referenceTarget.value.tab:''
const menus=[
  {id:'ai',name:'AI 工作台',icon:TianshuAiLogo},
  {id:'datasets',name:'数据管理',icon:Coin,desc:'统一管理分析数据，建立可复用的风控数据资产。'},
  {id:'explore',name:'数据探索',icon:DataLine,desc:'从分布、缺失与相关性出发，理解每一个变量。'},
  {id:'jupyter',name:'JupyterLab',icon:Notebook,desc:'在 Python 笔记本中读取和分析平台数据集。'},
  {id:'strategy',name:'策略挖掘',icon:Filter,desc:'探索变量分箱与高风险规则，形成可检验的策略假设。'},
  {id:'model',name:'模型构建',icon:Cpu,desc:'训练模型，比较效果与解释预测。'},
  {id:'third_party',name:'三方测试',icon:DocumentChecked,desc:'评估三方变量价值，生成自动特征分析报告。'},
  {id:'flow',name:'流程画布',icon:Share,desc:'配置并运行模型与策略评估流程。'},
  {id:'services',name:'PaaS 服务',icon:Cloudy,desc:'发布模型与规则 API。'},
  {id:'tasks',name:'任务管理',icon:Calendar},
]
const modelTab=ref(readDraft('model-tab')==='compare'?'compare':'experiment'), page=ref('datasets')
const visibleModelTab=computed(()=>referenceTab('model')||modelTab.value)
watch(modelTab, value=>writeDraft('model-tab',value))
const centerModule=ref('explore'), detailId=ref(''), thirdJobId=ref('')
const visibleTaskModule=computed(()=>referenceTarget.value?.hash?.startsWith('#tasks/')?referenceTarget.value.hash.split('/')[1]:centerModule.value)
const current=computed(()=>menus.find(m=>m.id===page.value)),datasets=ref([]),jobs=ref([]),catalog=ref({models:{}}),datasetId=ref(''),busy=ref(false),error=ref(''),drawer=ref(false)
provide('platformJobs',jobs)
const strategyContext=ref('strategy')
const sampleContext=computed(()=>page.value==='strategy'?strategyContext.value:page.value==='explore'?'summary':page.value)
const datasetTree=computed(()=>datasetHierarchy(datasets.value))
const assetTree=computed(()=>assetHierarchy(datasetTree.value))
const {datasetLabel,jobDatasetLabel}=provideDatasetLabels(assetTree)
const samplePlan=useSamplePlan(datasets,datasetId,sampleContext,assetTree,datasetLabel)
const runDatasets=computed(()=>samplePlan.runDatasets)
const lastDataset=readDraft('primary-dataset')
let explicitlyEmpty=lastDataset===''
function selectPrimary(id){explicitlyEmpty=!id;datasetId.value=id||''}
watch(datasetId,id=>writeDraft('primary-dataset',id))
let saved;try{saved=JSON.parse(localStorage.getItem(THEME_KEY)||'{}')}catch{saved={}}
const theme=reactive(normalizeTheme(saved)),themeKey=computed(()=>JSON.stringify(theme)),systemTheme=matchMedia('(prefers-color-scheme: dark)')
// 业务工具栏和顶部导航都会换行。侧栏只在打开时跟随实际边框位置。
watch([assistantOpen,()=>theme.layout,()=>theme.fixedSidebar],([open,layout,fixed],_,onCleanup)=>{
  if(!open)return
  const header=topbar.value,style=header.parentElement.style
  const nav=layout==='top'&&document.getElementById('platform-sidebar')
  const align=()=>{
    const height=header.getBoundingClientRect().height
    const offset=nav?Math.max(0,nav.getBoundingClientRect().bottom):0
    style.setProperty('--assistant-header-height',height+'px')
    style.setProperty('--assistant-nav-offset',offset+'px')
  }
  const observer=new ResizeObserver(align)
  observer.observe(header,{box:'border-box'})
  if(nav)observer.observe(nav,{box:'border-box'})
  if(nav&&!fixed)window.addEventListener('scroll',align,{passive:true})
  onCleanup(()=>{observer.disconnect();window.removeEventListener('scroll',align)})
},{flush:'post'})
let savedTheme=normalizeTheme(saved)
provide('platformTheme',theme)
function persistTheme(){try{localStorage.setItem(THEME_KEY,JSON.stringify(theme));return true}catch{ElMessage.warning('浏览器无法保存主题，本次设置仍然生效');return false}}
watch(theme,()=>{applyTheme(theme);if(!drawer.value){savedTheme=normalizeTheme(theme);persistTheme()}},{deep:true,immediate:true})
function openTheme(){noteOpen.value=false;savedTheme=normalizeTheme(theme);drawer.value=true}
function cancelTheme(){Object.assign(theme,savedTheme);drawer.value=false}
function saveTheme(){savedTheme=normalizeTheme(theme);const saved=persistTheme();drawer.value=false;if(saved)ElMessage.success('主题已保存')}
const compactQuery=matchMedia('(max-width: 800px)'),compact=ref(compactQuery.matches)
const sidebarPreview=ref(null),mobileSidebarOpen=ref(false),noteOpen=ref(false)
const sidebarWidth=computed(()=>compact.value?(mobileSidebarOpen.value?theme.sidebarExpandedWidth:SIDEBAR_MIN_WIDTH):(sidebarPreview.value??theme.sidebarWidth))
const sidebarCollapsed=computed(()=>theme.layout==='left'&&sidebarWidth.value<SIDEBAR_COMPACT_THRESHOLD)
function resizeSidebar(width){
  const next=clampSidebarWidth(width)
  Object.assign(theme,{sidebarWidth:next,collapsed:next<SIDEBAR_COMPACT_THRESHOLD,...(next>=SIDEBAR_COMPACT_THRESHOLD?{sidebarExpandedWidth:next}:{})})
  sidebarPreview.value=null
}
function toggleSidebar(){noteOpen.value=false;if(compact.value)mobileSidebarOpen.value=!mobileSidebarOpen.value;else resizeSidebar(sidebarCollapsed.value?theme.sidebarExpandedWidth:SIDEBAR_MIN_WIDTH)}
function navigate(id){location.hash=id==='tasks'?taskUrl(centerModule.value):id;mobileSidebarOpen.value=false}
function openCenter(module,id){location.hash=taskUrl(module,id)}
function openFlowReport(job){location.hash=flowReportUrl(job.id,location.hash)}
function onCompact(){noteOpen.value=false;compact.value=compactQuery.matches;mobileSidebarOpen.value=false;sidebarPreview.value=null}
compactQuery.addEventListener('change',onCompact)
function onSystemTheme(){applyTheme(theme)}
systemTheme.addEventListener('change',onSystemTheme)
function onHash(){
  const [path,query]=location.hash.slice(1).split('?')
  const [id,module,jobId]=path.split('/')
  resumeCanvas.value=flowSection.value==='report' && location.hash===reportOrigin.value
  reportId.value=id==='flow' && module==='report' ? jobId : ''
  reportOrigin.value=flowReturnUrl(new URLSearchParams(query).get('from'))
  noteOpen.value=false
  error.value=''
  serviceSource.value=id==='services'&&module&&jobId?{job:module,file:jobId}:null
  const flowRoute=id==='flow'?(module||'library'):''
  flowSection.value=['library','saved','new','editor','report'].includes(flowRoute)?flowRoute:''
  flowJobId.value=flowSection.value?'':flowRoute
  savedFlowId.value=flowSection.value==='saved'?(jobId||''):''
  if(id==='compare'&&!referenceTarget.value)modelTab.value='compare'
  page.value=id==='compare'?'model':menus.some(m=>m.id===id)?id:'datasets'
  if(page.value==='jupyter')labOpened.value=true
  if(page.value==='ai')assistantOpen.value=false
  else if(location.hash!==referenceTarget.value?.hash){
    businessSource.value=assistantSource(location.hash)
    recentPages.value=[businessSource.value,...recentPages.value.filter(hash=>hash!==businessSource.value)].slice(0,6)
  }
  if(page.value==='tasks'){
    if(location.hash!==referenceTarget.value?.hash)centerModule.value=Object.hasOwn(taskModules,module)?module:'explore'
    detailId.value=jobId||''
  }
}
onHash()
window.addEventListener('hashchange',onHash)
const selected=computed(()=>datasets.value.find(d=>d.id===datasetId.value)),columns=computed(()=>selected.value?.columns||[])
provide('fieldPickerDataset',selected)
provide('platformDatasets',datasets)
const {fieldLabel}=useFieldLabels(undefined,()=>selected.value)
const numeric=computed(()=>columns.value.filter(c=>c.kind==='numeric')),dates=computed(()=>columns.value.filter(c=>c.kind==='date'))
const explorePending=ref(false),reportPending=ref(false)
const reportTarget=useTargetConfig(()=>selected.value,'report',{page:true})
const summaryTarget=useTargetConfig(()=>selected.value,'explore',{page:true})
const newReportForm=()=>({features:[],library_params:{},...workflowDefaults(catalog.value.parameters,'third_party')})
const form=reactive(newReportForm())
const availableFeatures=columns
function selectAllFeatures(){
  form.features=addFields(form.features,availableFeatures.value.map(c=>c.name)).names
}
watch(()=>reportTarget.sources.slice(),(names,old)=>{form.features=form.features.filter(c=>!names.includes(c)||old.includes(c))},{flush:'sync'})
const summaryParams=ref({})
const axes=ref([]),chartGroup=ref(''),groupTime=ref(null),histBins=ref(20),timeFreq=ref('M')
const formats=reactive(new Map()),pairFormats=reactive(new Map())
const axisSettings=reactive(new Map())
const axisOptions=computed(()=>Object.fromEntries(axes.value.flatMap(field=>{
  const options=axisSettings.get(field)||{}
  const params=Object.fromEntries(['bins','freq','top_n'].filter(key=>options[key]!=null).map(key=>[key,options[key]]))
  return Object.keys(params).length?[[field,params]]:[]
})))
const exploreOptions=computed(()=>workflowSpecs(catalog.value.parameters,'explore'))
function applyExploreOptions(values){
  if(values.bins!=null)histBins.value=values.bins
  if(values.freq)timeFreq.value=values.freq
}
function setExploreFields(next){
  axes.value=next.axes
  if(next.group!==chartGroup.value)groupTime.value=defaultGroupTime(columns.value,next.group)
  chartGroup.value=next.group
}
function kindOf(name){
  return fieldView.value?.interaction.axes.find(a=>a.name===name)?.kind||columnKind(columns.value.find(c=>c.name===name))
}
const formatsFor=name=>fieldChoices(kindOf(name))
const combinations=computed(()=>axes.value.flatMap((x,i)=>axes.value.slice(i+1).map(y=>({key:JSON.stringify([x,y]),name:fieldLabel(x)+' × '+fieldLabel(y),choices:pairChoices([kindOf(x),kindOf(y)])}))))
const stoppingJobs=ref([])
const exploreConfig=computed(()=>({dataset_id:datasetId.value,dataset_revision:selected.value?.revision||1,workflow:true,axis_options:axisOptions.value,library_params:summaryParams.value,features:axes.value,feature:axes.value[0]||null,group:chartGroup.value||null,group_time:groupTime.value,bins:histBins.value??20,freq:timeFreq.value||'M',...summaryTarget.payload,...(sampleContext.value==='summary'?samplePlan.payload:{})}))
const {eda,loading:edaLoading,following:followingExplore,runningCurrentConfig,jobId:exploreJobId,trackingKey:exploreTrackingKey,currentJob:exploreJob,view:viewExploreJob,chartsCurrent,load:submitExplore,settle,reset:resetExplore}=useExploration({config:exploreConfig,runDatasets,jobDatasetLabel,api,refresh,clearError:()=>{error.value=''},onError:message=>{error.value=message;ElMessage.error(message)}})
const previewRequest=computed(()=>{
  if(page.value!=='explore'||!selected.value||!axes.value.length)return null
  const {dataset_id,dataset_revision,features,group,group_time,bins,freq}=exploreConfig.value
  return {path:`/datasets/${dataset_id}/explore-preview`,datasetId:dataset_id,name:datasetLabel(selected.value),body:{revision:dataset_revision,features,group,group_time,bins,freq,axis_options:axisOptions.value,library_params:summaryParams.value,labels:summaryTarget.error?{}:summaryTarget.payload}}
})
const completedView=computed(()=>chartsCurrent.value&&eda.value?.interaction?eda.value:null)
const {view:fieldView,loading:previewLoading,error:previewError,retry:previewRetry}=useFieldPreview({request:previewRequest,completed:completedView,api})
function loadExplore(){if(!explorePending.value&&axes.value.length&&!summaryTarget.error)return submitExplore()}
const settleExplore=()=>settle(jobs.value)
const analysisKey=computed(()=>selected.value && datasetDraftKey(selected.value,'analysis'))
watch(analysisKey,key=>{
  summaryParams.value={};Object.assign(form,newReportForm());noteOpen.value=false;thirdJobId.value='';resetExplore();timeFreq.value='M';histBins.value=20
  form.date=selected.value?.default_date||dates.value[0]?.name||null;form.amount=selected.value?.default_amount||null
  form.features=selected.value?.default_features?.filter(c=>!reportTarget.sources.includes(c))||columns.value.filter(c=>!reportTarget.sources.includes(c.name)).map(c=>c.name).slice(0,30)
  axes.value=[numeric.value.find(c=>form.features.includes(c.name))?.name||columns.value[0]?.name].filter(Boolean)
  chartGroup.value='';formats.clear();pairFormats.clear();axisSettings.clear()
  const draft=key && readDraft(key)
  groupTime.value=draft?.groupTime??null
  if (draft) {
    reportTarget.restore(draft.reportTarget)
    summaryTarget.restore(draft.summaryTarget)
    Object.assign(form,draft.form)
    axes.value=draft.axes
    chartGroup.value=draft.group
    for(const [name,value] of draft.axisSettings||[])axisSettings.set(name,value)
    histBins.value=draft.bins
    timeFreq.value=draft.freq
    summaryParams.value=draft.summaryParams
    for(const [name,value] of draft.formats) formats.set(name,value)
    for(const [name,value] of draft.pairFormats) pairFormats.set(name,value)
  }
  if(key){
    thirdJobId.value=readDraft(key+'/third-result') || ''
    const saved=readDraft(key+'/explore-result')
    const previous=jobs.value.find(row=>row.id===saved?.id && row.kind==='explore')
    if(previous)viewExploreJob(previous,saved.trackingKey)
  }
  if(page.value==='datasets'&&datasetId.value)explicitlyEmpty=false
})
watch([exploreJobId,exploreTrackingKey],([id,trackingKey])=>{if(id && analysisKey.value)writeDraft(analysisKey.value+'/explore-result',{id,trackingKey})})
watch(thirdJobId,id=>{if(id && analysisKey.value)writeDraft(analysisKey.value+'/third-result',id)})
watch(()=>({form,reportTarget:reportTarget.saved,summaryTarget:summaryTarget.saved,axes:axes.value,group:chartGroup.value,groupTime:groupTime.value,bins:histBins.value,freq:timeFreq.value,summaryParams:summaryParams.value,axisSettings:[...axisSettings],formats:[...formats],pairFormats:[...pairFormats]}),
  draft=>{if(analysisKey.value) writeDraft(analysisKey.value,draft)}, {deep:true,flush:'post'})
async function guard(fn){try{error.value='';return await fn()}catch(e){error.value=e.message;ElMessage.error(e.message)}}
async function refresh(){await guard(async()=>{
  const [d,j]=await Promise.all([api('/datasets'),api('/jobs')])
  datasets.value=d;jobs.value=j
  const available=new Set(d.map(item=>item.id))
  if(!available.has(datasetId.value)&&!explicitlyEmpty){
    datasetId.value=(!datasetId.value && available.has(lastDataset) ? lastDataset : d.find(item=>!item.parent_id)?.id)||d[0]?.id||''
  }
})}
async function stopJob(row){
  if(stoppingJobs.value.includes(row.id))return
  stoppingJobs.value.push(row.id)
  await guard(async()=>{const job=await api(`/jobs/${row.id}/stop`,{method:'POST'});ElMessage.info(job.status==='成功'?'任务已完成':job.message);await refresh();await settleExplore()})
  stoppingJobs.value=stoppingJobs.value.filter(id=>id!==row.id)
}

const splitOpen=ref(false),splitDataset=ref(null),splitPlanId=ref(''),splitOutput=ref(null)
const splitSources=computed(()=>new Set(datasets.value.filter(d=>d.splitting?.plan_id).map(d=>d.parent_id)))
function splitLabel(row){return row.parent_id||splitSources.value.has(row.id)?'更新划分':'划分'}
const assetTable=ref(null)
const targetDataset=ref(null)
const assetTarget=useTargetConfig(()=>selected.value,'training')
function openDatasetTarget(row){
  selectPrimary(row.id)
  targetDataset.value=row
}
async function targetSaved(){
  targetDataset.value=null
  await refresh()
}
const dictionaryDataset=ref(null)
function openDictionary(row){
  selectPrimary(row.id)
  dictionaryDataset.value=row
}
function dictionarySaved(changes){
  const {id}=dictionaryDataset.value
  datasets.value=datasets.value.map(d=>d.id===id?{...d,...changes}:d)
  dictionaryDataset.value=null
  ElMessage.success(`数据字典已保存，共 ${changes.dictionary.length} 个字段`)
}
function clickAsset(row){
  if(!row.isGroup)datasetId.value=row.id
}
function toggleAssetBranch(row,column,event){
  if(row.children.length&&!event.target.closest('button'))assetTable.value.toggleRowExpansion(row)
}
function openSplit(row,planId='',output=null){
  splitDataset.value=row
  splitPlanId.value=row.group_path?row.splitting.plan_id:planId
  splitOutput.value=output
  splitOpen.value=true
}
function editSplit(row){
  if(!row.parent_id||row.group_path)return openSplit(row)
  const source=datasets.value.find(d=>d.id===row.parent_id)
  if(source)openSplit(source,row.splitting.plan_id,row.isGroup?null:row)
  else ElMessage.error('找不到划分来源，请刷新数据资产')
}
async function splitSaved(rows){
  const previous=splitOutput.value||splitDataset.value
  await refresh()
  datasetId.value=previous?.parent_id&&datasets.value.some(d=>d.id===previous.id)?previous.id:rows[0].id
}
const copyingId=ref('')
async function copyAndSplit(row){
  if(copyingId.value)return
  copyingId.value=row.id
  try{
    await guard(async()=>{
      const copy=await api(`/datasets/${row.id}/copy`,{method:'POST',body:JSON.stringify({expected_revision:row.revision||1})})
      datasets.value=[copy,...datasets.value.filter(d=>d.id!==copy.id)]
      datasetId.value=copy.id
      openSplit(copy)
      ElMessage.success(`已创建「${copy.name}」`)
    })
  }finally{copyingId.value=''}
}
async function removeSplit(row){
  const {plan_id,plan_revision}=row.splitting
  const names=datasets.value.filter(d=>d.splitting?.plan_id===plan_id).map(datasetLabel)
  try{
    await windowMessageBox.confirm(`移除该方案及 ${names.length} 个子集（${names.join('、')}）？`,'删除划分方案',{confirmButtonText:'删除方案',cancelButtonText:'取消',type:'warning'})
  }catch{return}
  await guard(async()=>{
    await api(`/datasets/${row.parent_id}/split-plans/${plan_id}?plan_revision=${plan_revision}`,{method:'DELETE'})
    datasetId.value=row.parent_id
    await refresh()
  })
}
const processingOpen=ref(false),processingDataset=ref(null)
function openProcessing(row){processingDataset.value=row;processingOpen.value=true}
async function processingSaved(row){datasets.value=datasets.value.some(d=>d.id===row.id)?datasets.value.map(d=>d.id===row.id?row:d):[row,...datasets.value];datasetId.value=row.id;await refresh()}
const uploadOpen=ref(false)
const demoLoading=ref(false)
async function importDemo(full=false){
  demoLoading.value=true
  await guard(async()=>{
    const d=await api(full?'/flow/sources/builtin/hscredit_full':'/datasets/demo',{method:'POST'})
    await refresh()
    datasetId.value=d.id
    ElMessage.success(`已加载 ${d.rows.toLocaleString()} 行、${d.columns.length.toLocaleString()} 列（含衍生标签）`)
  })
  demoLoading.value=false
}
function datasetImported(dataset){
  datasets.value=[dataset,...datasets.value.filter(row=>row.id!==dataset.id)]
  selectPrimary(dataset.id)
  ElMessage.success(`已导入「${dataset.name}」，共 ${dataset.rows.toLocaleString()} 行`)
}
async function renameDataset(row){try{const {value}=await windowMessageBox.prompt(`当前数据集「${datasetLabel(row)}」`,'重命名',{inputValue:row.name,inputValidator:v=>!!v.trim()||'名称不能为空',confirmButtonText:'保存',cancelButtonText:'取消'});await guard(async()=>{await api(`/datasets/${row.id}`,{method:'PATCH',body:JSON.stringify({name:value})});await refresh()})}catch{}}
async function deleteDataset(row){try{await windowMessageBox.confirm(`删除「${datasetLabel(row)}」及其数据文件？已生成的报告会保留。`,'删除数据集',{type:'warning',confirmButtonText:'删除',cancelButtonText:'取消'});await guard(async()=>{await api(`/datasets/${row.id}`,{method:'DELETE'});await refresh()})}catch{}}
const submitting=ref(false)
const activeJobs=computed(()=>jobs.value.filter(j=>runningStatuses.includes(j.status)))
const activeCount=computed(()=>activeJobs.value.length)
function showActiveTask(){
  const job=activeJobs.value.find(row=>row.status==='运行中')||activeJobs.value[0]
  if(job)openCenter(taskModule(job),job.id)
}
function registerJob(job){jobs.value=[job,...jobs.value.filter(j=>j.id!==job.id)]}
function updateFinishedJob(record){
  const row=jobs.value.find(job=>job.id===record.id)
  if(row&&runningStatuses.includes(row.status)){
    jobs.value=jobs.value.map(job=>job.id===record.id?record:job)
  }
}
provide('refreshTaskList',pollTasks)
const thirdConfig=computed(()=>({...form,...reportTarget.payload,kind:'third_party',include_target_features:form.features.some(c=>reportTarget.sources.includes(c)),dataset_id:datasetId.value,dataset_revision:selected.value?.revision||1}))
const thirdCurrent=computed(()=>!reportTarget.error&&matchesJob(jobs.value.find(j=>j.id===thirdJobId.value),thirdConfig.value,runDatasets.value))
async function submit(){if(reportPending.value)return;if(!datasetId.value||!form.features.length){ElMessage.warning('请选择数据集和分析特征');return}submitting.value=true;await guard(async()=>{
  if(reportTarget.error)throw new Error(reportTarget.error)
  const config=thirdConfig.value
  const created=await submitDatasetRuns(api,config,runDatasets.value)
  writeDraft(datasetDraftKey({id:config.dataset_id,revision:config.dataset_revision},'analysis')+'/third-result',created[0].id)
  if(datasetId.value===config.dataset_id && (selected.value?.revision||1)===config.dataset_revision)thirdJobId.value=created[0].id
  ElMessage.success(`已提交 ${created.length} 个三方测试任务`);await refresh()
});submitting.value=false}
const reportOptions=computed(()=>workflowSpecs(catalog.value.parameters,'third_party',columns.value))
let timer,polling=false
async function refreshCatalog(){
  await guard(async()=>{catalog.value=await api('/catalog')})
  await refresh()
}
window.addEventListener('hscredit-api-ready',refreshCatalog)
watch(page, value => {
  if (value==='tasks') guard(async()=>{jobs.value=await api('/jobs')})
})
async function pollTasks(){
  clearTimeout(timer)
  if(polling||document.hidden)return
  polling=true
  try{
    jobs.value=await api('/jobs')
    if(error.value.startsWith('状态刷新失败：'))error.value=''
    await settleExplore()
  }catch(e){error.value='状态刷新失败：'+e.message}
  finally{polling=false;schedulePoll()}
}
function schedulePoll(){
  clearTimeout(timer)
  if(!document.hidden)timer=setTimeout(pollTasks,activeCount.value||page.value==='tasks'?2500:10000)
}
watch(activeCount,schedulePoll)
onMounted(async()=>{
  busy.value=true;await refreshCatalog();busy.value=false
  document.addEventListener('visibilitychange',pollTasks)
  schedulePoll()
})
onBeforeUnmount(()=>{document.removeEventListener('visibilitychange',pollTasks);clearTimeout(timer);compactQuery.removeEventListener('change',onCompact);systemTheme.removeEventListener('change',onSystemTheme);window.removeEventListener('hashchange',onHash);window.removeEventListener('hscredit-api-ready',refreshCatalog)})
</script>

<template>
  <div class="shell" @keydown.esc="mobileSidebarOpen=false" :class="{'top-layout':theme.layout==='top',collapsed:sidebarCollapsed,'mobile-sidebar-open':compact&&mobileSidebarOpen,'services-layout':page==='services','ai-layout':page==='ai','jupyter-layout':page==='jupyter'}" :style="{'--sidebar-width':sidebarWidth+'px','--sidebar-space':(compact?64:sidebarWidth)+'px'}">
    <PlatformSidebar :menus="menus" :active="page" :width="sidebarWidth" :collapsed="sidebarCollapsed" :resizable="!compact&&theme.layout==='left'" :top="theme.layout==='top'" @navigate="navigate" @toggle="toggleSidebar" @resize="sidebarPreview=$event" @resize-end="resizeSidebar"/>
    <button v-if="compact&&mobileSidebarOpen&&theme.layout==='left'" class="sidebar-backdrop" aria-label="关闭导航" @click="mobileSidebarOpen=false"/>
    <div class="workspace" :style="{paddingRight:assistantSpace+'px'}">
      <header ref="topbar" class="topbar">
        <nav class="header-breadcrumb" aria-label="页面路径"><ol><li>
          <el-icon><TianshuAiLogo v-if="page==='ai'" animated/><component v-else :is="current.icon"/></el-icon>
          <h1>{{current.name}}</h1>
        </li></ol></nav>
        <div class="header-right">
          <el-button v-if="page==='flow'" :icon="FolderOpened" text @click="navigate(flowSection==='library'?'flow/editor':'flow')">{{flowSection==='library'?'继续编辑':'画布管理'}}</el-button>
          <el-button v-if="taskModules[page]" :icon="List" text @click="openCenter(page)">查看历史任务</el-button>
          <el-button v-if="page==='jupyter'" :icon="Tickets" :type="snippetsOpen?'primary':undefined" text :bg="snippetsOpen" aria-controls="jupyter-snippets" :aria-expanded="snippetsOpen" @click="toggleSnippets">代码片段</el-button>
          <el-button v-else-if="page!=='datasets'" :icon="Refresh" text @click="refresh">刷新任务</el-button>
          <el-button v-if="activeCount" :icon="List" text title="查看正在执行的任务" @click="showActiveTask">{{activeCount}} 个任务进行中</el-button>
          <span v-else class="workspace-status" role="status"><el-icon><CircleCheck/></el-icon>工作空间就绪</span>
          <el-button v-if="page!=='ai'" text :aria-expanded="assistantOpen" title="AI 助手 · Ctrl + J" @click="assistantOpen=!assistantOpen">
            <template #icon><TianshuAiLogo animated/></template>
            AI 助手
          </el-button>
          <el-button :icon="Setting" text @click="openTheme">主题配置</el-button>
        </div>
      </header>
      <main v-if="page!=='ai'&&page!=='jupyter'" v-loading="busy && page!=='explore'" :aria-label="current.name">
        <el-alert v-if="error" :title="error" type="error" show-icon closable @close="error=''" class="error-alert"/>
        <template v-if="page==='datasets'">
          <div class="stat-grid"><div class="stat-card"><span>已接入数据集</span><strong>{{datasetTree.length}}<small>个</small></strong><el-icon><Coin/></el-icon></div><div class="stat-card"><span>数据总量</span><strong>{{datasetTree.reduce((n,d)=>n+d.rows,0).toLocaleString()}}<small>行</small></strong><el-icon><DataAnalysis/></el-icon></div><div class="stat-card"><span>已完成分析</span><strong>{{jobs.filter(j=>j.status==='成功').length}}<small>次</small></strong><el-icon><DocumentChecked/></el-icon></div></div>
          <section class="panel">
            <div class="panel-heading asset-heading">
              <div class="panel-heading-tools">
                <h2>数据资产</h2>
                <span class="muted">CSV / Excel / Parquet / Pickle / 图 JSON / 数据库</span>
                <el-popover v-if="selected?.note" v-model:visible="noteOpen" placement="bottom-end" :width="compact?280:420" trigger="click">
                  <div class="popover-scroll">{{selected.note}}</div>
                  <WindowResizeHandle/>
                  <template #reference><el-button class="dataset-note-trigger" text :icon="InfoFilled">数据说明</el-button></template>
                </el-popover>
              </div>
              <div class="asset-actions">
                <el-dropdown :disabled="demoLoading" trigger="click" @command="mode=>importDemo(mode==='full')">
                  <el-button :loading="demoLoading">加载 hscredit 数据集 ▾</el-button>
                  <template #dropdown><el-dropdown-menu>
                    <el-dropdown-item command="full">全量字段（8,516 列，原表约 7.16 GiB）</el-dropdown-item>
                    <el-dropdown-item command="demo">演示字段（88 列）</el-dropdown-item>
                  </el-dropdown-menu></template>
                </el-dropdown>
                <el-button type="primary" :icon="Upload" @click="uploadOpen=true">导入数据集</el-button>
              </div>
            </div>
            <el-empty v-if="!datasets.length" description="导入第一份数据，开始风控分析"><el-button type="primary" @click="uploadOpen=true">导入数据集</el-button></el-empty>
            <TableFrame v-else :max-height="theme.table==='fixed'?420:''" v-slot="{tableSize}">
              <el-table v-bind="tableSize" ref="assetTable" data-assistant-assets :data="assetTree" default-expand-all :indent="24" stripe @row-click="clickAsset" @row-dblclick="toggleAssetBranch" row-key="id" :row-class-name="({row})=>row.id===datasetId?'current-row':''">
                <el-table-column label="数据集名称" class-name="dataset-name-cell" min-width="240"><template #default="{row}">
                  <span class="dataset-name" :class="{'dataset-group':row.isGroup||row.group_path}" :title="datasetLabel(row)+(row.children.length?' · 双击展开或折叠':'')"><el-icon><FolderOpened v-if="row.isGroup||row.group_path"/><Coin v-else/></el-icon><span>{{datasetLabel(row)}}</span><small v-if="row.kind==='graph'"> · 图</small></span>
                </template></el-table-column>
                <el-table-column prop="rows" label="样本量" width="96" sortable/>
                <el-table-column label="字段数" width="80"><template #default="{row}"><template v-if="!row.isGroup&&row.kind!=='graph'">{{row.columns.length}}</template></template></el-table-column>
                <el-table-column label="缺失比例" width="96"><template #default="{row}"><template v-if="!row.isGroup&&row.kind!=='graph'">{{(row.missing_rate*100).toFixed(2)}}%</template></template></el-table-column>
                <el-table-column label="导入时间" min-width="160"><template #default="{row}"><template v-if="!row.isGroup">{{new Date(row.created_at).toLocaleString()}}</template></template></el-table-column>
                <el-table-column label="数据字典" width="124"><template #default="{row}">
                  <el-button v-if="!row.isGroup&&row.kind!=='graph'" link type="primary" :icon="Notebook" :aria-label="'编辑'+datasetLabel(row)+'的数据字典'" title="查看或导入数据字典" @click.stop="openDictionary(row)">{{row.dictionary?.length||0}} / {{row.columns.length}}</el-button>
                </template></el-table-column>
                <el-table-column label="操作" width="310" :fixed="compact?undefined:'right'"><template #default="{row}">
                  <el-button v-if="row.kind!=='graph'&&(!row.isGroup||row.splitting)" link type="primary" :title="row.group_path?'编辑此分组，预览整体划分':row.parent_id?'修改所属划分方案':'配置或更新数据集划分'" @click.stop="editSplit(row)">{{splitLabel(row)}}</el-button>
                  <template v-if="!row.isGroup">
                    <el-button v-if="row.kind!=='graph'" link type="primary" :aria-label="'配置'+datasetLabel(row)+'的目标变量'" :title="row.target_source_id===row.id?'修改目标变量':row.target_source_id?'继承父级目标变量，点击单独配置':'配置默认目标变量'" @click.stop="openDatasetTarget(row)">目标变量</el-button>
                    <el-button v-if="row.parent_id&&!row.group_path" link type="primary" title="划分此子集" @click.stop="openSplit(row)">细分</el-button>
                    <el-button v-if="!row.parent_id&&row.kind!=='graph'" link type="primary" title="复制数据集并配置新划分" :loading="copyingId===row.id" :disabled="!!copyingId" @click.stop="copyAndSplit(row)">复制</el-button>
                    <el-button link type="primary" title="加工字段" @click.stop="openProcessing(row)">加工</el-button>
                    <el-button v-if="!row.group_path" link type="primary" title="修改数据集名称" @click.stop="renameDataset(row)">改名</el-button>
                    <el-button v-if="row.parent_id&&!row.group_path" link type="danger" title="删除所属划分方案" @click.stop="removeSplit(row)">删除</el-button>
                    <el-button v-else-if="!row.parent_id" link type="danger" title="删除数据集" @click.stop="deleteDataset(row)">删除</el-button>
                  </template>
                </template></el-table-column>
              </el-table>
            </TableFrame></section>
          <section v-if="selected?.target_definition" class="panel asset-targets">
            <header class="panel-heading">
              <h2>目标变量 <span class="muted">/ {{datasetLabel(selected)}}</span></h2>
              <span v-if="selected.target_source_id!==selected.id" class="muted">继承自 {{datasetLabel(selected.target_source_id)}}</span>
            </header>
            <TargetStatistics :config="assetTarget" :dataset="selected"/>
            <p v-if="assetTarget.error" role="alert">{{assetTarget.error}}</p>
          </section>
          <section v-if="selected?.graph" class="panel">
            <h2>{{datasetLabel(selected)}}</h2>
            <p>{{selected.graph.graph_type==='heterogeneous'?'异构图':'同构图'}} · {{selected.graph.nodes}} 个节点 · {{selected.graph.edges}} 条有向边 · {{selected.rows}} 个{{({node:'节点',edge:'边',subgraph:'子图',graph:'整图'})[selected.graph.task]}}标签</p>
            <el-button @click="navigate('flow/new?graph='+selected.id+'&revision='+selected.revision)">创建图建模流程</el-button>
          </section>
          <DatasetPreview v-else-if="selected" :key="`${selected.id}:${selected.revision||1}`" :dataset="selected" :theme-key="themeKey">
            <el-button :icon="Notebook" @click="openDictionary(selected)">数据字典</el-button>
            <el-button @click="editSplit(selected)">{{splitLabel(selected)}}</el-button>
            <el-button :icon="Operation" title="加工字段" @click="openProcessing(selected)">加工</el-button>
          </DatasetPreview>
          <template v-if="selected&&selected.kind!=='graph'">
            <DeferredPanel :key="`summary:${selected.id}:${selected.revision||1}`" label="字段概况">
              <DatasetSummary :dataset="selected" :config="assetTarget"/>
            </DeferredPanel>
            <DeferredPanel :key="`correlation:${selected.id}:${selected.revision||1}`" label="字段相关性">
              <DatasetCorrelation :dataset="selected" :theme-key="themeKey"/>
            </DeferredPanel>
          </template>
        </template>
        <FlowLibrary v-model:submitted-id="libraryRunId" v-else-if="page==='flow'&&flowSection==='library'" :jobs="jobs" :datasets="datasets" :compact="compact" :stopping="stoppingJobs" @created="registerJob" @stop="stopJob" @open="openFlowReport"/>
        <template v-else-if="page==='flow'&&flowSection==='report'">
          <a class="flow-report-back" :href="reportOrigin">← 返回{{['#flow','#flow/library'].includes(reportOrigin)?'画布管理':'流程画布'}}</a>
          <TaskDetail :key="reportId" :id="reportId" :jobs="jobs" :stopping="stoppingJobs" @stop="stopJob" @edit="job=>navigate('flow/'+job.id)"/>
        </template>
        <FlowWorkbench v-else-if="page==='flow'" :key="[flowSection,savedFlowId,flowJobId].join('/')" :resume-canvas="resumeCanvas" :saved-id="savedFlowId" :start-new="flowSection==='new'" :restore-id="flowJobId" :datasets="datasets" :models="catalog.models" :parameter-catalog="catalog.parameters" :jobs="jobs" :stopping="stoppingJobs" @created="refresh" @stop="stopJob" @open="openFlowReport"/>
        <TaskCenter v-else-if="page==='tasks'" :key="visibleTaskModule" :module="visibleTaskModule" :id="detailId" :jobs="jobs" :datasets="datasets" :catalog="catalog.models" :parameter-catalog="catalog.parameters" :stopping="stoppingJobs" :compact="compact" @stop="stopJob" @created="registerJob"/>
        <template v-else>
          <SamplePlan :compact="page==='explore'" v-if="page!=='services'" :context="sampleContext" :primary="datasetId" :plan="samplePlan" :tree="assetTree" @primary="selectPrimary"><el-popover v-if="selected?.note" v-model:visible="noteOpen" placement="bottom-end" :width="compact?280:420" trigger="click"><template #reference><el-button class="dataset-note-trigger" text :icon="InfoFilled">数据说明</el-button></template><div class="popover-scroll">{{selected.note}}</div><WindowResizeHandle/></el-popover><el-button link type="primary" @click="navigate('datasets')">管理数据集 <el-icon><ArrowRight/></el-icon></el-button></SamplePlan>
          <ServiceWorkbench v-if="page==='services'" :from-node="serviceSource" :dataset="selected" :datasets="datasets" :reference-tab="referenceTab('services')"/>
          <el-empty v-else-if="selected?.kind==='graph'" description="请在流程画布使用图数据集"><el-button @click="navigate('flow/new')">打开流程画布</el-button></el-empty>
          <p v-else-if="busy && page==='explore' && !selected" class="muted" role="status">正在读取数据集…</p>
          <el-empty v-else-if="!selected"  :description="datasets.length?'请选择用于本次分析的主样本':'请先导入数据集'"><el-button v-if="!datasets.length" type="primary" @click="navigate('datasets');uploadOpen=true">导入数据集</el-button></el-empty>
          <StrategyWorkbench :catalog="catalog.parameters" :sample-plan="samplePlan" @sample-context="strategyContext=$event" @created="registerJob" @settled="updateFinishedJob" :key="selected.id+':'+selected.revision" v-else-if="page==='strategy'" :dataset="selected" :datasets="datasets" :run-datasets="runDatasets" :reference-tab="referenceTab('strategy')"/>
          <template v-else-if="page==='model'"><el-tabs :model-value="visibleModelTab" @update:model-value="modelTab=$event" class="workbench-tabs"><el-tab-pane label="模型实验配置" name="experiment"/><el-tab-pane label="模型效果对比" name="compare"/></el-tabs>
            <ModelWorkbench :sample-plan="samplePlan" @created="registerJob" @settled="updateFinishedJob" :key="selected.id+':'+selected.revision+visibleModelTab" :dataset="selected" :datasets="datasets" :run-datasets="runDatasets" :catalog="catalog" :compare="visibleModelTab==='compare'"/>
          </template>
          <template v-else-if="page==='explore'">
            <ExploreFieldBoard :key="selected.id+':'+(selected.revision||1)" :columns="columns" :axes="axes" :group="chartGroup" v-model:group-time="groupTime" @change="setExploreFields">
              <template #format="{field}"><el-select class="compact-choice shelf-format" :aria-label="field+'的分析图形'" :model-value="chosenFormat(formatsFor(field),formats.get(field))" @update:model-value="formats.set(field,$event)" size="small" :empty-values="[null, undefined]"><el-option v-for="[id,label] in formatsFor(field)" :key="id" :value="id" :label="label"/></el-select>
                <ExploreAxisSettings :key="field" :field="field" :kind="kindOf(field)" :format="chosenFormat(formatsFor(field),formats.get(field))" :options="axisSettings.get(field)" :bins="histBins" :freq="timeFreq" @apply="axisSettings.set(field,$event)"/>
              </template>
              <template #combinations><div v-if="combinations.length" class="combination-formats"><strong>交叉图形</strong><label v-for="p in combinations" :key="p.key">{{p.name}} <el-select class="compact-choice" :aria-label="p.name+'的布局图形'" :model-value="chosenFormat(p.choices,pairFormats.get(p.key))" @update:model-value="pairFormats.set(p.key,$event)" size="small" :empty-values="[null, undefined]"><el-option v-for="[id,label] in p.choices" :key="id" :value="id" :label="label"/></el-select></label></div></template>
              <template #settings>
                <TargetConfig :config="summaryTarget" :dataset="selected"/>
                <OptionalParameters context="explore" @pending="explorePending=$event" :specs="exploreOptions" :values="exploreConfig" :extensions="scopeOptions(catalog.parameters,'explore')" v-model:overrides="summaryParams" @apply="applyExploreOptions"/>
              </template>
              <p v-if="previewError" role="alert">字段预览失败：{{previewError}} <el-button link @click="previewRetry++">重试</el-button></p>
              <div v-if="!fieldView&&!previewError" class="panel board-placeholder" role="status"><el-icon><DataAnalysis/></el-icon>{{previewLoading?'正在读取所选字段的分布…':'将字段放入分析位置后，在这里查看分布图。'}}</div>
              <InteractionExplorer v-if="fieldView&&!summaryTarget.error" :key="fieldView.job?.id||fieldView.source" :result="fieldView.interaction" :job="fieldView.job" :field-preview="fieldView.preview" :updating="previewLoading" :theme-key="themeKey" :formats="formats" :axis-settings="axisSettings" :pair-formats="pairFormats" @format="(name,value)=>formats.set(name,value)" @pair-format="(key,value)=>pairFormats.set(key,value)"/>
              <ExploreBinning v-if="fieldView?.binning&&!summaryTarget.error" :key="`binning:${fieldView.job?.id||fieldView.source}`" :data="fieldView.binning" :label-config="fieldView.job?.config||fieldView.preview?.body.labels" :theme-key="themeKey"/>
              <ExploreFieldStatistics v-if="fieldView&&!summaryTarget.error" :view="fieldView" :psi="exploreConfig.psi_dataset" :parameters="summaryParams"/>
              <TaskRunBar>
                <template #summary>{{runDatasets.length>1?runDatasets.length+' 份样本':datasetLabel(selected)}} · {{axes.length}} 个分析字段</template>
                <el-button v-if="followingExplore&&exploreJobId" @click="stopJob({id:exploreJobId})">停止</el-button>
                <el-button type="primary" :loading="runningCurrentConfig" :disabled="explorePending||!axes.length||!!summaryTarget.error" @click="loadExplore">运行分析</el-button>
              </TaskRunBar>
              <BatchResultPicker :job="exploreJob" @select="viewExploreJob"/>
              <TaskDetail v-if="followingExplore&&exploreJobId" :key="exploreJobId" :id="exploreJobId" :jobs="jobs" :stopping="stoppingJobs" embedded tracking live-only @open="job=>openCenter('explore',job.id)"/>
              <el-alert v-if="eda&&!chartsCurrent&&!edaLoading&&exploreJob?.status==='成功'" :title="axes.length?'配置已变更，点击「运行分析」生成当前报告。':'请先选择分析字段。'" type="info" :closable="false" class="explore-stale"/>
              <WorkbookReport v-if="chartsCurrent&&exploreJob?.status==='成功'" :key="exploreJob.id" :job="exploreJob" foldable/>
            </ExploreFieldBoard>
          </template>
          <template v-else>
            <section class="panel config-panel"><div class="panel-heading"><h2><el-icon><Operation/></el-icon> 三方评估配置</h2><el-tag effect="plain">字段随数据集联动</el-tag></div>
              <el-form @submit.prevent label-position="top">
                <TargetConfig :config="reportTarget" :dataset="selected"/>
                <div class="form-grid">
                  <el-form-item label="分析特征" class="full-width" required><div class="feature-field"><FieldSelect v-model="form.features" :fields="availableFeatures" multiple label="分析特征" placeholder="选择参与分析的字段"/><el-button @click="selectAllFeatures">全选</el-button><el-button @click="form.features=[]">清空</el-button></div><span class="form-help">已选择 {{form.features.length}} 个特征。标签来源默认不勾选，可手动选回。</span></el-form-item>
                </div>
                <OptionalParameters context="third_party" @pending="reportPending=$event" :key="selected.id+':'+selected.revision" :specs="reportOptions" :extensions="scopeOptions(catalog.parameters,'third_party')" v-model:overrides="form.library_params" :values="form" @change="(k,v)=>form[k]=v"/>
              </el-form>
            </section>
            <TaskRunBar>
              <template #summary>{{runDatasets.length>1?runDatasets.length+' 份样本':datasetLabel(selected)}} · {{form.features.length}} 个特征</template>
              <el-button type="primary" :loading="submitting" :disabled="reportPending||!form.features.length||!!reportTarget.error" @click="submit">生成三方测试报告 <el-icon><ArrowRight/></el-icon></el-button>
            </TaskRunBar>
          </template>
          <el-alert v-if="page==='third_party'&&thirdJobId&&!thirdCurrent" title="配置已变更，请重新生成三方测试报告。" type="info" :closable="false"/>
          <TaskDetail v-if="page==='third_party'&&thirdJobId&&thirdCurrent" embedded :key="thirdJobId" :id="thirdJobId" :jobs="jobs" :stopping="stoppingJobs" @stop="stopJob" @open="job=>openCenter('third_party',job.id)" @select="thirdJobId=$event.id"/>
        </template>
        <PlatformFooter/>
      </main>
      <!-- 首次访问才挂载。切换菜单时保留原 iframe 和未保存的单元格。 -->
      <JupyterLab v-if="labOpened" v-show="page==='jupyter'" v-model:snippets="snippetsOpen" :dataset="selected" @select="selectPrimary" @refresh="refresh"/>
      <AssistantHost v-model="assistantOpen" :full="page==='ai'" :source="businessSource" :model-tab="modelTab"
        :sidebar-width="theme.layout==='top'?0:sidebarWidth" :menus="menus" :recent="recentPages" @reference-target="referenceTarget=$event"
        @space="assistantSpace=$event"/>
      <PlatformFooter v-if="page==='ai'||page==='jupyter'"/>
    </div>
  </div>
  <DatasetSplit v-model="splitOpen" :dataset="splitDataset" :datasets="datasets" :plan-id="splitPlanId" :output-name="splitOutput?.name" @saved="splitSaved"/>
  <DatasetProcessing v-model="processingOpen" :dataset="processingDataset" :catalog="catalog.processing||{functions:[],operators:[]}" @saved="processingSaved"/>
  <DatasetImport v-model="uploadOpen" @imported="datasetImported"/>
  <DatasetTarget v-if="targetDataset" :dataset="targetDataset" :datasets="datasets" @close="targetDataset=null" @saved="targetSaved"/>
  <DatasetDictionary v-if="dictionaryDataset" :dataset="dictionaryDataset" @close="dictionaryDataset=null" @saved="dictionarySaved"/>
  <ThemeSettings v-model="drawer" :theme="theme" @preview="Object.assign(theme,$event)" @save="saveTheme" @cancel="cancelTheme"/>
</template>

<style scoped>
.asset-targets .muted{font-size:var(--font-caption);font-weight:400;overflow-wrap:anywhere}
.asset-targets .target-statistics{margin-bottom:0}
.asset-targets [role=alert]{color:var(--danger)}
.shell:is(.ai-layout,.jupyter-layout){height:100dvh;min-height:420px}
:is(.ai-layout,.jupyter-layout) .workspace{min-height:0}
:is(.ai-layout,.jupyter-layout) .page-footer{flex:none;margin:0;padding:8px 12px;background:var(--surface)}
</style>
