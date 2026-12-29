<script setup>
import {computed,inject,nextTick,onBeforeUnmount,onMounted,ref,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {Close,Connection,FolderOpened,FullScreen,Reading} from '@element-plus/icons-vue'
import TianshuAiLogo from './TianshuAiLogo.vue'
import {api} from '../api'
import {pageQuotes,pickQuotes} from '../assistant-context'
import {businessHash,contextQuote} from '../assistant-navigation'
import {canvasPrompt,matchingFlows,sourceCanvas} from '../assistant-flow'
import {dataKey,dataReference,useAssistantData} from '../assistant-data'
import {mentionCatalog} from '../assistant-mentions'
import {useDatasetLabels} from '../dataset-labels'
import {readDraft,writeDraft} from '../form-drafts'
import {windowMessageBox} from '../window-message-box'
import AssistantNative from './AssistantNative.vue'
import AssistantPages from './AssistantPages.vue'
import AssistantDataSource from './AssistantDataSource.vue'
import AssistantWorkspaceTools from './AssistantWorkspaceTools.vue'
import AssistantGuide from './AssistantGuide.vue'
import AssistantFiles from './AssistantFiles.vue'

const props=defineProps({
  modelValue:Boolean,full:Boolean,source:String,modelTab:String,sidebarWidth:Number,menus:Array,recent:Array,
})
const emit=defineEmits(['update:modelValue','manage','space','reference-target'])
const native=ref(null),session=ref(''),pages=ref(null)
const toolsOpen=ref(false),guideOpen=ref(false)
const files=ref(null),restarting=ref(false)
let plugin
function setSession(value){
  session.value=value
  if(value){
    plugin??=new AbortController()
    return
  }
  plugin?.abort()
  plugin=null
  revealChat()
  selection.value=''
  config.value=null
  loading.value=false
  loadError.value=''
}
function openFiles(pick){
  toolsOpen.value=false
  files.value?.open(pick)
}
async function restart(expected,draft){
  if(!plugin||restarting.value||busy.value)return
  const {signal}=plugin
  restarting.value=true
  try{
    await windowMessageBox.confirm('将重新启动本机的 AI 助手，所有窗口中正在生成的回复会中断。已保存的会话、工作区文件和平台分析任务会保留。','重启 DeepSeek Harness',
      {confirmButtonText:'重启',cancelButtonText:'取消',type:'warning',closeOnClickModal:false})
    if(!signal.aborted&&expected===session.value&&visible.value)await native.value.restart(draft)
  }catch(error){if(error instanceof Error)ElMessage.error(error.message)}
  finally{restarting.value=false}
}
const picking=ref(false),writing=ref(false),loading=ref(false),loadError=ref(''),config=ref(null)
const visible=computed(()=>(props.full||props.modelValue)&&!picking.value)
const busy=computed(()=>picking.value||writing.value)
const {datasetLabel}=useDatasetLabels()
const datasets=inject('platformDatasets')
const primary=inject('fieldPickerDataset')
const mentions=computed(()=>session.value?mentionCatalog({
  datasets:datasets.value,datasetLabel,current:primary.value?.id,
  menus:props.menus,source:props.source,recent:props.recent,
}):undefined)
const {dataset,selection}=useAssistantData(()=>datasets.value)
const savedCanvas=computed(()=>sourceCanvas(props.source))
const canQuote=computed(()=>!busy.value&&!!session.value)
const viewport=ref(document.documentElement.clientWidth)
const available=computed(()=>viewport.value-props.sidebarWidth)
const overlay=computed(()=>available.value<850)
async function load(){
  if(!plugin||loading.value)return
  const {signal}=plugin
  loading.value=true
  loadError.value=''
  try{
    const data=await api('/assistant',{signal})
    if(!signal.aborted)config.value=data
  }catch(error){if(!signal.aborted)loadError.value=error.message}
  finally{if(!signal.aborted)loading.value=false}
}
watch(toolsOpen,open=>{if(open&&!config.value)load()})
function openWorkspace(){location.hash='ai'}
function close(){toolsOpen.value=false;emit('update:modelValue',false)}
function toggle(){
  if(props.full)back()
  else emit('update:modelValue',!props.modelValue)
}
defineExpose({back})
function back(){
  emit('update:modelValue',true)
  location.hash=props.source
}
function shortcut(event){
  if(event.defaultPrevented||event.isComposing||busy.value)return
  if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='j'){
    event.preventDefault()
    if(!event.repeat)toggle()
  }
}
function manage(){close();emit('manage')}

// 业务工具仅按需打开，切换来源时保留原生会话和编辑器。
function measure(){viewport.value=document.documentElement.clientWidth}
function revealChat(){
  toolsOpen.value=false
  guideOpen.value=false
}
watch(visible,open=>{if(!open)revealChat()})
async function suggest(text,withData=false,mention){
  if(!canQuote.value||!visible.value)return
  revealChat()
  const {signal}=plugin
  const key=mention?.key||selection.value,expected=session.value
  const current=()=>!signal.aborted&&visible.value&&expected===session.value&&(!!mention||key===selection.value)
  writing.value=true
  try{
    await nextTick()
    if(!current())return
    if(withData){
      const find=()=>datasets.value.find(row=>dataKey(row)===key)
      const row=find()
      if(!row)return ElMessage.warning(mention?'数据集已更新，请重新选择。':'请先在分析工具中选择数据集。')
      const reference=await dataReference(row,(path,options)=>api(path,{...options,signal}))
      if(!current())return
      if(!find())return ElMessage.warning('数据集已更新，请重新选择。')
      const path=datasetLabel(row)
      const summary={title:path,body:(row.name||path)+' · 版本 '+(row.revision||1)+' · 仅本轮'}
      if(!await native.value.quote(reference,summary,expected,mention?.id))return
    }
    if(text&&current())await native.value.suggest(text,expected)
  }catch(error){if(!signal.aborted)ElMessage.error(error.message)}
  finally{writing.value=false}
}
async function citeSaved(){
  if(!canQuote.value)return
  const {signal}=plugin
  const key=selection.value,expected=session.value,source=props.source,hash=location.hash
  // 编辑器另存后可能通过 replaceState 改变地址，不能借用上次打开的画布编号。
  if(!props.full&&hash!==source)return ElMessage.warning('请从流程画布列表选择要引用的已保存版本。')
  writing.value=true
  try{
    const rows=await api('/flows',{signal})
    if(signal.aborted||key!==selection.value||source!==props.source||hash!==location.hash)return
    const row=matchingFlows(rows,dataset.value).find(item=>item.id===savedCanvas.value)
    if(!row)return ElMessage.warning('未找到匹配的已保存画布，请核对分析工具中的数据版本或刷新画布列表。')
    await windowMessageBox.confirm('将数据引用、画布编号和已保存版本 v'+row.revision+' 加入草稿。编辑器里的未保存更改不会被引用。','引用当前画布',
      {confirmButtonText:'加入草稿',cancelButtonText:'取消'})
    if(!signal.aborted&&key===selection.value&&expected===session.value&&source===props.source&&hash===location.hash)await suggest(canvasPrompt(row),true)
  }catch(error){if(!signal.aborted&&error instanceof Error)ElMessage.error(error.message)}
  finally{writing.value=false}
}

// 临时借用业务路由。保留用户实际访问的来源，下次返回侧栏时仍回到原页。
async function visit(hash,tab){
  if(location.hash!==hash){
    await new Promise(resolve=>{
      window.addEventListener('hashchange',resolve,{once:true})
      location.replace(hash)
    })
  }
  await nextTick()
  // 流程画布等页面按需加载，等业务控件实际挂载，不能只截取页头。
  const deadline=performance.now()+5000
  let mounted=false
  do{
    await new Promise(resolve=>requestAnimationFrame(resolve))
    if(hash==='#ai'||location.hash!==hash)return
    const main=document.querySelector('.workspace main:not(.el-loading-parent--relative)')
    if(tab&&['#strategy','#model','#services'].includes(hash)){
      if(main?.querySelector(':scope > .el-empty'))throw new Error('请先选择表格数据集，再引用这个页签。')
      if(main?.querySelector('.service-workbench > .no-service'))throw new Error('当前没有已发布的服务，无法打开服务页签。')
      if(!main?.querySelector('[role="tab"][aria-selected="true"][id="tab-'+tab+'"]'))continue
    }
    if(main?.querySelector(':scope > :not(.page-footer,.el-loading-mask,.error-alert)')){
      if(mounted)return
      mounted=true
    }
  }while(performance.now()<deadline)
  if(tab&&hash==='#services')throw new Error('未找到可用的服务页签，请先确认已发布服务。')
  throw new Error('业务页仍在加载，请稍后重试。')
}
function mention(target,id){
  if(target.key)return suggest('',true,{key:target.key,id})
  return capture('page',session.value,target,id)
}
async function capture(method,expected=session.value,chosen,mentionId){
  if(!canQuote.value||!visible.value)return
  const {signal}=plugin
  const original=location.hash,origin=props.full?'#ai':businessHash(original||'#datasets')
  if(!origin)return ElMessage.warning('请从业务页或 AI 工作台发起引用。')
  writing.value=true
  try{
    const choice=chosen||await pages.value.open(method)
    const target=choice?.hash
    if(!target||signal.aborted||location.hash!==original||session.value!==expected||!visible.value)return
    const source=target===origin?original:target
    let quotes
    picking.value=true
    emit('reference-target',choice)
    try{
      await visit(source,choice.tab)
      if(signal.aborted||location.hash!==source)return
      quotes=method==='pick'?await pickQuotes(signal):pageQuotes()
      if(location.hash!==source)return
    }finally{
      if(location.hash===source&&source!==original)await visit(origin)
    }
    if(signal.aborted||!quotes?.length||session.value!==expected)return
    picking.value=false
    revealChat()
    await nextTick()
    for(const data of quotes){
      if(signal.aborted||!visible.value||session.value!==expected)return
      const {text,summary}=contextQuote(data)
      if(!await native.value.quote(text,summary,expected,mentionId))return
    }
  }catch(error){if(!signal.aborted)ElMessage.error(error.message)}
  finally{
    emit('reference-target',null)
    picking.value=false
    writing.value=false
  }
}

const defaultWidth=496
const stored=readDraft('assistant-width')
const preferred=ref(Number.isFinite(stored)?stored:defaultWidth)
const maximum=computed(()=>Math.min(1080,overlay.value?viewport.value:available.value-460))
const minimum=computed(()=>Math.min(360,maximum.value))
const clamp=value=>Math.max(minimum.value,Math.min(maximum.value,Math.round(value)))
const width=computed(()=>clamp(preferred.value))
const reserve=computed(()=>visible.value&&!props.full&&!overlay.value?width.value:0)
watch(reserve,value=>emit('space',value))
function saveWidth(value){
  preferred.value=clamp(value)
  writeDraft('assistant-width',preferred.value)
}
let drag
function start(event){
  if(event.button!==0||drag)return
  event.currentTarget.focus({preventScroll:true})
  event.currentTarget.setPointerCapture(event.pointerId)
  drag={element:event.currentTarget,id:event.pointerId,x:event.clientX,width:width.value,previous:preferred.value}
  document.documentElement.classList.add('sidebar-resizing')
  window.addEventListener('blur',cancel)
}
function move(event){
  if(drag?.id===event.pointerId)preferred.value=clamp(drag.width+drag.x-event.clientX)
}
function finish(restore=false){
  if(!drag)return
  const {id,element,previous}=drag
  drag=null
  if(element.hasPointerCapture(id))element.releasePointerCapture(id)
  if(restore)preferred.value=previous
  else saveWidth(width.value)
  document.documentElement.classList.remove('sidebar-resizing')
  window.removeEventListener('blur',cancel)
}
function cancel(){finish(true)}
function resizeKey(event){
  if(event.key==='Escape'){cancel();return}
  const value={ArrowLeft:width.value+24,ArrowRight:width.value-24,Home:minimum.value,End:maximum.value}[event.key]
  if(value!==undefined){event.preventDefault();saveWidth(value)}
}
watch([visible,()=>props.full],cancel)
onMounted(()=>{
  window.addEventListener('resize',measure)
  window.addEventListener('keydown',shortcut)
})
onBeforeUnmount(()=>{
  cancel()
  plugin?.abort()
  window.removeEventListener('resize',measure)
  window.removeEventListener('keydown',shortcut)
})
</script>

<template>
  <section v-show="visible" class="assistant-host" :class="{'assistant-workbench':full,'assistant-side':!full}"
    :style="full?{}:{width:width+'px'}" :role="full?'main':'complementary'" :aria-label="full?'AI 工作台':'AI 助手'">
    <div v-if="!full" role="separator" aria-label="调整助手宽度" aria-orientation="vertical"
      :aria-valuemin="minimum" :aria-valuemax="maximum" :aria-valuenow="width" tabindex="0"
      class="assistant-resizer" title="拖拽调整宽度，双击恢复默认" @pointerdown.prevent="start" @pointermove="move"
      @pointerup="finish()" @pointercancel="cancel" @lostpointercapture="cancel" @keydown="resizeKey" @dblclick="saveWidth(defaultWidth)"/>
    <div v-if="!full" class="assistant-title">
      <h2><el-icon><TianshuAiLogo animated/></el-icon>AI 助手</h2>
      <el-button link :icon="FullScreen" @click="openWorkspace">在工作台打开</el-button>
      <el-button text :icon="Close" aria-label="关闭 AI 助手" @click="close"/>
    </div>
    <AssistantNative ref="native" :visible="visible" :full="full" :mentions="mentions"
      @ready="setSession" @pick="capture('pick',$event)" @pick-page="capture('pick',$event)" @page="capture('page',$event)" @mention="mention"
      @tools="toolsOpen=true" @guide="guideOpen=true" @files="openFiles" @restart="restart" @toggle="toggle"/>
  </section>
  <AssistantFiles v-if="session" ref="files"/>
  <el-drawer v-if="session" v-model="guideOpen" title="使用指南与示例" size="min(760px, 100vw)" append-to-body destroy-on-close class="assistant-tool-drawer">
    <AssistantGuide :source="source" :model-tab="modelTab" :busy="busy" :ready="!!session" @suggest="suggest" @back="revealChat"/>
    <WindowResizeHandle/>
  </el-drawer>
  <el-drawer v-if="session" v-model="toolsOpen" title="衡枢工具" size="420px" append-to-body destroy-on-close class="assistant-tool-drawer">
    <template #header="{titleId}">
      <strong :id="titleId">衡枢工具</strong>
      <el-button link :icon="FolderOpened" @click="openFiles()">工作区文件</el-button>
      <el-button link :icon="Reading" @click="toolsOpen=false;guideOpen=true">使用指南</el-button>
    </template>
    <p v-if="loadError" class="problem" role="alert">{{loadError}} <el-button link @click="load">重试</el-button></p>
    <AssistantWorkspaceTools :dataset="dataset" :config="config" :busy="busy" :ready="!!session" @suggest="suggest" @open="close">
      <AssistantDataSource v-model="selection" :busy="busy" :ready="!!session" @cite="suggest('',true)" @manage="manage"/>
      <el-button v-if="savedCanvas" link :icon="Connection" :disabled="!dataset||!canQuote"
        :title="dataset?'仅引用已保存版本':'请先选择画布的数据集'" @click="citeSaved">引用当前画布</el-button>
    </AssistantWorkspaceTools>
    <WindowResizeHandle/>
  </el-drawer>
  <AssistantPages v-if="session" ref="pages" :menus="menus" :source="source" :recent="recent"/>
</template>

<style scoped>
.assistant-host{display:flex;flex-direction:column;min-height:0;min-width:0;background:var(--surface);color:var(--text);container-type:inline-size}
.assistant-workbench{flex:1}
.assistant-side{position:fixed;inset:var(--assistant-nav-offset,0) 0 0 auto;z-index:25;max-width:100%;border-left:1px solid var(--border);box-shadow:-3px 0 12px var(--shadow)}
.assistant-resizer{position:absolute;left:-5px;top:0;bottom:0;width:10px;z-index:2;cursor:ew-resize;touch-action:none}
.assistant-resizer::before{position:absolute;content:'';top:calc(50% - 23px);left:3px;width:3px;height:46px;background:var(--border)}
.assistant-resizer:is(:hover,:focus-visible)::before{background:var(--accent-text)}
.assistant-title{height:var(--assistant-header-height,auto);gap:8px;padding:6px 12px}
.assistant-title h2{flex:1;margin:0}
.assistant-title .el-icon{color:var(--accent-text)}
.assistant-title .el-button{margin:0;font-size:var(--font-caption)}
.problem{margin:0;padding:6px 12px;color:var(--danger);overflow-wrap:anywhere}
:global(.assistant-tool-drawer.el-drawer){max-width:100vw}
:global(.assistant-tool-drawer .el-drawer__body){display:flex;flex-direction:column;padding:0;overflow:hidden}
:global(.assistant-tool-drawer .el-drawer__header){margin:0;padding:14px 16px;color:var(--text);border-bottom:1px solid var(--line-soft)}
</style>
