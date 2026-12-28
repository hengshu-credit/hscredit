<script setup>
import {computed,h,inject,nextTick,onBeforeUnmount,onMounted,provide,ref,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {Aim,ArrowLeft,Close,Connection,Document,FullScreen,Tools} from '@element-plus/icons-vue'
import TianshuAiLogo from './TianshuAiLogo.vue'
import {api} from '../api'
import {pageContext,pickContext} from '../assistant-context'
import {canvasPrompt,matchingFlows,sourceCanvas} from '../assistant-flow'
import {dataReference,useAssistantData} from '../assistant-data'
import {useDatasetLabels} from '../dataset-labels'
import {readDraft,writeDraft} from '../form-drafts'
import {windowMessageBox} from '../window-message-box'
import AssistantNative from './AssistantNative.vue'
import AssistantDataSource from './AssistantDataSource.vue'
import AssistantPanel from './AssistantPanel.vue'
import AssistantWorkspaceTools from './AssistantWorkspaceTools.vue'
import AssistantFlows from './AssistantFlows.vue'
import AssistantGuide from './AssistantGuide.vue'

const props=defineProps({
  modelValue:Boolean,full:Boolean,source:String,modelTab:String,sidebarWidth:Number,models:Object,
})
const emit=defineEmits(['update:modelValue','manage','space'])
const native=ref(null),local=ref(null),engine=ref('native'),session=ref('')
const view=ref('chat')
const picking=ref(false),writing=ref(false),loading=ref(false),loadError=ref(''),config=ref(null)
const visible=computed(()=>(props.full||props.modelValue)&&!picking.value)
const showNative=computed(()=>visible.value&&engine.value==='native')
const busy=computed(()=>!!local.value?.busy||picking.value||writing.value)
const {datasetLabel}=useDatasetLabels()
const datasets=inject('platformDatasets')
const {dataset,selection}=useAssistantData(()=>datasets.value)
provide('fieldPickerDataset',dataset)
const savedCanvas=computed(()=>sourceCanvas(props.source))
const canQuote=computed(()=>!busy.value&&(engine.value==='native'?!!session.value:config.value?.ready))
const toolConfig=computed(()=>config.value&&{...config.value,ready:!!session.value||config.value.ready})
const viewport=ref(document.documentElement.clientWidth)
const available=computed(()=>viewport.value-props.sidebarWidth)
const overlay=computed(()=>available.value<850)
const toolsOpen=ref(!overlay.value&&readDraft('assistant-tools')===true)
const sideData=ref(false)
const inlineSource=computed(()=>{
  if(props.full&&toolsOpen.value)return false
  if(view.value!=='chat')return view.value==='flows'
  return engine.value==='local'||(!props.full&&sideData.value)
})
watch(overlay,narrow=>{toolsOpen.value=!narrow&&readDraft('assistant-tools')===true})
function toggleTools(){
  toolsOpen.value=!toolsOpen.value
  if(!overlay.value)writeDraft('assistant-tools',toolsOpen.value)
}
async function load(){
  if(loading.value)return
  loading.value=true
  loadError.value=''
  try{config.value=await api('/assistant')}
  catch(error){loadError.value=error.message}
  finally{loading.value=false}
}
watch(visible,open=>{if(open&&!config.value)load()},{immediate:true})
function openWorkspace(){location.hash='ai'}
function close(){emit('update:modelValue',false)}
function toggle(){
  if(props.full)back()
  else emit('update:modelValue',!props.modelValue)
}
function back(){
  emit('update:modelValue',true)
  location.hash=props.source
}
function shortcut(event){
  if(event.defaultPrevented||event.isComposing||picking.value)return
  if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='j'){
    event.preventDefault()
    if(!event.repeat)toggle()
  }
}
function manage(){close();emit('manage')}

// 侧栏与工作台共享实例。窄屏上工具区覆盖会话，选中内容后自动收起。
function measure(){viewport.value=document.documentElement.clientWidth}
function revealChat(){
  view.value='chat'
  if(overlay.value)toolsOpen.value=false
}
function toggleGuide(){
  view.value=view.value==='guide'?'chat':'guide'
  if(overlay.value)toolsOpen.value=false
}
watch([()=>props.modelValue,()=>props.full],()=>{
  if(view.value==='flows'||!visible.value)view.value='chat'
})
async function suggest(text,withData=false){
  revealChat()
  const key=selection.value,expected=session.value
  const useNative=!!expected&&(engine.value==='native'||!config.value?.ready)
  engine.value=useNative?'native':'local'
  writing.value=true
  try{
    await nextTick()
    if(key!==selection.value||expected!==session.value)return
    if(!useNative)return local.value.quote(text)
    if(withData){
      const row=dataset.value
      if(!row)return ElMessage.warning('请先在分析工具中选择数据集。')
      const reference=await dataReference(row,api)
      if(key!==selection.value||!visible.value||engine.value!=='native')return
      const label=datasetLabel(row)+' · 版本 '+(row.revision||1)+' · 仅本轮'
      if(!await native.value.quote(reference,label,expected))return
      sideData.value=false
    }
    if(text)await native.value.suggest(text,expected)
  }catch(error){ElMessage.error(error.message)}
  finally{writing.value=false}
}
async function citeSaved(){
  const key=selection.value,expected=session.value,source=props.source,hash=location.hash
  // 编辑器另存后可能通过 replaceState 改变地址，不能借用上次打开的画布编号。
  if(!props.full&&hash!==source)return ElMessage.warning('请从流程画布列表选择要引用的已保存版本。')
  writing.value=true
  try{
    const rows=await api('/flows')
    if(key!==selection.value||source!==props.source||hash!==location.hash)return
    const row=matchingFlows(rows,dataset.value).find(item=>item.id===savedCanvas.value)
    if(!row)return ElMessage.warning('未找到匹配的已保存画布，请核对分析工具中的数据版本或刷新画布列表。')
    await windowMessageBox.confirm('将数据引用、画布编号和已保存版本 v'+row.revision+' 加入草稿。编辑器里的未保存更改不会被引用。','引用当前画布',
      {confirmButtonText:'加入草稿',cancelButtonText:'取消'})
    if(key===selection.value&&expected===session.value&&source===props.source&&hash===location.hash)await suggest(canvasPrompt(row),true)
  }catch(error){if(error instanceof Error)ElMessage.error(error.message)}
  finally{writing.value=false}
}
async function openLocal(action,arg){
  engine.value='local'
  revealChat()
  if(!action)return
  await nextTick()
  if(action==='quick')local.value.quick(arg)
  else local.value.query(arg)
}

// 临时借用业务路由展示可选控件；预览确认之前不向原生工作台发送页面文字。
async function visit(hash){
  if(location.hash!==hash){
    await new Promise(resolve=>{
      window.addEventListener('hashchange',resolve,{once:true})
      location.replace(hash)
    })
  }
  await nextTick()
  // 流程画布等页面按需加载，等业务控件实际挂载，不能只截取页头。
  const deadline=performance.now()+5000
  do{
    await new Promise(resolve=>requestAnimationFrame(resolve))
    if(hash==='#ai'||location.hash!==hash||document.querySelector('.workspace main>:not(.page-footer,.el-loading-mask,.error-alert)'))return
  }while(performance.now()<deadline)
  throw new Error('业务页仍在加载，请稍后重试。')
}
async function capture(method,expected=session.value){
  if(!canQuote.value||!visible.value)return
  const full=props.full,source=full?props.source:location.hash,key=selection.value
  const isNative=engine.value==='native'
  picking.value=true
  let text,confirmed=false
  try{
    await visit(source)
    if(location.hash!==source)return
    text=method==='pick'?await pickContext():pageContext()
    if(!text)return
    const preview=h('div',[
      h('p','以下文字将加入当前对话草稿，确认后仍需手动发送。'),
      h('pre',{style:{whiteSpace:'pre-wrap',overflowWrap:'anywhere',margin:0}},text),
    ])
    await windowMessageBox.confirm(preview,'预览引用内容',{confirmButtonText:'加入草稿',cancelButtonText:'取消',closeOnClickModal:false})
    confirmed=location.hash===source
  }catch(error){
    if(error instanceof Error)ElMessage.error(error.message)
  }finally{
    if(full&&location.hash===source)await visit('#ai')
    picking.value=false
  }
  if(!confirmed||(!isNative&&key!==selection.value))return
  revealChat()
  writing.value=true
  try{
    await nextTick()
    if(isNative)await native.value.quote(text,text.split('\n')[0],expected)
    else local.value.quote(text)
  }catch(error){ElMessage.error(error.message)}
  finally{writing.value=false}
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
    <div class="host-actions">
      <div v-if="!full" class="assistant-title">
        <h2><el-icon><TianshuAiLogo animated/></el-icon>AI 助手</h2>
        <el-button link :icon="FullScreen" @click="openWorkspace">在工作台打开</el-button>
        <el-button text :icon="Close" aria-label="关闭 AI 助手" @click="close"/>
      </div>
      <el-button v-else link :icon="ArrowLeft" @click="back">返回业务页侧栏</el-button>
      <div class="engine" role="group" aria-label="助手界面">
        <button type="button" :aria-pressed="view==='chat'&&engine==='native'" :disabled="busy" @click="revealChat();engine='native'">Harness Web</button>
        <button type="button" :aria-pressed="view==='chat'&&engine==='local'" :disabled="busy" @click="openLocal()">本地工具</button>
        <button v-if="!full" type="button" :aria-pressed="view==='flows'" @click="view=view==='flows'?'chat':'flows'">流程画布</button>
        <button type="button" :aria-pressed="view==='guide'" @click="toggleGuide">使用指南</button>
      </div>
      <div class="quotes">
        <el-button v-if="!full&&view==='chat'&&engine==='native'" link :aria-expanded="sideData" @click="sideData=!sideData">分析数据</el-button>
        <el-button link :icon="Aim" :disabled="!canQuote" title="点选或框选业务界面内容" @click="capture('pick')">点选</el-button>
        <el-button link :icon="Document" :disabled="!canQuote" title="预览并引用业务页结构" @click="capture('page')">引用页面</el-button>
        <el-button v-if="savedCanvas" link :icon="Connection" :disabled="!dataset||!toolConfig?.ready||busy"
          :title="dataset?'仅引用已保存版本':'请先在分析工具中选择画布的数据集'" @click="citeSaved">引用当前画布</el-button>
      </div>
      <el-button v-if="full" text :icon="Tools" :aria-expanded="toolsOpen" aria-controls="assistant-workspace-tools" @click="toggleTools">
        {{toolsOpen?'收起工具':'展开工具'}}
      </el-button>
    </div>
    <AssistantDataSource v-if="inlineSource" v-model="selection" :busy="busy" :native="engine==='native'" :ready="!!session"
      @cite="suggest('',true)" @manage="manage"/>
    <p v-if="loadError" class="problem" role="alert">{{loadError}} <el-button link @click="load">重试</el-button></p>
    <div class="assistant-content">
      <div v-show="view==='chat'" class="assistant-conversation">
        <AssistantNative v-show="engine==='native'" ref="native" :visible="showNative" :full="full"
          @fallback="openLocal()" @ready="session=$event" @pick="capture('pick',$event)" @page="capture('page',$event)" @toggle="toggle"/>
        <AssistantPanel v-show="engine==='local'" ref="local" :visible="visible&&view==='chat'&&engine==='local'" :sidebar-tools="full&&toolsOpen&&!overlay"
          :dataset="dataset" :models="models" :config="config" :loading="loading" @refresh="load" @open="close" @manage="manage" @guide="toggleGuide"/>
      </div>
      <AssistantFlows v-if="view==='flows'&&visible" :dataset="dataset" :busy="busy" :ready="toolConfig?.ready" @suggest="suggest($event,true)" @open="close"/>
      <AssistantGuide v-if="view==='guide'&&visible" :source="source" :model-tab="modelTab" :busy="busy" :ready="toolConfig?.ready" @suggest="suggest" @back="revealChat"/>
      <AssistantWorkspaceTools v-if="full&&toolsOpen" id="assistant-workspace-tools" :dataset="dataset" :config="toolConfig" :busy="busy"
        @quick="openLocal('quick',$event)" @query="openLocal('query',$event)" @suggest="suggest" @open="close">
        <AssistantDataSource v-model="selection" :busy="busy" :native="engine==='native'" :ready="!!session"
          @cite="suggest('',true)" @manage="manage"/>
      </AssistantWorkspaceTools>
    </div>
  </section>
</template>

<style scoped>
.assistant-host{display:flex;flex-direction:column;min-height:0;min-width:0;background:var(--surface);color:var(--text);container-type:inline-size}
.assistant-workbench{flex:1}
.assistant-side{position:fixed;inset:0 0 0 auto;z-index:25;max-width:100%;border-left:1px solid var(--border);box-shadow:-3px 0 12px var(--shadow)}
.assistant-resizer{position:absolute;left:-5px;top:0;bottom:0;width:10px;z-index:2;cursor:ew-resize;touch-action:none}
.assistant-resizer::before{position:absolute;content:'';top:calc(50% - 23px);left:3px;width:3px;height:46px;background:var(--border)}
.assistant-resizer:is(:hover,:focus-visible)::before{background:var(--accent-text)}
.host-actions,.assistant-title,.engine,.quotes{display:flex;align-items:center;gap:8px}
.host-actions{flex:none;flex-wrap:wrap;padding:8px 12px;border-bottom:1px solid var(--line-soft)}
.assistant-title{width:100%;justify-content:space-between}
.assistant-title h2{flex:1;margin:0}
.assistant-title .el-icon{color:var(--accent-text)}
.host-actions .el-button{margin:0;font-size:var(--font-caption)}
.assistant-workbench .engine{margin-left:auto}
.engine{gap:0;border:1px solid var(--border);min-width:0}
.engine button{background:var(--surface);color:var(--text);border:0;padding:5px 9px;font-size:var(--font-caption)}
.engine button+button{border-left:1px solid var(--border)}
.engine button:enabled:hover,.engine button[aria-pressed=true]{color:var(--accent-text);background:var(--accent-soft)}
.engine button:disabled{cursor:not-allowed}
.quotes{flex-wrap:wrap}
.assistant-side .quotes{margin-left:auto}
.problem{margin:0;padding:6px 12px;color:var(--danger);overflow-wrap:anywhere}
.assistant-content,.assistant-conversation{display:flex;position:relative;min-width:0;min-height:0;flex:1}
.assistant-conversation{flex-direction:column}
.assistant-workspace-tools{width:clamp(300px,29%,400px);flex:none}
@container (max-width:849px){
  .assistant-workspace-tools{position:absolute;inset:0 0 0 auto;width:min(360px,100%);z-index:2;box-shadow:-4px 0 12px var(--shadow)}
}
@container (max-width:460px){
  .assistant-workbench .engine,.assistant-workbench .quotes{order:2}
  .assistant-workbench .host-actions>.el-button:last-child{margin-left:auto}
  .host-actions{gap:6px;padding:8px}
  .engine button{padding:5px 6px}
  .quotes{margin-left:auto}
}
@container (max-width:350px){
  .engine{width:100%}
  .engine button{flex:auto;padding:5px 2px;overflow-wrap:anywhere}
}
</style>
