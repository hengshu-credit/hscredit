<script setup>
import {computed, nextTick, onBeforeUnmount, onMounted, ref, watch} from 'vue'
import {ElMessage} from 'element-plus'
import {Brush,CopyDocument,MagicStick} from '@element-plus/icons-vue'
import {api} from '../api'
import {normalizeBinningJson} from '../binning-input'
import {useFieldLabels} from '../use-field-labels'
import {codeStyles,getCodeStyle,setCodeStyle,codeStyleEvent} from '../code-editor-style'

const props = defineProps({
  modelValue: {type: String, default: ''},
  language: {type: String, default: 'json'},
  sqlDialect: {type: String, default: 'mysql'},
  label: {type: String, required: true},
  rows: {type: Number, default: 4},
  placeholder: {type: String, default: ''},
  disabled: Boolean,
  readOnly: Boolean,
  fill: Boolean,
  fixedSuggestions: Boolean,
  compact: Boolean,
  autoHeight: Boolean,
  binningInput: Boolean,
  pythonContext: Object,
  resize: {type:String, default:'vertical', validator:value=>['vertical','horizontal','both','none'].includes(value)},
  schema: Object,
  expressionContext: Object,
})
const emit = defineEmits(['update:modelValue'])
const {aliases}=useFieldLabels(()=>props.expressionContext?.fields)
const expressionContext=computed(()=>{
  const context=props.expressionContext
  if(!context?.fields||!aliases.value.size)return context
  const fields=context.fields.map(field=>aliases.value.has(field.name)?{...field,dictionaryName:aliases.value.get(field.name)}:field)
  return {...context,fields}
})
const host = ref(null), fallback = ref(null), ready = ref(false), failed = ref(false)
const formatting=ref(false),codeStyle=ref(getCodeStyle())
const locked=computed(()=>props.disabled||props.readOnly)
const syncCodeStyle=()=>{codeStyle.value=getCodeStyle()}
async function copyCode(){
  try{await navigator.clipboard.writeText(props.modelValue);ElMessage.success('已复制代码')}
  catch{ElMessage.error('复制失败，请选中源码后复制')}
}
const languageTitle=computed(()=>({python:'Python',json:'JSON',sql:'SQL',plaintext:props.readOnly?'纯文本':null})[props.language])
const showToolbar=computed(()=>!props.compact&&languageTitle.value&&(props.language!=='json'||ready.value))
let formatController
const contentHeight = ref(0)
const box=ref(null), surface=ref(null), chosenWidth=ref(null)
const chosenHeight=defineModel('resizeHeight',{type:Number,default:null})
const vertical=computed(()=>props.resize==='vertical'||props.resize==='both')
const horizontal=computed(()=>props.resize==='horizontal'||props.resize==='both')
const dimension=computed(()=>horizontal.value ? (vertical.value?'宽高':'宽度') : '高度')
const height=computed(()=>{
  if(vertical.value&&chosenHeight.value!==null)return chosenHeight.value+'px'
  const initial=`calc(${props.rows} * var(--code-line-height) + 14px)`
  if(props.autoHeight)return `max(${initial}, ${contentHeight.value}px)`
  return props.compact?initial:`max(${initial}, min(${contentHeight.value}px, calc(8 * var(--code-line-height) + 14px)))`
})
let drag=null
function geometry(){
  return {width:box.value.offsetWidth,height:surface.value.offsetHeight}
}
function adjust(start,dx,dy){
  if(horizontal.value)chosenWidth.value=Math.max(120,Math.min(box.value.parentElement.clientWidth,start.width+dx))
  if(vertical.value)chosenHeight.value=Math.max(35,start.height+dy)
}
function startResize(event){
  if(event.button!==0||!event.isPrimary)return
  drag={...geometry(),id:event.pointerId,x:event.clientX,y:event.clientY}
  event.currentTarget.setPointerCapture(event.pointerId)
  event.currentTarget.focus({preventScroll:true})
  event.preventDefault()
}
function moveResize(event){
  if(drag?.id===event.pointerId)adjust(drag,event.clientX-drag.x,event.clientY-drag.y)
}
function resetSize(){chosenHeight.value=null;chosenWidth.value=null}
function resizeKey(event){
  const delta={ArrowUp:[0,-16],ArrowDown:[0,16],ArrowLeft:[-16,0],ArrowRight:[16,0]}[event.key]
  if(event.key==='Home')resetSize()
  else if(delta && (delta[0]?horizontal.value:vertical.value))adjust(geometry(),...delta)
  else return
  event.preventDefault()
  event.stopPropagation()
}
let editor, runtime, focusRequested = false, syncing = false, disposed = false

const loadRuntime=()=>import('../code-editor.js')
async function openRuntime(){
  try{return await loadRuntime()}
  catch(error){
    // 首次请求可能遇到开发服务重载或网络中断。仅重试模块加载，不重复创建编辑器。
    if(disposed||!(error instanceof TypeError))throw error
    await new Promise(resolve=>setTimeout(resolve,250))
    if(!disposed)return loadRuntime()
  }
}
function disposeEditor(){
  const current=editor
  editor=null
  if(!current)return
  try{
    if(current.getModel()){
      runtime.setCodeFormatter(current,null)
      runtime.setEditorSchema(current,null)
    }
  }finally{current.dispose()}
}

// 粘贴完整规则后再规范化，避免逐键改写打断输入或影响其他 JSON 编辑器。
function normalizePastedRules(){
  if(!editor||locked.value)return
  const text=editor.getValue()
  let json
  try{
    json=normalizeBinningJson(text)
    if(json===text)return
    JSON.parse(json)
  }catch{return}
  editor.executeEdits('binning-input',[{range:editor.getModel().getFullModelRange(),text:json}])
}

function focus() {
  focusRequested = true
  if (failed.value) fallback.value?.focus()
  else editor?.focus()
}
defineExpose({focus})

async function formatCode(model,token){
  if(locked.value||formatting.value||!model.getValue().trim())return []
  const version=model.getVersionId(),controller=new AbortController()
  const dialect=props.sqlDialect
  const payload={code:model.getValue()}
  if(props.language==='sql')payload.db_type=dialect
  formatController=controller;formatting.value=true
  const cancel=token.onCancellationRequested(()=>controller.abort())
  try{
    const result=await api('/code/format-'+props.language,{method:'POST',body:JSON.stringify(payload),signal:controller.signal})
    if(controller.signal.aborted||token.isCancellationRequested||model.isDisposed()||model.getVersionId()!==version||locked.value||props.sqlDialect!==dialect)return []
    return [{range:model.getFullModelRange(),text:result.code}]
  }catch(error){
    if(!controller.signal.aborted&&!model.isDisposed())ElMessage.error(error.message)
    return []
  }finally{
    cancel.dispose();formatting.value=false
    if(formatController===controller)formatController=null
  }
}

onMounted(async () => {
  window.addEventListener(codeStyleEvent,syncCodeStyle)
  try {
    runtime = await openRuntime()
    if (disposed||!host.value) return
    editor = runtime.createCodeEditor(host.value, {
      value: props.modelValue, language: props.language, ariaLabel: props.label,
      placeholder: props.placeholder, readOnly: locked.value,tabFocusMode:!props.fill,
      ...(props.compact?{lineNumbers:'off',lineNumbersMinChars:0}:{}),
      // 画布中的 Python 编辑器使用局部坐标，独立弹窗可让候选列表越过编辑区边缘。
      fixedOverflowWidgets: props.language!=='python'||props.fixedSuggestions,
    })
    runtime.setEditorSchema(editor, props.schema)
    runtime.setExpressionContext(editor, expressionContext.value)
    runtime.setPythonContext(editor, props.pythonContext)
    if(['python','sql'].includes(props.language))runtime.setCodeFormatter(editor,formatCode)
    contentHeight.value = editor.getContentHeight()
    editor.onDidContentSizeChange(event => { contentHeight.value = event.contentHeight })
    editor.onDidChangeModelContent(() => {if(!syncing&&!locked.value)emit('update:modelValue', editor.getValue())})
    if(props.binningInput&&props.language==='json'){
      editor.onDidPaste(normalizePastedRules)
      editor.onDidBlurEditorText(normalizePastedRules)
    }
    ready.value = true
    if (focusRequested) editor.focus()
  } catch (error) {
    if(disposed)return
    console.warn('代码编辑器初始化异常', error)
    ready.value = false
    failed.value = true
    disposeEditor()
    await nextTick()
    if(focusRequested)fallback.value?.focus()
  }
})
watch(() => props.modelValue, value => {
  if(!editor||value===editor.getValue())return
  syncing=true
  try{editor.setValue(value)}finally{syncing=false}
})
watch(() => props.pythonContext, context => { if (editor) runtime.setPythonContext(editor, context) })
watch(() => props.placeholder, placeholder=>editor?.updateOptions({placeholder}))
watch(locked, readOnly => editor?.updateOptions({readOnly}))
watch(() => props.schema, schema => { if (editor) runtime.setEditorSchema(editor, schema) })
watch(expressionContext, context => { if (editor) runtime.setExpressionContext(editor, context) })
onBeforeUnmount(() => {
  disposed=true
  window.removeEventListener(codeStyleEvent,syncCodeStyle)
  formatController?.abort()
  disposeEditor()
})
</script>

<template>
  <div ref="box" class="code-editor" :class="{'fill-editor':fill}" :style="{width:horizontal && chosenWidth!==null ? chosenWidth+'px' : undefined}">
    <div v-if="showToolbar" class="code-editor-toolbar">
      <span>{{languageTitle}}</span>
      <div class="code-editor-tools">
        <el-select class="compact-choice" size="small" :model-value="codeStyle" aria-label="代码样式"
                   title="选择代码配色，应用于此浏览器的代码编辑器" @update:model-value="setCodeStyle">
          <template #prefix><el-icon aria-hidden="true"><Brush/></el-icon></template>
          <el-option v-for="(style,key) in codeStyles" :key="key" :value="key" :label="style.label"/>
        </el-select>
        <el-button v-if="!readOnly" size="small" class="code-format-button" :icon="MagicStick" :disabled="locked||!ready" :loading="formatting"
                   :aria-label="language==='python'?'格式化 Python 代码':'格式化 '+languageTitle" :title="'格式化 '+languageTitle+'（Shift + Alt + F）'"
                   @click="editor.getAction('editor.action.formatDocument').run()">格式化代码</el-button>
        <slot name="actions"/>
        <el-button v-if="readOnly&&!$slots.actions" size="small" :icon="CopyDocument" :aria-label="'复制'+label" @click="copyCode">复制代码</el-button>
      </div>
    </div>
    <div ref="surface" class="code-editor-surface" :style="{height:fill?undefined:height}">
      <div v-if="!failed" ref="host" class="code-editor-host">
        <span v-if="!ready" class="code-editor-loading" role="status">正在加载编辑器…</span>
      </div>
      <textarea v-else ref="fallback" class="code-editor-fallback" :aria-label="label" :value="modelValue" :rows="rows" :placeholder="placeholder"
                :disabled="disabled" :readonly="readOnly" spellcheck="false" @input="!locked&&emit('update:modelValue', $event.target.value)"/>
      <div v-if="$slots.actions&&!showToolbar" class="editor-actions"><slot name="actions"/></div>
      <button v-if="resize!=='none'" type="button" class="editor-resize-handle" :data-axis="resize"
              :aria-label="'调整'+label+dimension" :title="'拖动或按方向键调整'+dimension+'，双击或按 Home 恢复默认大小'"
              @pointerdown.stop="startResize" @pointermove="moveResize" @lostpointercapture="drag=null" @dblclick="resetSize" @keydown="resizeKey"/>
    </div>
  </div>
</template>

<style scoped>
.code-editor{width:100%;max-width:100%;min-width:0;box-sizing:border-box;border:1px solid var(--border);background:var(--surface);color:var(--text);line-height:normal;text-align:left}
.code-editor:focus-within{border-color:var(--accent-text)}
.fill-editor{height:100%;display:flex;flex-direction:column}.fill-editor>.code-editor-surface{flex:1;min-height:0}
.editor-actions{position:absolute;z-index:2;top:7px;right:14px}
.code-editor-toolbar{flex:none;display:flex;align-items:center;justify-content:space-between;padding:3px 8px;border-bottom:1px solid var(--line-soft);background:var(--soft);color:var(--muted);font-size:var(--font-caption);line-height:1.5}
.code-editor-tools{display:flex;align-items:center;justify-content:flex-end;flex-wrap:wrap;gap:8px;max-width:100%}.code-editor-tools :deep(.el-button+.el-button){margin-left:0}
.code-editor-toolbar{flex-wrap:wrap;gap:4px}
.code-format-button{min-width:8em}
.code-editor-surface{position:relative;min-width:0}
.code-editor-host{position:absolute;inset:0;overflow:hidden}
.code-editor-loading{position:absolute;inset:8px auto auto 10px;color:var(--muted);font-size:var(--font-caption)}
.code-editor-fallback{display:block;width:100%;height:100%;margin:0;padding:7px 12px;resize:none;border:0;border-radius:0;outline:none;background:var(--surface);color:var(--text);font:var(--font-body)/var(--code-line-height) var(--code-font);font-variation-settings:normal}
.editor-resize-handle[data-axis=vertical]{cursor:ns-resize}.editor-resize-handle[data-axis=horizontal]{cursor:ew-resize}
</style>
