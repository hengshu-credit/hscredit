<script setup>
import {computed,nextTick,onBeforeUnmount,onMounted,ref,watch} from 'vue'
import {Close,Scissor} from '@element-plus/icons-vue'
import {treeEditPayload} from '../tree-edits'
import {treeQuantity} from '../decision-tree'
import TreeSplitFields from './TreeSplitFields.vue'

const props=defineProps({selection:Object,root:Object,overlays:Object,editor:Object,applyEdit:Function,scale:Number})
const emit=defineEmits(['dismiss'])
const node=props.selection.node
const popup=ref(null),draft=ref(null),confirmation=ref(null),saving=ref(false),error=ref('')
const controller=new AbortController()
const editorHeight=ref(null)
const split=node.missing_only&&!node.split?.category_groups?{...node.split,split_mode:'missing'}:node.split
try{draft.value=props.editor.begin({action:'split',node:node.node_id,split})}
catch(e){error.value=e.message}
const pruning=computed(()=>confirmation.value?.edit.action==='prune')
const showErrorInBody=computed(()=>!draft.value||draft.value.row.splitMode==='missing'&&props.editor.mode==='binary')
const summary=computed(()=>{
  const edit=confirmation.value?.edit
  if(!edit||pruning.value)return ''
  if(edit.split_mode==='grow')return '沿现有分支继续自动生长'
  if(edit.split_mode==='auto')return '全字段自动择优'
  const field=edit.feature||node.split_feature
  if(edit.split_mode==='missing')return field+' · 仅按缺失与非缺失分裂（左支非缺失，右支缺失）'
  if(edit.split_mode==='feature')return field+' · 自动选择分裂条件'
  if(edit.category_groups)return field+' · 类别组 '+JSON.stringify(edit.category_groups)
  const cuts=edit.thresholds??[edit.threshold]
  if(props.editor.mode==='binary')return field+' · 阈值 '+edit.threshold
  return field+(cuts.length?' · 切点 '+JSON.stringify(cuts):' · 非缺失与缺失各一箱')
})
const parsed=computed(()=>{
  if(!draft.value)return {}
  try{return {edit:treeEditPayload(draft.value.row,props.editor.mode,props.editor.fields)}}
  catch(e){return {warning:e.message}}
})
watch(parsed,()=>{if(draft.value)error.value=''})
const missingHint=computed(()=>{
  if(props.editor.mode!=='multiway')return ''
  const edit=parsed.value.edit
  if(!edit)return ''
  if(edit.split_mode==='missing'||edit.thresholds?.length===0)return '非缺失与缺失各一箱'
  const index=edit.thresholds?.indexOf(null)??edit.category_groups?.findIndex(g=>g.includes(null))
  if(index==null||index<0)return edit.missing_separate?'缺失值单独成箱':'缺失值自动合并'
  return edit.category_groups?.[index]?.length===1?'缺失值单独成箱':'缺失值并入第 '+(index+1)+' 箱'
})
let observer,initialHeight

function position(){
  const el=popup.value
  if(!el)return
  const box=props.selection.target.getBoundingClientRect(),area=props.root.getBoundingClientRect()
  const {offsetWidth:w,offsetHeight:h}=el
  // 以首次打开时的高度定位，拖动编辑器时上沿不跟着重新居中。
  initialHeight??=h
  const gapFromCard=6+4*props.scale
  const side=[1,-1].find(direction=>{
    const gap=direction===1?innerWidth-8-box.right:box.left-Math.max(8,area.left)
    return gap>=w+gapFromCard
  })
  const left=side===1?box.right+gapFromCard:side===-1?box.left-w-gapFromCard:box.left+(box.width-w)/2
  const top=side?box.top+(box.height-initialHeight)/2:box.bottom+initialHeight+gapFromCard+8<=innerHeight?box.bottom+gapFromCard:box.top-initialHeight-gapFromCard
  el.style.left=Math.max(8,Math.min(innerWidth-w-8,left))+'px'
  el.style.top=Math.max(8,Math.min(innerHeight-h-8,top))+'px'
}
function focusFirst(){
  position()
  popup.value?.querySelector('button:not([disabled])')?.focus({preventScroll:true})
}
function review(action){
  if(saving.value||confirmation.value)return
  error.value=''
  try{
    if(action==='prune'){
      const edit={action,node:node.node_id}
      confirmation.value={edit,commit:props.editor.begin(edit).commit}
    }else if(parsed.value.edit){
      confirmation.value={edit:parsed.value.edit,commit:draft.value.commit}
    }
    nextTick(()=>popup.value?.querySelector('.review-back')?.focus({preventScroll:true}))
  }catch(e){error.value=e.message}
}
function cancel(){
  if(confirmation.value&&!saving.value)confirmation.value=null
  else emit('dismiss')
}
async function apply(){
  if(saving.value||!confirmation.value)return
  const {edit,commit}=confirmation.value
  saving.value=true
  try{await props.applyEdit(edit,controller.signal,commit)}
  catch(e){
    if(!controller.signal.aborted){
      error.value=e.message
      confirmation.value=null
    }
  }finally{saving.value=false}
}
function closeOutside(event){
  if(popup.value.contains(event.target)||props.selection.target.contains(event.target)||props.overlays.contains(event.target))return
  emit('dismiss')
}
onMounted(()=>{
  focusFirst()
  observer=new ResizeObserver(position)
  observer.observe(popup.value)
  observer.observe(props.root)
  document.addEventListener('pointerdown',closeOutside,true)
  window.addEventListener('resize',position)
  window.addEventListener('scroll',position,true)
})
onBeforeUnmount(()=>{
  controller.abort()
  observer?.disconnect()
  document.removeEventListener('pointerdown',closeOutside,true)
  window.removeEventListener('resize',position)
  window.removeEventListener('scroll',position,true)
})
</script>

<template>
  <div ref="popup" class="node-popup" :class="{multiway:editor.mode==='multiway'}" role="dialog"
       :style="{'--editor-height':editorHeight?editorHeight+'px':undefined}"
       :aria-label="'节点 '+node.node_id+' 分裂与剪枝'" @keydown.esc.stop="cancel">
    <header>
      <strong>{{node.is_leaf?'叶子':'分裂'}}节点 {{node.node_id}}</strong>
      <span v-if="selection.basis==='amount'" class="muted amount">金额 {{treeQuantity(node.n_samples,true)}}</span>
      <span v-else class="muted">{{node.n_samples.toLocaleString()}} 个样本</span>
      <span v-if="node.n_samples" class="muted rate">坏样本率 {{(node.bad_rate*100).toFixed(2)}}%</span>
      <el-button link :icon="Close" aria-label="关闭节点配置" @click="emit('dismiss')"/>
    </header>
    <div v-if="confirmation" class="node-body review" role="alertdialog" :aria-label="pruning?'确认剪枝':'确认分裂'">
      <strong>{{pruning?'确认剪除下级分支？':'确认应用分裂条件？'}}</strong>
      <p v-if="!pruning">{{summary}}<template v-if="confirmation.edit.grow"> · 继续分裂</template></p>
      <p v-if="!pruning&&missingHint&&confirmation.edit.thresholds?.length!==0&&confirmation.edit.split_mode!=='missing'">{{missingHint}}</p>
      <span class="muted" v-if="pruning">将移除该节点的所有下级分支，节点 {{node.node_id}} 会成为叶节点。</span>
      <span class="muted" v-else-if="!node.is_leaf&&confirmation.edit.split_mode!=='grow'">这次分裂会替换该节点现有的下级分支。</span>
    </div>
    <div v-else class="node-body">
      <TreeSplitFields v-if="draft" v-model:editor-height="editorHeight" :row="draft.row" :mode="editor.mode" :fields="editor.fields"
                       inline :append-to="overlays" :disabled="saving"/>
      <p v-if="error&&showErrorInBody" role="alert">{{error}}</p>
    </div>
    <footer v-if="confirmation">
      <el-button class="review-back" :disabled="saving" @click="cancel">返回修改</el-button>
      <el-button :type="pruning?'danger':'primary'" :loading="saving" @click="apply">{{pruning?'确认剪枝':'确认分裂'}}</el-button>
    </footer>
    <footer v-else>
      <el-button v-if="!node.is_leaf" type="danger" link :icon="Scissor" @click="review('prune')">剪枝</el-button>
      <span v-if="error&&!showErrorInBody" role="alert" :title="error">{{error}}</span>
      <span v-else class="muted">{{parsed.warning||missingHint}}</span>
      <el-button @click="cancel">取消</el-button>
      <el-button type="primary" :disabled="!parsed.edit" @click="review('split')">应用调整</el-button>
    </footer>
  </div>
</template>

<style scoped>
.node-popup{position:fixed;z-index:1000;display:flex;flex-direction:column;width:min(440px,100vw - 16px);height:260px;max-height:calc(100dvh - 16px);
  background:var(--surface);border:1px solid var(--border);box-shadow:var(--el-box-shadow-light);font-size:var(--font-body);color:var(--text);
  --el-font-size-base:var(--font-body);--el-font-size-small:var(--font-body);--font-caption:var(--font-body)}
.node-popup :deep(.el-button),.node-popup :deep(.el-select__wrapper),
.node-popup :deep(.el-input__inner),.node-popup :deep(.el-textarea__inner){font-size:var(--font-body)}
header,footer{display:flex;align-items:center;gap:8px}
.node-popup .el-button{margin:0}
.node-popup.multiway{height:calc(256px + var(--editor-height,4 * var(--code-line-height) + 14px))}
@media(max-width:365px){.node-popup.multiway{height:calc(284px + var(--editor-height,4 * var(--code-line-height) + 14px))}}
.node-popup .node-body{flex:1;scrollbar-gutter:stable}
.review{overflow-wrap:anywhere}
.review strong{display:block;margin:0 0 8px}
.review p{margin:0 0 8px;padding:8px 10px;background:var(--soft);border-left:2px solid var(--accent)}
header{flex:none;padding:9px 14px;border-bottom:1px solid var(--line-soft)}
header strong{font-weight:600}
header strong,header .rate{flex:none}
header .amount{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
header .rate{border-left:1px solid var(--border);padding-left:8px;line-height:1.2}
.node-popup footer .el-button.is-link{margin-right:auto}
@media(max-width:400px){header .rate{display:none}}
.node-popup header .el-button{margin-left:auto}
.node-body{padding:14px;overflow:auto;overscroll-behavior:contain;min-height:0}
[role=alert]{margin:0;color:var(--danger);overflow-wrap:anywhere}
.node-body .split-fields+[role=alert]{margin-top:14px}
footer{flex:none;height:60px;padding:8px 14px;justify-content:flex-end;border-top:1px solid var(--line-soft)}
footer span{flex:1;line-height:1.4;max-height:100%;overflow:auto;overscroll-behavior:contain}
</style>
