<script setup>
import {computed,nextTick,onBeforeUnmount,onMounted,ref,watch} from 'vue'
import {Close} from '@element-plus/icons-vue'
import {treeEditPayload} from '../tree-edits'
import TreeSplitFields from './TreeSplitFields.vue'

const props=defineProps({selection:Object,root:Object,overlays:Object,editor:Object,applyEdit:Function,layout:Object,scale:Number})
const emit=defineEmits(['dismiss'])
const node=props.selection.node
const popup=ref(null),action=ref(''),draft=ref(null),saving=ref(false),error=ref('')
const controller=new AbortController()
const label=computed(()=>action.value==='split'?'分裂':'剪枝')
const parsed=computed(()=>{
  if(!draft.value)return {}
  try{return {edit:treeEditPayload(draft.value.row,props.editor.mode,props.editor.fields)}}
  catch(e){return {warning:e.message}}
})
watch(parsed,()=>{if(draft.value)error.value=''})
let observer

function position(){
  const el=popup.value
  if(!el)return
  const box=props.selection.target.getBoundingClientRect(),area=props.root.getBoundingClientRect()
  const {offsetWidth:w,offsetHeight:h}=el
  // 菜单避开同层节点，表单优先贴在卡片侧边，窄屏时再改为上下排列。
  const gapFromCard=6+4*props.scale
  const side=[1,-1].find(direction=>{
    const gap=direction===1?innerWidth-8-box.right:box.left-Math.max(8,area.left)
    if(gap<w+gapFromCard)return false
    return action.value||!props.layout.nodes.some(other=>other.depth===node.depth&&
      direction*(other.x-node.x)>0&&Math.abs(other.x-node.x)*props.scale<box.width+w+12)
  })
  const left=side===1?box.right+gapFromCard:side===-1?box.left-w-gapFromCard:box.left+(box.width-w)/2
  const top=side?box.top+(box.height-h)/2:box.bottom+h+gapFromCard+8<=innerHeight?box.bottom+gapFromCard:box.top-h-gapFromCard
  el.style.left=Math.max(8,Math.min(innerWidth-w-8,left))+'px'
  el.style.top=Math.max(8,Math.min(innerHeight-h-8,top))+'px'
}
function focusFirst(){
  position()
  popup.value?.querySelector('button:not([disabled])')?.focus({preventScroll:true})
}
function configure(value){
  action.value=value
  try{draft.value=props.editor.begin({action:value,node:node.node_id})}
  catch(e){error.value=e.message}
  nextTick(focusFirst)
}
async function apply(){
  if(saving.value||!parsed.value.edit)return
  saving.value=true
  error.value=''
  try{await props.applyEdit(parsed.value.edit,controller.signal,draft.value.commit)}
  catch(e){if(!controller.signal.aborted)error.value=e.message}
  finally{saving.value=false}
}
function closeOutside(event){
  if(popup.value.contains(event.target)||props.selection.target.contains(event.target)||event.target.closest('.tree-split-options'))return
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
  <div ref="popup" class="node-popup" :class="{'node-actions':!action,'split-popup':action==='split',multiway:editor.mode==='multiway'}" :role="action?'dialog':'group'"
       :aria-label="'节点 '+node.node_id+' '+(action?label:'操作')" @keydown.esc.stop="emit('dismiss')">
    <template v-if="!action">
      <strong>节点 {{node.node_id}}</strong>
      <el-button size="small" type="primary" @click="configure('split')">分裂</el-button>
      <el-button size="small" :disabled="node.is_leaf" :title="node.is_leaf?'叶节点没有可剪除的分支':'移除该节点的所有下级分支'" @click="configure('prune')">剪枝</el-button>
    </template>
    <template v-else>
      <header>
        <strong>{{label}}节点 {{node.node_id}}</strong>
        <span class="muted">{{node.n_samples.toLocaleString()}} 个样本</span>
        <el-button link :icon="Close" aria-label="关闭节点配置" @click="emit('dismiss')"/>
      </header>
      <div class="node-body">
        <TreeSplitFields v-if="draft&&action==='split'" :row="draft.row" :mode="editor.mode" :fields="editor.fields" :node="node"
                         inline :append-to="overlays" :disabled="saving"/>
        <span v-else-if="draft">应用后将移除节点 {{node.node_id}} 的所有下级分支，保留该节点作为叶节点。</span>
        <p v-if="error&&!draft" role="alert">{{error}}</p>
      </div>
      <footer>
        <span v-if="error&&draft" role="alert" :title="error">{{error}}</span>
        <span v-else-if="parsed.warning" class="muted">{{parsed.warning}}</span>
        <el-button @click="emit('dismiss')">取消</el-button>
        <el-button type="primary" :disabled="!parsed.edit" :loading="saving" @click="apply">应用调整</el-button>
      </footer>
    </template>
  </div>
</template>

<style scoped>
.node-popup{position:fixed;z-index:1000;background:var(--surface);border:1px solid var(--border);box-shadow:0 4px 16px var(--shadow);font-size:var(--font-body);color:var(--text)}
.node-actions,header,footer{display:flex;align-items:center;gap:8px}
.node-actions{padding:6px;font-size:var(--font-caption);white-space:nowrap}
.node-actions strong{margin-inline:5px}
.node-popup .el-button{margin:0}
.node-popup[role=dialog]{display:flex;flex-direction:column;width:min(380px,100vw - 16px);max-height:calc(100dvh - 16px)}
/* 固定三种模式共用的外框。字段、类别组或校验信息变化时只在内部滚动。 */
.node-popup.split-popup{width:min(440px,100vw - 16px);height:260px}
.node-popup.split-popup.multiway{height:372px}
.split-popup .node-body{flex:1;scrollbar-gutter:stable}
header{flex:none;padding:9px 14px;border-bottom:1px solid var(--line-soft)}
header strong{font-size:var(--font-section)}
.node-popup header .el-button{margin-left:auto}
.node-body{padding:14px;overflow:auto;overscroll-behavior:contain;min-height:0}
[role=alert]{margin:0;color:var(--danger);overflow-wrap:anywhere}
footer{flex:none;height:60px;padding:8px 14px;justify-content:flex-end;border-top:1px solid var(--line-soft)}
footer span{flex:1;line-height:1.4;font-size:var(--font-caption);max-height:100%;overflow:auto;overscroll-behavior:contain}
</style>
