<script setup>
import {computed,ref,shallowRef,onMounted,onBeforeUnmount,nextTick,watch} from 'vue'
import {FullScreen,Minus,Plus,ScaleToOriginal,RefreshLeft,RefreshRight} from '@element-plus/icons-vue'
import {ElMessage} from 'element-plus'
import {chartMeasure} from '../chart-layout'
import TreeNodePopup from './TreeNodePopup.vue'
import {fitTreeView,decisionTreeLayout,treePanelSize} from '../decision-tree'

const props=defineProps({tree:{type:Object,required:true},options:Object,editor:Object,applyEdit:Function,history:Object,amountLabel:String})
const root=ref(null),viewport=ref(null),overlays=ref(null),fullscreen=ref(false)
const selected=shallowRef(null),anchor=shallowRef(null)
const layout=computed(()=>decisionTreeLayout(props.tree,chartMeasure(),props.options))
const manual=computed(()=>props.tree.nodes.some(node=>node.is_manual))
const zoom=ref(1),width=ref(1),height=ref(1)
const canExpand=document.fullscreenEnabled
const basis=defineModel('basis',{type:String,default:'compare'})
const activeNode=defineModel('activeNode')
const highlight=shallowRef(null)
watch(()=>selected.value?.node.node_id??highlight.value?.node.node_id,id=>activeNode.value=id??null)
const hasAmount=computed(()=>layout.value.amountNodes.length>0)
const panels=computed(()=>{
  const {nodes,amountNodes,orderOffset,amountOffset}=layout.value
  const order={basis:'order',label:'订单口径',nodes,offset:orderOffset}
  if(!hasAmount.value)return [order]
  const amount={basis:'amount',label:'金额口径',nodes:amountNodes,offset:amountOffset}
  return [order,amount].filter(item=>basis.value==='compare'||basis.value===item.basis)
})
const compare=computed(()=>panels.value.length===2)
const size=computed(()=>treePanelSize(layout.value,width.value,height.value,compare.value,fullscreen.value))
defineExpose({sideBySide:computed(()=>size.value.sideBySide)})
const view=computed(()=>fitTreeView(layout.value,size.value.width,size.value.height,zoom.value,anchor.value))
const scale=computed(()=>view.value.scale)
const compact=computed(()=>scale.value<.9&&props.options?.show_stats!==false)
const tip=computed(()=>{
  const item=highlight.value
  return compact.value&&!selected.value&&item&&panels.value.some(pane=>pane.nodes[item.index]===item.node)?item:null
})
function inspect(event,node,index){
  highlight.value={target:event.currentTarget,node,index}
}
const locked=computed(()=>props.history.busy||props.editor.pending)
let observer,pageTop
function selectNode(event,node,basis){
  if(props.history.busy)return
  const target=event.currentTarget
  if(selected.value?.target===target){
    if(event.type!=='contextmenu')dismiss()
    return
  }
  selected.value={node,target,basis}
}
function changeBasis(value){
  if(selected.value)dismiss()
  basis.value=value
  highlight.value=null
  anchor.value=null
}
function dismiss(){
  selected.value?.target.focus({preventScroll:true})
  highlight.value=null
  selected.value=null
}
function preservePosition(){
  const el=selected.value?.target.closest('.tree-viewport')||viewport.value.querySelector('.tree-viewport')
  const area=el.getBoundingClientRect()
  if(selected.value){
    const card=selected.value.target.getBoundingClientRect()
    anchor.value={id:selected.value.node.node_id,
      x:card.left+card.width/2-area.left-el.clientLeft,
      y:card.top+card.height/2-area.top-el.clientTop}
  }
  nextTick(()=>{
    if(!el.isConnected)return
    // 表单已展开时，应用调整会在上方多出一行，补偿这部分高度。
    const shift=el.getBoundingClientRect().top-area.top
    if(!fullscreen.value&&Math.abs(shift)>1)window.scrollBy(0,shift)
    dismiss()
  })
}
function apply(edit,signal,commit){
  return props.applyEdit(edit,signal,()=>{
    commit()
    preservePosition()
  })
}
function restore(direction){
  if(locked.value)return
  return props.history.restore(direction,(edits,rows)=>{
    props.editor.restore(edits,rows)
    preservePosition()
  })
}
function shortcut(event){
  if(event.defaultPrevented||!(event.ctrlKey||event.metaKey)||event.altKey||locked.value||selected.value)return
  if(event.target.closest?.('input,textarea,select,[contenteditable],[role="textbox"],[role="dialog"],.monaco-editor'))return
  const key=event.key.toLowerCase()
  const direction=key==='z'&&!event.shiftKey?'undo':key==='y'||(key==='z'&&event.shiftKey)?'redo':null
  if(!direction||!(direction==='undo'?props.history.canUndo:props.history.canRedo))return
  if(!root.value?.getClientRects().length||Array.from(document.querySelectorAll('[aria-modal="true"]')).some(el=>el.getClientRects().length))return
  event.preventDefault()
  restore(direction)
}
function resize(){
  const el=viewport.value
  if(!el)return
  width.value=Math.max(1,el.clientWidth)
  height.value=fullscreen.value?Math.max(1,el.clientHeight):Math.max(1,Math.floor(innerHeight*.78))
}
function setZoom(value){
  anchor.value=null
  zoom.value=value
}
async function expand(){
  try{
    if(fullscreen.value)await document.exitFullscreen()
    else{
      pageTop=window.scrollY
      await root.value.requestFullscreen()
    }
  }catch{ElMessage.error('浏览器未能切换决策树全屏显示')}
}
function onFullscreen(){
  selected.value=null
  fullscreen.value=document.fullscreenElement===root.value
  nextTick(resize)
  if(!fullscreen.value&&pageTop!=null){
    window.scrollTo(0,pageTop)
    pageTop=null
  }
}
onMounted(()=>{
  resize()
  window.addEventListener('resize',resize)
  window.addEventListener('keydown',shortcut)
  observer=new ResizeObserver(resize)
  observer.observe(viewport.value)
  document.addEventListener('fullscreenchange',onFullscreen)
})
onBeforeUnmount(()=>{
  observer?.disconnect()
  window.removeEventListener('resize',resize)
  window.removeEventListener('keydown',shortcut)
  document.removeEventListener('fullscreenchange',onFullscreen)
})
</script>

<template>
  <section ref="root" class="decision-tree" aria-label="拟合决策树">
    <div class="tree-tools">
      <h3>{{options?.title||'拟合决策树'}}</h3>
      <span class="muted">{{layout.levels}} 层 · {{tree.nodes.length}} 个节点</span>
      <el-radio-group v-if="hasAmount" size="small" :model-value="basis" aria-label="决策树统计口径" @update:model-value="changeBasis">
        <el-radio-button value="compare">对比</el-radio-button>
        <el-radio-button value="order">订单</el-radio-button>
        <el-radio-button value="amount">金额</el-radio-button>
      </el-radio-group>
      <span class="muted tree-hint">单击或右键点击节点进行调整</span>
      <span v-if="manual" class="manual-key">手工调整</span>
      <span v-if="options?.show_stats!==false" class="risk-key">坏样本率低<i/>高</span>
      <el-button-group size="small" class="history" aria-label="节点调整历史">
        <el-button :icon="RefreshLeft" aria-label="撤销" title="撤销 (Ctrl / ⌘ Z)" aria-keyshortcuts="Control+Z Meta+Z"
                   :disabled="locked||!history.canUndo" @click="restore('undo')">撤销</el-button>
        <el-button :icon="RefreshRight" aria-label="重做" title="重做 (Ctrl Y 或 Ctrl / ⌘ Shift Z)" aria-keyshortcuts="Control+Y Control+Shift+Z Meta+Shift+Z"
                   :disabled="locked||!history.canRedo" @click="restore('redo')">重做</el-button>
      </el-button-group>
      <el-button-group size="small" aria-label="决策树视图">
        <el-button :icon="Minus" title="缩小" aria-label="缩小决策树" :disabled="scale<=.25" @click="setZoom(Math.max(.25,scale-.25))"/>
        <el-button title="恢复默认比例" aria-label="决策树原始大小" @click="setZoom(1)">{{Math.round(scale*100)}}%</el-button>
        <el-button :icon="Plus" title="放大" aria-label="放大决策树" :disabled="scale>=view.max||scale>=3" @click="setZoom(Math.min(3,scale+.25,view.max))"/>
        <el-button :icon="ScaleToOriginal" @click="setZoom('fit')">适应画布</el-button>
        <el-button v-if="canExpand" :icon="FullScreen" :aria-label="fullscreen?'退出全屏':'全屏查看决策树'"
          :title="fullscreen?'退出全屏':'全屏查看决策树'" @click="expand"/>
      </el-button-group>
    </div>
    <div ref="viewport" class="tree-views" :class="{'side-by-side':size.sideBySide}">
      <section v-for="pane in panels" :key="pane.basis" class="tree-pane">
        <header v-if="compare" class="basis-title">
          <strong>{{pane.label}}</strong>
          <span class="muted" v-if="pane.basis==='amount'" :title="amountLabel">{{amountLabel}}</span>
        </header>
        <div class="tree-viewport" :data-basis="pane.basis" :style="{height:(view.frameHeight+2)+'px'}">
          <svg :viewBox="'0 0 '+layout.width+' '+layout.height" :width="view.width" :height="view.height"
               :style="{left:view.x+'px',top:(fullscreen?(size.height-view.height)/2:view.y)+'px'}"
               :aria-label="(hasAmount?pane.label:'')+'决策树图'" role="group">
            <g v-for="edge in layout.edges" :key="edge.target.node_id" class="branch" :class="{manual:edge.manual}">
              <title>节点 {{edge.source.node_id}} → {{edge.target.node_id}}　{{edge.label}}</title>
              <path :d="edge.path" fill="none" stroke="currentColor" stroke-width="1.6"/>
              <rect :x="edge.target.x-edge.labelWidth/2" :y="edge.y-edge.labelHeight/2"
                    :width="edge.labelWidth" :height="edge.labelHeight" stroke="currentColor"/>
              <text v-for="(line,i) in edge.lines" :key="i" :x="edge.target.x" :y="edge.y+(i-(edge.lines.length-1)/2)*17">{{line}}</text>
            </g>
            <g v-for="(node,index) in pane.nodes" :key="node.node_id" class="tree-node"
               :class="{leaf:node.is_leaf,manual:node.is_manual,paired:activeNode===node.node_id}"
               role="button" tabindex="0" :aria-label="'节点 '+node.node_id+'，'+node.condition" :aria-expanded="selected?.node===node" aria-haspopup="dialog"
               @mouseenter="inspect($event,node,index)" @mouseleave="highlight=null" @focus="inspect($event,node,index)" @blur="highlight=null"
               @click="selectNode($event,node,pane.basis)" @contextmenu.stop.prevent="selectNode($event,node,pane.basis)"
               @keydown.enter.prevent="selectNode($event,node,pane.basis)" @keydown.space.prevent="selectNode($event,node,pane.basis)"
               :data-node-id="node.node_id" :transform="'translate('+node.x+' '+node.y+')'">
              <title v-if="!compact">{{pane.label}} · 节点 {{node.node_id}}{{node.is_manual?'（手工调整）':''}}　{{node.condition}}{{node.metrics.map(([label,value])=>'\n'+label+': '+value).join('')}}</title>
              <rect class="card" :x="-layout.cardWidth/2" :width="layout.cardWidth" :height="node.height"
                    :style="{'--fill':node.fill_color,'--tone':node.risk>0?'var(--chart-bad)':'#8697ff','--tint':(8+Math.abs(node.risk)*23)+'%'}"/>
              <rect :x="-layout.cardWidth/2" :width="layout.cardWidth" :height="node.header" fill="currentColor"/>
              <circle :cx="18-layout.cardWidth/2" :cy="node.header/2" r="11" fill="var(--ink)"/>
              <text :x="18-layout.cardWidth/2" :y="node.header/2" :font-size="node.node_id>99?9:11" fill="currentColor">{{node.node_id}}</text>
              <text v-for="(line,i) in node.lines" :key="i" x="12" :y="node.header/2+(i-(node.lines.length-1)/2)*17" fill="var(--ink)">{{line}}</text>
              <g v-for="([label,value],i) in node.metrics" :key="label" class="node-metric" :transform="'translate('+pane.offset+' '+(node.header+15+i*19)+')'">
                <text x="-4" text-anchor="end">{{label}}:</text>
                <text x="4" text-anchor="start">{{value}}</text>
              </g>
            </g>
          </svg>
        </div>
      </section>
    </div>
    <!-- 为下拉层保留独立挂载点，避免弹窗销毁时移除 Vue 用于更新树图的相邻节点。 -->
    <div ref="overlays"/>
    <el-tooltip v-if="tip" :virtual-ref="tip.target" virtual-triggering :visible="true" :append-to="overlays"
                placement="top" effect="light" :show-arrow="false" :popper-style="{pointerEvents:'none'}">
      <template #content>
        <div class="tree-detail" :class="{compare}">
          <strong>节点 {{tip.node.node_id}} · {{tip.node.condition}}</strong>
          <span class="muted">指标</span>
          <b v-for="pane in panels" :key="pane.basis">{{pane.label}}</b>
          <template v-for="([label],i) in tip.node.metrics" :key="label">
            <span>{{label}}</span>
            <span v-for="pane in panels" :key="pane.basis">{{pane.nodes[tip.index].metrics[i][1]}}</span>
          </template>
        </div>
      </template>
    </el-tooltip>
    <TreeNodePopup v-if="selected" :key="selected.node.node_id" :selection="selected" :scale="scale"
                   :root="root" :overlays="overlays" :editor="editor" :apply-edit="apply" @dismiss="dismiss"/>
  </section>
</template>

<style scoped>
.decision-tree{position:relative;min-width:0;margin-bottom:16px;background:var(--surface);font-size:var(--font-caption)}
.tree-node{cursor:pointer}
.tree-node:hover,.tree-node:focus-visible,.tree-node.paired,.tree-node[aria-expanded=true]{outline:2px solid var(--accent-text);outline-offset:3px}
.decision-tree:fullscreen{display:flex;flex-direction:column;margin:0;padding:14px}
.tree-tools{display:flex;align-items:center;gap:6px 14px;flex-wrap:wrap;margin-bottom:8px;container-type:inline-size}
.tree-tools h3{margin:0;overflow-wrap:anywhere}
.tree-tools .el-button-group{display:flex;flex-wrap:wrap}
.tree-tools .history{margin-left:auto}
.tree-tools .el-button{padding-inline:9px}
.risk-key,.manual-key{display:inline-flex;align-items:center;gap:6px;color:var(--muted)}
.risk-key i{width:72px;height:9px;background:linear-gradient(90deg,#a9b3fa,#e4e6fc,#f6a6a5)}
.manual-key:before{content:'';width:10px;height:10px;background:var(--danger)}
.tree-detail{display:grid;grid-template-columns:auto minmax(0,1fr);gap:5px 14px;padding:4px;color:var(--text);font-size:var(--font-caption);font-variant-numeric:tabular-nums;max-width:min(280px,100vw - 48px);overflow-wrap:anywhere}
.tree-detail.compare{grid-template-columns:auto repeat(2,minmax(0,1fr));max-width:min(480px,100vw - 48px)}
.tree-detail strong{grid-column:1/-1;border-bottom:1px solid var(--line-soft);padding-bottom:5px}
@container (max-width:1100px){.tree-hint{display:none}}
@container (max-width:890px){.risk-key{display:none}}
.tree-views{display:grid;grid-template-columns:minmax(0,1fr);gap:12px;overflow-anchor:none}
.tree-views.side-by-side{grid-template-columns:repeat(2,minmax(0,1fr))}
.tree-pane{display:flex;flex-direction:column;min-width:0;min-height:0}
.basis-title{box-sizing:border-box;display:flex;align-items:center;gap:10px;height:34px;flex:none;padding:0 12px;border:1px solid var(--line-soft);border-bottom:none;background:var(--table-head)}
.basis-title strong{flex:none;font-weight:600}
.basis-title .muted{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tree-viewport{position:relative;overflow:clip;overflow-anchor:none;border:1px solid var(--line-soft);background:var(--soft)}
.decision-tree:fullscreen .tree-views{flex:1;min-height:0;grid-auto-rows:minmax(0,1fr)}
.decision-tree:fullscreen .tree-viewport{flex:1;min-height:0}
.tree-viewport svg{position:absolute;display:block;user-select:none;font-size:12px;font-variant-numeric:tabular-nums}
text{dominant-baseline:central}
text:not([text-anchor]){text-anchor:middle}
.branch,.tree-node{color:var(--accent-text);--ink:var(--on-primary)}
.branch rect{fill:color-mix(in srgb,currentColor 7%,var(--surface))}
.branch text{fill:currentColor}
.tree-node.leaf{color:#4b5563;--ink:#fff}
.tree-node .card{fill:var(--fill);stroke:currentColor;stroke-width:1.3}
.tree-node.leaf .card{stroke:var(--border)}
.tree-node g{fill:var(--text)}
.branch.manual,.tree-node.manual{color:var(--danger);--ink:var(--surface)}
.tree-node.manual .card{stroke:currentColor;stroke-width:2}
:global(.dark .decision-tree .tree-node .card){fill:color-mix(in srgb,var(--tone) var(--tint),var(--surface))}
</style>
