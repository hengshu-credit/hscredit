<script setup>
import {computed,ref,shallowRef,onMounted,onBeforeUnmount,nextTick} from 'vue'
import {FullScreen,Minus,Plus,ScaleToOriginal} from '@element-plus/icons-vue'
import {ElMessage} from 'element-plus'
import {chartMeasure} from '../chart-layout'
import {decisionTreeLayout} from '../decision-tree'

const props=defineProps({tree:{type:Object,required:true},options:Object})
const emit=defineEmits(['edit'])
const root=ref(null),viewport=ref(null),fullscreen=ref(false)
const selected=shallowRef(null),actions=ref(null)
const layout=computed(()=>decisionTreeLayout(props.tree,chartMeasure(),props.options))
const manual=computed(()=>props.tree.nodes.some(node=>node.is_manual))
const zoom=ref(null),width=ref(0)
const fit=computed(()=>Math.min(1,width.value/layout.value.width))
const scale=computed(()=>zoom.value==='fit'?fit.value:zoom.value??Math.max(.8,fit.value))
const pannable=computed(()=>layout.value.width*scale.value>width.value)
const canExpand=document.fullscreenEnabled
let observer,drag,moved=false

async function selectNode(event,node){
  if(event.type==='click'&&moved)return
  const anchor=event.currentTarget
  if(selected.value?.anchor===anchor){dismiss();return}
  const {scrollLeft,scrollTop}=viewport.value
  selected.value={node,anchor,scrollLeft,scrollTop}
  await nextTick()
  const menu=actions.value
  if(!menu)return
  const box=anchor.getBoundingClientRect(),area=root.value.getBoundingClientRect()
  const {offsetWidth:w,offsetHeight:h}=menu
  // 优先用节点侧边的空白，保留分支标签。相邻卡片过近时再放到下方或上方。
  const side=[1,-1].find(direction=>{
    const gap=direction===1?area.right-box.right:box.left-area.left
    return gap>=w+10&&!layout.value.nodes.some(other=>other.depth===node.depth&&
      direction*(other.x-node.x)>0&&Math.abs(other.x-node.x)*scale.value<box.width+w+12)
  })
  const left=side===1?box.right+8:side===-1?box.left-w-8:box.left+(box.width-w)/2
  const bottom=Math.min(innerHeight,area.bottom)
  const top=side?box.top+(box.height-h)/2:box.bottom+h+8<=bottom?box.bottom+8:box.top-h-8
  menu.style.left=Math.max(0,Math.min(area.width-w,left-area.left))+'px'
  menu.style.top=Math.max(0,Math.max(0,Math.min(bottom-h,top))-area.top)+'px'
  menu.querySelector('button').focus({preventScroll:true})
}
function onScroll(){
  // 浏览器为点击目标自动滚动后，scroll 事件可能排在 click 后到达。
  const current=selected.value
  if(current&&(current.scrollLeft!==viewport.value.scrollLeft||current.scrollTop!==viewport.value.scrollTop))selected.value=null
}
function dismiss(){
  selected.value?.anchor.focus({preventScroll:true})
  selected.value=null
}
function closeOutside(event){
  if(selected.value&&!actions.value?.contains(event.target)&&!selected.value.anchor.contains(event.target))selected.value=null
}
async function edit(action){
  const {node_id}=selected.value.node
  selected.value=null
  if(document.fullscreenElement===root.value)await expand()
  emit('edit',{action,node:node_id})
}
function reveal(node){
  const card=viewport.value.querySelector('[data-node-id="'+node+'"]')
  if(!card)return
  card.focus({preventScroll:true})
  card.scrollIntoView({block:'center',inline:'nearest'})
}
defineExpose({reveal})

// 默认保留可读字号。宽树从根节点开始浏览，手动缩放保留当前横向中心。
async function resize(){
  const el=viewport.value
  if(!el||width.value===el.clientWidth)return
  selected.value=null
  width.value=el.clientWidth
  await nextTick()
  if(!el.contains(document.activeElement))el.scrollLeft=(el.scrollWidth-el.clientWidth)/2
}
async function setZoom(value){
  const el=viewport.value
  const center=(el.scrollLeft+el.clientWidth/2)/el.scrollWidth
  const top=el.scrollTop/el.scrollHeight
  zoom.value=value
  await nextTick()
  el.scrollLeft=center*el.scrollWidth-el.clientWidth/2
  el.scrollTop=top*el.scrollHeight
}
async function expand(){
  try{
    if(fullscreen.value)await document.exitFullscreen()
    else await root.value.requestFullscreen()
  }catch{ElMessage.error('浏览器未能切换决策树全屏显示')}
}
function onFullscreen(){
  selected.value=null
  fullscreen.value=document.fullscreenElement===root.value
}
onMounted(()=>{
  observer=new ResizeObserver(resize)
  observer.observe(viewport.value)
  document.addEventListener('fullscreenchange',onFullscreen)
  document.addEventListener('pointerdown',closeOutside,true)
})
onBeforeUnmount(()=>{
  observer?.disconnect()
  document.removeEventListener('fullscreenchange',onFullscreen)
  document.removeEventListener('pointerdown',closeOutside,true)
})
function start(event){
  moved=false
  if(event.button!==0||event.pointerType!=='mouse')return
  const el=viewport.value
  if(el.scrollWidth<=el.clientWidth&&el.scrollHeight<=el.clientHeight)return
  drag={x:event.clientX,y:event.clientY,left:el.scrollLeft,top:el.scrollTop,id:event.pointerId}
  // 在卡片上按下时保留点击目标，超过拖动距离后只平移画布。
  const target=event.target.closest('.tree-node')||el
  target.setPointerCapture(event.pointerId)
  event.preventDefault()
}
function move(event){
  if(drag?.id!==event.pointerId)return
  const dx=drag.x-event.clientX,dy=drag.y-event.clientY
  if(!moved&&Math.hypot(dx,dy)<4)return
  moved=true
  viewport.value.scrollLeft=drag.left+dx
  viewport.value.scrollTop=drag.top+dy
}
</script>

<template>
  <section ref="root" class="decision-tree" aria-label="拟合决策树">
    <div class="tree-tools">
      <h3>{{options?.title||'拟合决策树'}}</h3>
      <span class="muted">{{layout.levels}} 层 · {{tree.nodes.length}} 个节点</span>
      <span class="muted">点击节点可分裂或剪枝</span>
      <span v-if="manual" class="manual-key">手工调整</span>
      <span v-if="options?.show_stats!==false" class="risk-key">坏样本率低<i/>高</span>
      <el-button-group size="small" aria-label="决策树视图">
        <el-button :icon="Minus" title="缩小" aria-label="缩小决策树" :disabled="scale<=.25" @click="setZoom(Math.max(.25,scale-.25))"/>
        <el-button title="恢复原始大小" aria-label="决策树原始大小" @click="setZoom(1)">{{Math.round(scale*100)}}%</el-button>
        <el-button :icon="Plus" title="放大" aria-label="放大决策树" :disabled="scale>=3" @click="setZoom(Math.min(3,scale+.25))"/>
        <el-button :icon="ScaleToOriginal" @click="setZoom('fit')">适应宽度</el-button>
        <el-button v-if="canExpand" :icon="FullScreen" :aria-label="fullscreen?'退出全屏':'全屏查看决策树'"
          :title="fullscreen?'退出全屏':'全屏查看决策树'" @click="expand"/>
      </el-button-group>
    </div>
    <div ref="viewport" class="tree-viewport" tabindex="0" aria-label="决策树，可拖动或使用方向键浏览"
         @pointermove="move" @lostpointercapture="drag=null" @scroll="onScroll">
      <svg :viewBox="'0 0 '+layout.width+' '+layout.height" :width="layout.width*scale" :height="layout.height*scale"
           aria-label="决策树图" role="group" :class="{pannable}" @pointerdown="start">
        <g v-for="edge in layout.edges" :key="edge.target.node_id" class="branch" :class="{manual:edge.manual}">
          <title>节点 {{edge.source.node_id}} → {{edge.target.node_id}}　{{edge.label}}</title>
          <path :d="edge.path" fill="none" stroke="currentColor" stroke-width="1.6"/>
          <rect :x="edge.target.x-edge.labelWidth/2" :y="edge.y-edge.labelHeight/2"
                :width="edge.labelWidth" :height="edge.labelHeight" stroke="currentColor"/>
          <text v-for="(line,i) in edge.lines" :key="i" :x="edge.target.x" :y="edge.y+(i-(edge.lines.length-1)/2)*17">{{line}}</text>
        </g>
        <g v-for="node in layout.nodes" :key="node.node_id" class="tree-node" :class="{leaf:node.is_leaf,manual:node.is_manual}"
           role="button" tabindex="0" :aria-label="'节点 '+node.node_id+'，'+node.condition" :aria-expanded="selected?.node===node"
           @click="selectNode($event,node)" @keydown.enter.prevent="selectNode($event,node)" @keydown.space.prevent="selectNode($event,node)"
           :data-node-id="node.node_id" :transform="'translate('+node.x+' '+node.y+')'">
          <title>节点 {{node.node_id}}{{node.is_manual?'（手工调整）':''}}　{{node.condition}}
好样本 {{node.good_count.toLocaleString()}}　坏样本 {{node.bad_count.toLocaleString()}}</title>
          <rect class="card" :x="-layout.cardWidth/2" :width="layout.cardWidth" :height="node.height"
                :style="{'--fill':node.fill_color,'--tone':node.risk>0?'var(--chart-bad)':'#8697ff','--tint':(8+Math.abs(node.risk)*23)+'%'}"/>
          <rect :x="-layout.cardWidth/2" :width="layout.cardWidth" :height="node.header" fill="currentColor"/>
          <circle :cx="18-layout.cardWidth/2" :cy="node.header/2" r="11" fill="var(--ink)"/>
          <text :x="18-layout.cardWidth/2" :y="node.header/2" :font-size="node.node_id>99?9:11" fill="currentColor">{{node.node_id}}</text>
          <text v-for="(line,i) in node.lines" :key="i" x="12" :y="node.header/2+(i-(node.lines.length-1)/2)*17" fill="var(--ink)">{{line}}</text>
          <g v-for="([label,value],i) in node.metrics" :key="label" :transform="'translate(0 '+(node.header+15+i*19)+')'">
            <text x="-9" text-anchor="end">{{label}}</text>
            <text x="9" text-anchor="start">{{value}}</text>
          </g>
        </g>
      </svg>
    </div>
    <div v-if="selected" ref="actions" class="node-actions" role="group" :aria-label="'节点 '+selected.node.node_id+' 操作'"
         @keydown.esc.stop.prevent="dismiss" @focusout="!$event.currentTarget.contains($event.relatedTarget)&&(selected=null)">
      <strong>节点 {{selected.node.node_id}}</strong>
      <el-button size="small" type="primary" @click="edit('split')">分裂</el-button>
      <el-button size="small" :disabled="selected.node.is_leaf" :title="selected.node.is_leaf?'叶节点没有可剪除的分支':'移除该节点的所有下级分支'" @click="edit('prune')">剪枝</el-button>
    </div>
  </section>
</template>

<style scoped>
.decision-tree{position:relative;min-width:0;margin-bottom:16px;background:var(--surface);font-size:var(--font-caption)}
.node-actions{display:flex;align-items:center;gap:6px;position:absolute;z-index:2;padding:6px;background:var(--surface);border:1px solid var(--border);box-shadow:0 3px 12px var(--shadow);white-space:nowrap}
.node-actions strong{margin:0 6px}
.node-actions .el-button{margin:0}
.tree-node{cursor:pointer}
.tree-node:hover,.tree-node:focus,.tree-node[aria-expanded=true]{outline:2px solid var(--accent-text);outline-offset:3px}
.decision-tree:fullscreen{display:flex;flex-direction:column;margin:0;padding:14px}
.tree-tools{display:flex;align-items:center;gap:6px 14px;flex-wrap:wrap;margin-bottom:8px}
.tree-tools h3{margin:0;overflow-wrap:anywhere}
.tree-tools .el-button-group{margin-left:auto;display:flex;flex-wrap:wrap}
.tree-tools .el-button{padding-inline:9px}
.risk-key,.manual-key{display:inline-flex;align-items:center;gap:6px;color:var(--muted)}
.risk-key i{width:72px;height:9px;background:linear-gradient(90deg,#a9b3fa,#e4e6fc,#f6a6a5)}
.manual-key:before{content:'';width:10px;height:10px;background:var(--danger)}
.tree-viewport{overflow:auto;max-height:max(520px,76vh);border:1px solid var(--line-soft);background:var(--soft)}
.decision-tree:fullscreen .tree-viewport{flex:1;max-height:none}
.tree-viewport svg{display:block;margin:auto;user-select:none;font-size:12px;font-variant-numeric:tabular-nums}
.tree-viewport .pannable{cursor:grab}
.tree-viewport .pannable:active{cursor:grabbing}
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
