<script setup>
import {computed,ref,shallowRef,onMounted,onBeforeUnmount,nextTick} from 'vue'
import {FullScreen,Minus,Plus,ScaleToOriginal} from '@element-plus/icons-vue'
import {ElMessage} from 'element-plus'
import {chartMeasure} from '../chart-layout'
import TreeNodePopup from './TreeNodePopup.vue'
import {anchoredTreeView,decisionTreeLayout} from '../decision-tree'

const props=defineProps({tree:{type:Object,required:true},options:Object,editor:Object,applyEdit:Function})
const root=ref(null),viewport=ref(null),overlays=ref(null),fullscreen=ref(false)
const selected=shallowRef(null),anchor=shallowRef(null)
const layout=computed(()=>decisionTreeLayout(props.tree,chartMeasure(),props.options))
const manual=computed(()=>props.tree.nodes.some(node=>node.is_manual))
const zoom=ref(null),width=ref(0)
const fit=computed(()=>Math.min(1,width.value/layout.value.width))
const scale=computed(()=>zoom.value==='fit'?fit.value:zoom.value??Math.max(.8,fit.value))
const pannable=computed(()=>layout.value.width*scale.value>width.value)
const canExpand=document.fullscreenEnabled
let observer,drag,moved=false,pageTop

const view=computed(()=>anchor.value&&anchoredTreeView(layout.value,anchor.value))
function selectNode(event,node){
  if(event.type==='click'&&moved)return
  const target=event.currentTarget
  if(selected.value?.target===target){
    if(event.type!=='contextmenu')dismiss()
    return
  }
  selected.value={node,target}
}
function dismiss(){
  selected.value?.target.focus({preventScroll:true})
  selected.value=null
}
async function apply(edit,signal,commit){
  await props.applyEdit(edit,signal,()=>{
    // 只在拟合成功时捕获当前实际位置，等待响应期间的滚动也应保留。
    const el=viewport.value,area=el.getBoundingClientRect()
    const card=selected.value.target.getBoundingClientRect()
    commit()
    zoom.value=scale.value
    anchor.value={id:edit.node,scale:scale.value,
      left:el.scrollLeft,top:el.scrollTop,width:el.clientWidth,height:el.clientHeight,
      x:card.left+card.width/2-area.left-el.clientLeft,
      y:card.top+card.height/2-area.top-el.clientTop}
    nextTick(()=>{
      if(!viewport.value||!view.value)return
      el.scrollLeft=view.value.left
      el.scrollTop=view.value.top
      // 上方列表已展开或旧报告收起时，补偿其高度变化。
      const shift=el.getBoundingClientRect().top-area.top
      if(!fullscreen.value&&Math.abs(shift)>1)window.scrollBy(0,shift)
      dismiss()
    })
  })
}

// 默认保留可读字号。宽树从根节点开始浏览，手动缩放保留当前横向中心。
async function resize(){
  const el=viewport.value
  if(!el||width.value===el.clientWidth)return
  width.value=el.clientWidth
  await nextTick()
  if(!view.value&&!el.contains(document.activeElement))el.scrollLeft=(el.scrollWidth-el.clientWidth)/2
}
async function setZoom(value){
  const el=viewport.value
  const center=(el.scrollLeft+el.clientWidth/2)/el.scrollWidth
  const top=el.scrollTop/el.scrollHeight
  anchor.value=null
  zoom.value=value
  await nextTick()
  el.scrollLeft=center*el.scrollWidth-el.clientWidth/2
  el.scrollTop=top*el.scrollHeight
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
  if(!fullscreen.value&&pageTop!=null){
    window.scrollTo(0,pageTop)
    pageTop=null
  }
}
onMounted(()=>{
  observer=new ResizeObserver(resize)
  observer.observe(viewport.value)
  document.addEventListener('fullscreenchange',onFullscreen)
})
onBeforeUnmount(()=>{
  observer?.disconnect()
  document.removeEventListener('fullscreenchange',onFullscreen)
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
      <span class="muted">单击或右键点击节点可分裂、剪枝</span>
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
         @pointermove="move" @lostpointercapture="drag=null">
      <div class="tree-stage" :class="{anchored:view}" :style="view?.style">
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
           role="button" tabindex="0" :aria-label="'节点 '+node.node_id+'，'+node.condition" :aria-expanded="selected?.node===node" aria-haspopup="dialog"
           @click="selectNode($event,node)" @contextmenu.stop.prevent="selectNode($event,node)"
           @keydown.enter.prevent="selectNode($event,node)" @keydown.space.prevent="selectNode($event,node)"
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
    </div>
    <!-- 为下拉层保留独立挂载点，避免弹窗销毁时移除 Vue 用于更新树图的相邻节点。 -->
    <div ref="overlays"/>
    <TreeNodePopup v-if="selected" :key="selected.node.node_id" :selection="selected" :layout="layout" :scale="scale"
                   :root="root" :overlays="overlays" :editor="editor" :apply-edit="apply" @dismiss="dismiss"/>
  </section>
</template>

<style scoped>
.decision-tree{position:relative;min-width:0;margin-bottom:16px;background:var(--surface);font-size:var(--font-caption)}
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
.tree-viewport{overflow:auto;overflow-anchor:none;max-height:max(520px,76vh);border:1px solid var(--line-soft);background:var(--soft)}
.decision-tree:fullscreen .tree-viewport{flex:1;max-height:none}
.tree-viewport svg{display:block;margin:auto;user-select:none;font-size:12px;font-variant-numeric:tabular-nums}
.tree-stage.anchored svg{margin:0}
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
