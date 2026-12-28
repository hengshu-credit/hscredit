<script setup>
import {computed} from 'vue'
import {ArrowRight,Plus} from '@element-plus/icons-vue'
import {categoryStyle} from '../flow-categories'
import {operatorTitle} from '../flow-node-display'

const props=defineProps({branch:Object,activeKey:String,activePath:String,isExpanded:Function,treeId:String})
const emit=defineEmits(['toggle','preview','add','forget-custom'])
const entries=computed(()=>[...props.branch.children||[],...props.branch.items])
const count=computed(()=>props.branch.items.length+(props.branch.children||[]).reduce((n,child)=>n+child.items.length,0))
const label=item=>item.presetId?item.label:operatorTitle(item.op,item)
function dragOperator(e,item){
  e.dataTransfer.effectAllowed='copy'
  e.dataTransfer.setData('application/hscredit-operator',item.op)
  if(item.presetId)e.dataTransfer.setData('application/hscredit-preset',item.presetId)
}
</script>
<template>
  <section class="palette-group">
    <component :is="branch.subgroup?'h4':'h3'"><button type="button" class="group-toggle" :title="branch.name+' · '+count+' 个节点'"
      :aria-current="activePath===branch.path||activePath.startsWith(branch.path+'/')?'true':undefined"
      :aria-expanded="isExpanded(branch.path)" :aria-controls="treeId+'-'+branch.path" @click="emit('toggle',branch.path)">
      <el-icon class="group-arrow" aria-hidden="true"><ArrowRight/></el-icon>
      <el-icon v-if="!branch.subgroup" class="group-icon" aria-hidden="true"><component :is="categoryStyle(branch.name).icon"/></el-icon>
      <span>{{branch.name}}</span>
    </button></component>
    <div v-show="isExpanded(branch.path)" :id="treeId+'-'+branch.path" class="group-items">
      <template v-for="item in entries" :key="item.path||item.presetId||item.op">
      <FlowPaletteBranch v-if="item.path" :branch="item" :active-key="activeKey" :active-path="activePath"
        :is-expanded="isExpanded" :tree-id="treeId" @toggle="path=>emit('toggle',path)" @preview="(item,path)=>emit('preview',item,path)" @add="(item,path)=>emit('add',item,path)" @forget-custom="id=>emit('forget-custom',id)"/>
      <div v-else class="operator-row">
        <button type="button" class="operator-button" :draggable="!item.unavailable" :class="{unavailable:item.unavailable}"
          :title="item.unavailable||[item.guide?.purpose,'单击查看初始配置，双击或拖入画布添加'].filter(Boolean).join(' ')" :aria-label="label(item)"
          :aria-current="(item.presetId||item.op)===activeKey?'true':undefined"
          @dragstart="dragOperator($event,item)" @click="emit('preview',item,branch.path)" @dblclick="!item.unavailable&&emit('add',item,branch.path)">{{label(item)}}</button>
        <button v-if="!item.unavailable" type="button" class="operator-add" draggable="true" :aria-label="'添加'+label(item)"
          :title="'拖动或单击添加'+label(item)+'到画布'" @dragstart="dragOperator($event,item)" @click="emit('add',item,branch.path)">
          <span aria-hidden="true">⠿</span>
          <el-icon aria-hidden="true"><Plus/></el-icon>
        </button>
        <small v-else :title="item.unavailable">不可用</small>
        <el-button v-if="item.presetId" link :aria-label="'移除模板'+item.label" title="移除模板" @click="emit('forget-custom',item.presetId)">×</el-button>
      </div>
      </template>
    </div>
  </section>
</template>
<style scoped>
.palette-group{--guide-muted:color-mix(in srgb,var(--accent-text) 26%,var(--surface));--group-guide:var(--guide-muted);position:relative;min-width:0;margin-bottom:4px}
.palette-group::before{content:'';position:absolute;inset-block:0;inset-inline-start:0;width:2px;background:var(--group-guide);z-index:1;pointer-events:none}
.palette-group:is(:hover,:focus-within,:has(.group-toggle[aria-current=true])){--group-guide:var(--accent-text)}
.palette-group :is(h3,h4){margin:0}
.group-toggle,.operator-button{display:flex;align-items:center;width:100%;border:0;background:transparent;text-align:left;font:inherit;color:var(--text)}
.group-toggle{position:relative;gap:8px;min-height:32px;padding:4px 6px;font-size:13px;cursor:pointer}
.group-toggle span{min-width:0;overflow-wrap:anywhere}
.group-arrow{flex:none;font-size:10px;color:var(--muted)}.group-toggle[aria-expanded=true] .group-arrow{transform:rotate(90deg)}
.group-icon{flex:none;font-size:16px;color:var(--muted)}
.group-items{display:grid;gap:4px;padding:1px 0 0 20px}
.operator-row{
  display:flex;align-items:center;min-width:0;
  border:1px solid var(--line-soft);border-inline-start:2px solid var(--guide-muted);
  background:var(--surface);
}
.operator-row small{color:var(--muted);white-space:nowrap;font-size:11px;padding:0 3px}
.operator-button{flex:1;min-width:0;overflow-wrap:anywhere;padding:5px 7px;min-height:28px;font-size:13px;cursor:grab}
.operator-button.unavailable{color:var(--muted);opacity:.65;cursor:pointer}
.operator-add{flex:none;display:grid;place-items:center;width:24px;height:26px;background:none;border:0;color:var(--muted);cursor:grab;font-size:13px;padding:0}
.operator-add .el-icon,.operator-add:is(:hover,:focus-visible) span{display:none}
.operator-add:is(:hover,:focus-visible) .el-icon{display:inline-flex;color:var(--accent-text)}
.operator-row:is(:hover,:focus-within,:has(.operator-button[aria-current=true])){
  border-inline-start-color:var(--accent-text);background:var(--accent-soft);
}
.operator-row:hover .operator-button,.operator-row:focus-within .operator-button,.operator-button[aria-current=true]{color:var(--accent-text)}
.group-toggle:is(:hover,:focus-visible,[aria-current=true]){background:var(--accent-soft);color:var(--accent-text)}
.group-toggle[aria-current=true] .el-icon{color:inherit}
button:focus-visible{outline:2px solid var(--accent-text);outline-offset:-2px}
@container palette-list (max-width:155px){
  .group-toggle{gap:4px;padding-inline:3px}
  .group-items{padding-left:8px}
  .operator-button{font-size:12px;padding-inline:3px}
  .operator-add{width:22px}
}
</style>
