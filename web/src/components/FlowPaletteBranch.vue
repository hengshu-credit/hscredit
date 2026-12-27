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
  <section class="palette-group" :class="{subgroup:branch.subgroup}" :style="branch.subgroup?undefined:{'--category-color':categoryStyle(branch.name).color}">
    <component :is="branch.subgroup?'h4':'h3'"><button type="button" class="group-toggle"
      :aria-current="activePath===branch.path||activePath.startsWith(branch.path+'/')?'true':undefined"
      :aria-expanded="isExpanded(branch.path)" :aria-controls="treeId+'-'+branch.path" @click="emit('toggle',branch.path)">
      <el-icon v-if="!branch.subgroup" class="group-icon" aria-hidden="true"><component :is="categoryStyle(branch.name).icon"/></el-icon>
      <span>{{branch.name}}</span>
      <span class="group-count" aria-hidden="true">{{count}}</span>
      <el-icon class="group-arrow" aria-hidden="true"><ArrowRight/></el-icon>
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
        <button v-if="!item.unavailable" type="button" class="operator-add" :aria-label="'添加'+label(item)" :title="'添加'+label(item)+'到画布'" @click="emit('add',item,branch.path)">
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
.palette-group{min-width:0;margin-bottom:2px}
.palette-group :is(h3,h4){margin:0}
.group-toggle,.operator-button{display:flex;align-items:center;width:100%;border:0;background:transparent;text-align:left;font:inherit;color:var(--text)}
.group-toggle{gap:7px;min-height:36px;padding:4px 6px;font-size:13px;cursor:pointer}
.group-toggle span{min-width:0;overflow-wrap:anywhere}
.group-count{flex:none;font-size:12px;margin-left:auto;font-weight:400;color:var(--muted);font-variant-numeric:tabular-nums}
.group-arrow{flex:none;font-size:10px;color:var(--muted)}.group-toggle[aria-expanded=true] .group-arrow{transform:rotate(90deg)}
.group-toggle .group-icon{flex:none;font-size:15px;width:23px;height:23px;color:color-mix(in srgb,var(--category-color) 62%,var(--text));background:color-mix(in srgb,var(--category-color) 13%,var(--surface))}
.group-items{display:grid;gap:2px;padding:2px 0 2px 7px;margin:0 0 5px 17px;border-left:1px solid var(--line-soft)}
.subgroup .group-items{margin-left:6px}
.subgroup .group-toggle{min-height:31px;color:var(--muted);font-size:12px}
.operator-row{display:flex;align-items:center;min-width:0}
.operator-row small{color:var(--muted);white-space:nowrap;font-size:11px;padding:0 3px}
.operator-button{flex:1;min-width:0;overflow-wrap:anywhere;padding:5px 6px;min-height:30px;font-size:13px;cursor:grab}
.operator-button.unavailable{color:var(--muted);cursor:pointer}
.operator-add{flex:none;display:grid;place-items:center;width:26px;height:26px;background:none;border:0;color:var(--muted);cursor:pointer;font-size:14px;padding:0}
.operator-row:is(:hover,:focus-within,:has(.operator-button[aria-current=true])){background:var(--accent-soft)}
.operator-row:hover .operator-button,.operator-row:focus-within .operator-button,.operator-button[aria-current=true]{color:var(--accent-text)}
.operator-add:is(:hover,:focus-visible){color:var(--accent-text);background:var(--surface)}
.group-toggle:is(:hover,:focus-visible,[aria-current=true]){background:var(--accent-soft);color:var(--accent-text)}
button:focus-visible{outline:2px solid var(--accent-text);outline-offset:-2px}
@container palette-list (max-width:155px){
  .group-toggle{gap:4px;padding-inline:3px}
  .group-count{display:none}
  .group-arrow{margin-left:auto}
  .group-items,.subgroup .group-items{padding-left:3px;margin-left:3px}
  .operator-button{font-size:12px;padding-inline:3px}
  .operator-add{width:22px}
}
</style>
