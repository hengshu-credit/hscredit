<script setup>
import {computed} from 'vue'
import {ArrowRight} from '@element-plus/icons-vue'
import {categoryStyle} from '../flow-categories'

const props=defineProps({branch:Object,activeKey:String,activePath:String,isExpanded:Function,treeId:String})
const emit=defineEmits(['toggle','preview','add','forget-custom'])
const entries=computed(()=>[...props.branch.children||[],...props.branch.items])
function dragOperator(e,item){
  e.dataTransfer.effectAllowed='copy'
  e.dataTransfer.setData('application/hscredit-operator',item.op)
  if(item.presetId)e.dataTransfer.setData('application/hscredit-preset',item.presetId)
}
</script>
<template>
  <section class="palette-group">
    <component :is="branch.subgroup?'h4':'h3'"><button type="button" class="group-toggle"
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
          :title="item.unavailable||'单击查看初始配置，双击或拖入画布添加'" :aria-label="item.label"
          :aria-current="(item.presetId||item.op)===activeKey?'true':undefined"
          @dragstart="dragOperator($event,item)" @click="emit('preview',item,branch.path)" @dblclick="!item.unavailable&&emit('add',item,branch.path)">{{item.label}} <span aria-hidden="true">⠿</span></button>
        <el-button v-if="item.presetId" link :aria-label="'移除模板'+item.label" title="移除模板" @click="emit('forget-custom',item.presetId)">×</el-button>
      </div>
      </template>
    </div>
  </section>
</template>
<style scoped>
.palette-group{--guide-muted:color-mix(in srgb,var(--accent-text) 26%,var(--surface));--group-guide:var(--guide-muted);position:relative;margin-bottom:4px}
.palette-group::before{content:'';position:absolute;inset-block:0;inset-inline-start:0;width:2px;background:var(--group-guide);z-index:1;pointer-events:none}
.palette-group:is(:hover,:focus-within,:has(.group-toggle[aria-current=true])){--group-guide:var(--accent-text)}
.palette-group :is(h3,h4){margin:0}
.group-toggle,.operator-button{display:flex;align-items:center;width:100%;border:0;background:transparent;text-align:left;font:inherit;color:var(--text)}
.group-toggle{position:relative;gap:8px;min-height:32px;padding:4px 6px;font-size:13px;cursor:pointer}
.group-arrow{flex:none;font-size:10px;color:var(--muted)}.group-toggle[aria-expanded=true] .group-arrow{transform:rotate(90deg)}
.group-icon{flex:none;font-size:16px;color:var(--muted)}
.group-items{display:grid;gap:4px;padding:1px 0 0 20px}
.operator-button{justify-content:space-between;gap:4px;padding:5px 7px;min-height:28px;font-size:13px;cursor:grab}
.operator-row{
  display:flex;align-items:center;min-width:0;
  border:1px solid var(--line-soft);border-inline-start:2px solid var(--guide-muted);
  background:var(--surface);
}
.operator-row .operator-button{min-width:0;overflow-wrap:anywhere}
.operator-row .operator-button.unavailable{color:var(--muted);opacity:.65;cursor:pointer}
.operator-row:hover,.operator-row:focus-within,.operator-row:has(.operator-button[aria-current=true]){
  border-inline-start-color:var(--accent-text);background:var(--accent-soft);
}
.operator-row:hover .operator-button,.operator-row:focus-within .operator-button,.operator-button[aria-current=true]{color:var(--accent-text)}
.operator-button span{color:var(--muted)}
.custom-help{font-size:12px;line-height:1.5;margin:5px 7px;color:var(--muted)}
.group-toggle:is(:hover,:focus-visible,[aria-current=true]){background:var(--accent-soft);color:var(--accent-text)}
.group-toggle[aria-current=true] .el-icon{color:inherit}
.group-toggle:focus-visible,.operator-button:focus-visible{outline:2px solid var(--accent-text);outline-offset:-2px}
</style>
