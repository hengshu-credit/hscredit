<script setup>
import {computed,ref,useId,watch} from 'vue'
import FlowPaletteBranch from './FlowPaletteBranch.vue'
import FlowResizablePanel from './FlowResizablePanel.vue'

const props=defineProps({groups:Object,activeKey:String})
const query=defineModel('query')
const emit=defineEmits(['add','preview','forget-custom'])
const treeId=useId()
const expanded=ref(new Set())
const pickedGroup=ref('')
const branches=computed(()=>{
  const roots=[],savedRoot={name:'自定义算子',path:'自定义算子',items:[],children:[]}
  for(const [name,operators] of Object.entries(props.groups)){
    const root={name,path:name,items:[],children:[]},subgroups=new Map()
    const saved={name,path:savedRoot.path+'/'+name,subgroup:true,items:[]}
    for(const item of operators){
      if(item.presetId){saved.items.push(item);continue}
      // 自定义入口与内置算子同层；保存的模板单独收进底部算子库。
      if(item.custom||!item.subgroup){root.items.push(item);continue}
      if(!subgroups.has(item.subgroup)){
        const branch={name:item.subgroup,path:name+'/'+item.subgroup,subgroup:true,items:[]}
        subgroups.set(item.subgroup,branch);root.children.push(branch)
      }
      subgroups.get(item.subgroup).items.push(item)
    }
    if(root.items.length||root.children.length)roots.push(root)
    if(saved.items.length)savedRoot.children.push(saved)
  }
  if(savedRoot.children.length)roots.push(savedRoot)
  return roots
})
const activePath=computed(()=>{
  if(pickedGroup.value)return pickedGroup.value
  for(const root of branches.value)for(const branch of [root,...root.children,...root.children.flatMap(c=>c.children||[])]){
    if(branch.items.some(item=>(item.presetId||item.op)===props.activeKey))return branch.path
  }
  return ''
})
watch(()=>props.activeKey,()=>{pickedGroup.value=''})
const searchCollapsed=ref(new Set())
const searchTerm=computed(()=>(query.value||'').trim().toLowerCase())
watch(searchTerm,()=>searchCollapsed.value.clear())
function isExpanded(group){
  return searchTerm.value?!searchCollapsed.value.has(group):expanded.value.has(group)
}
function toggleGroup(group){
  pickedGroup.value=group
  const state=searchTerm.value?searchCollapsed.value:expanded.value
  if(state.has(group))state.delete(group)
  else state.add(group)
}
function add(item,path){
  pickedGroup.value=path
  emit('add',item.op,null,item.presetId)
}
</script>
<template>
  <FlowResizablePanel class="flow-palette" aria-label="节点选择器" storage-key="flow-palette-width" resize-label="调整节点选择器宽度"
    edge="right" :default-width="216" :min-width="148" :max-width="420" :max-fraction=".42">
    <div class="palette-search">
      <el-input v-model="query" placeholder="搜索算子" aria-label="搜索算子" clearable/>
    </div>
    <div class="palette-scroll">
      <FlowPaletteBranch v-for="branch in branches" :key="branch.path" :branch="branch" :active-key="activeKey" :active-path="activePath"
        :is-expanded="isExpanded" :tree-id="treeId" @toggle="toggleGroup" @preview="(item,path)=>{pickedGroup=path;emit('preview',item.op,item.presetId)}" @add="add" @forget-custom="id=>emit('forget-custom',id)"/>
      <p v-if="searchTerm && !branches.length" class="palette-empty" role="status">未找到匹配的算子</p>
    </div>
  </FlowResizablePanel>
</template>
<style scoped>
.flow-palette{display:flex;flex-direction:column;flex:0 0 var(--flow-panel-width);min-width:0;min-height:0;background:var(--surface);border-right:1px solid var(--border)}
.palette-search{padding:12px 12px 6px}
.palette-scroll{flex:1;min-height:0;overflow:auto;padding:0 8px 10px;overscroll-behavior:contain}
.palette-empty{color:var(--muted);font-size:12px;padding:4px}
@container(max-width:540px){.flow-palette{flex-basis:120px;border-right:0;border-bottom:1px solid var(--border)}.flow-palette :deep(.panel-resize){display:none}}
</style>
