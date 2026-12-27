<script setup>
import {computed,ref,useId,watch} from 'vue'
import {Search} from '@element-plus/icons-vue'
import FlowPaletteBranch from './FlowPaletteBranch.vue'
import FlowResizablePanel from './FlowResizablePanel.vue'

const props=defineProps({groups:Object,activeKey:String})
const query=defineModel('query')
const emit=defineEmits(['add','preview','forget-custom'])
const treeId=useId()
const expanded=ref(new Set())
const pickedGroup=ref('')
const count=computed(()=>Object.values(props.groups).reduce((n,items)=>n+items.length,0))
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
watch(()=>props.activeKey,()=>{
  pickedGroup.value=''
  if(!activePath.value)return
  const [root]=activePath.value.split('/')
  for(const path of [root,activePath.value]){
    expanded.value.add(path)
    searchCollapsed.value.delete(path)
  }
})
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
function collapse(){
  if(searchTerm.value)searchCollapsed.value=new Set(branches.value.map(branch=>branch.path))
  else expanded.value.clear()
}
function add(item,path){
  pickedGroup.value=path
  emit('add',item.op,null,item.presetId)
}
</script>
<template>
  <FlowResizablePanel class="flow-palette" aria-label="节点选择器" storage-key="flow-palette-width" resize-label="调整节点选择器宽度"
    edge="right" :default-width="226" :min-width="148" :max-width="420" :max-fraction=".42">
    <div class="palette-search">
      <div class="palette-title">
        <strong>节点库</strong><span aria-live="polite">{{count}} 个</span>
        <button v-if="branches.some(branch=>isExpanded(branch.path))" type="button" @click="collapse">收起全部</button>
      </div>
      <el-input v-model="query" :prefix-icon="Search" placeholder="搜索名称、分类或类名" aria-label="搜索算子" clearable/>
    </div>
    <div class="palette-scroll">
      <FlowPaletteBranch v-for="branch in branches" :key="branch.path" :branch="branch" :active-key="activeKey" :active-path="activePath"
        :is-expanded="isExpanded" :tree-id="treeId" @toggle="toggleGroup" @preview="(item,path)=>{pickedGroup=path;emit('preview',item.op,item.presetId)}" @add="add" @forget-custom="id=>emit('forget-custom',id)"/>
      <p v-if="searchTerm && !branches.length" class="palette-empty" role="status">未找到匹配的节点 <el-button type="primary" link @click="query=''">清空搜索</el-button></p>
    </div>
  </FlowResizablePanel>
</template>
<style scoped>
.flow-palette{display:flex;flex-direction:column;flex:0 0 var(--flow-panel-width);min-width:0;min-height:0;background:var(--surface);border-right:1px solid var(--border)}
.palette-search{padding:10px 12px}
.palette-title{container:palette-header / inline-size;display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:8px;font-size:12px;color:var(--muted)}
.palette-title strong{font-size:14px;color:var(--text)}
.palette-title button{border:0;background:none;padding:0;color:var(--accent-text);font-size:12px;cursor:pointer;margin-left:auto}
.palette-title button:hover{text-decoration:underline}
.palette-scroll{container:palette-list / inline-size;flex:1;min-height:0;overflow:auto;padding:0 8px 10px;overscroll-behavior:contain}
.palette-empty{color:var(--muted);font-size:12px;padding:4px}
@container palette-header (max-width:150px){.palette-title span{display:none}}
@container(max-width:540px){
  .flow-palette{flex-basis:144px;border-right:0;border-bottom:1px solid var(--border)}
  .flow-palette :deep(.panel-resize),.palette-title{display:none}
  .palette-search{padding:6px 10px}
}
</style>
