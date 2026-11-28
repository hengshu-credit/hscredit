<script setup>
import {computed} from 'vue'
import OptionalParameters from './OptionalParameters.vue'

const props=defineProps({method:String,options:Object,catalog:Object})
const emit=defineEmits(['change'])
const entry=computed(()=>props.catalog[props.method])
const composite=computed(()=>props.method==='CompositeFeatureSelector')
const stages=computed(()=>props.options?.selectors??entry.value.defaults.options.selectors??[])
const options=computed(()=>Object.fromEntries(Object.entries(props.options||{}).filter(([name])=>name!=='selectors')))
const children=computed(()=>Object.entries(props.catalog).filter(([op,s])=>s.selector_options&&op!=='CompositeFeatureSelector'))
function save(values,extra){
  emit('change',{...extra.filter,...(composite.value?{selectors:stages.value}:{})})
}
function setStages(next){emit('change',{...options.value,selectors:next})}
function replace(i,stage){setStages(stages.value.map((s,j)=>i===j?stage:s))}
function move(i,d){
  const list=stages.value.slice()
  list.splice(i+d,0,...list.splice(i,1))
  setStages(list)
}
</script>
<template>
  <OptionalParameters row-editor context="feature-selector" :title="entry.label+'参数'" :specs="[]" :values="{}"
    :extensions="{filter:{label:entry.label,params:entry.selector_options}}" :overrides="{filter:options}" @apply="save"/>
  <div v-if="composite" class="selector-stages">
    <label>子筛选器</label>
    <div v-for="(stage,i) in stages" :key="i+':'+stage.method" class="selector-stage">
      <el-select :model-value="stage.method" :aria-label="'第 '+(i+1)+' 个子筛选器'" filterable
        @change="method=>replace(i,{method})"><el-option v-for="[method,s] in children" :key="method" :value="method" :label="s.label"/></el-select>
      <div><FlowSelectorOptions :method="stage.method" :catalog="catalog" :options="stage.options||{}" @change="options=>replace(i,{...stage,options})"/>
        <el-button link :disabled="!i" @click="move(i,-1)">上移</el-button>
        <el-button link :disabled="i===stages.length-1" @click="move(i,1)">下移</el-button>
        <el-button link type="danger" @click="setStages(stages.filter((_,j)=>j!==i))">移除</el-button></div>
    </div>
    <el-button @click="setStages([...stages,{method:'NullSelector'}])">添加子筛选器</el-button>
  </div>
</template>
<style scoped>
.selector-stages{display:grid;gap:8px}.selector-stages>label{font-size:var(--font-caption);color:var(--muted)}.selector-stage{border-left:2px solid var(--border);padding-left:8px}.selector-stage>div:last-child{display:flex;gap:6px;flex-wrap:wrap}.selector-stage .el-button{margin-left:0}
</style>
