<script setup>
import {computed,ref,watch} from 'vue'
import {Filter,Search} from '@element-plus/icons-vue'
import {searchOptions} from '../header-filters'

const props=defineProps({column:Object,group:String,values:Array,options:Function})
const emit=defineEmits(['apply'])
const trigger=ref(null),input=ref(null),open=ref(false)
const query=ref(''),draft=ref(new Set()),page=ref(1)
const title=computed(()=>props.group?props.group+' / '+props.column.label:props.column.label)
const options=computed(()=>open.value?props.options(props.column):[])
const matches=computed(()=>searchOptions(options.value,query.value))
const limit=50
const shown=computed(()=>matches.value.slice((page.value-1)*limit,page.value*limit))
const matchedCount=computed(()=>matches.value.reduce((n,item)=>n+Number(draft.value.has(item.value)),0))
watch(matches,()=>page.value=1)
function start(){
  query.value=''
  draft.value=new Set(props.values)
  open.value=true
}
function selectMatches(checked){
  const selected=new Set(draft.value)
  for(const {value} of matches.value){
    if(checked)selected.add(value)
    else selected.delete(value)
  }
  draft.value=selected
}
function apply(values){
  emit('apply',props.column.key,values)
  open.value=false
  trigger.value?.focus({preventScroll:true})
}
</script>

<template>
  <span class="header-name" :title="column.label">{{column.label}}</span>
  <span class="header-filter" @mousedown.stop @click.stop>
    <el-popover v-model:visible="open" trigger="click" :persistent="false" placement="bottom-start" :width="282" popper-class="header-filter-popper"
      role="dialog" :title="'筛选'+title" :hide-after="0" @before-enter="start" @after-enter="input?.focus()">
      <template #reference>
        <button ref="trigger" type="button" :title="'筛选'+title" :aria-label="'筛选'+title" :aria-pressed="!!values?.length">
          <el-icon><Filter/></el-icon>
        </button>
      </template>
      <div class="filter-panel" @keydown.esc.stop="open=false;trigger?.focus()">
        <el-input ref="input" v-model="query" :prefix-icon="Search" placeholder="搜索筛选值" aria-label="搜索筛选值" size="small" clearable/>
        <div class="filter-all">
          <el-checkbox :model-value="!!matches.length&&matchedCount===matches.length" :disabled="!matches.length"
            :indeterminate="!!matchedCount&&matchedCount<matches.length" @change="selectMatches">
            {{query.trim()?'全选匹配项':'全选'}}
          </el-checkbox>
          <small class="muted">已选 {{draft.size}} 项</small>
        </div>
        <div :key="page" class="filter-options">
          <label v-for="(item,i) in shown" :key="i" :title="item.label">
            <input type="checkbox" v-model="draft" :value="item.value" :aria-label="item.label"/>
            <span>{{item.label}}</span><small class="muted">{{item.count}}</small>
          </label>
          <p v-if="!matches.length" class="muted">没有匹配的值</p>
        </div>
        <el-pagination v-if="matches.length>limit" v-model:current-page="page" size="small" layout="prev,pager,next"
          :page-size="limit" :pager-count="5" :total="matches.length"/>
        <div class="filter-actions">
          <el-button link type="primary" @click="apply([])">清空</el-button>
          <el-button size="small" @click="open=false">取消</el-button>
          <el-button size="small" type="primary" @click="apply([...draft])">确定</el-button>
        </div>
      </div>
    </el-popover>
  </span>
</template>

<style scoped>
.header-name,.filter-options span{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.header-filter,.header-filter button{display:inline-flex;align-items:center;flex:none}
.header-filter button{width:20px;height:22px;padding:0;justify-content:center;border:none;background:transparent;color:var(--muted);cursor:pointer}
.header-filter button:hover,.header-filter button:focus-visible,.header-filter button[aria-pressed=true]{color:var(--accent-text);background:var(--surface);outline-offset:0}
.header-filter button[aria-pressed=true]{box-shadow:inset 0 -2px var(--accent-text)}
:global(.header-filter-popper .el-popover__title){font-size:var(--font-body);overflow-wrap:anywhere;max-height:20dvh;overflow:auto}
.filter-panel{display:flex;flex-direction:column;min-height:0;color:var(--text);font-size:var(--font-body)}
.filter-all,.filter-actions,.filter-options label{display:flex;align-items:center;gap:8px}
.filter-all{justify-content:space-between}
.filter-options{max-height:min(220px,36dvh);overflow:auto;overscroll-behavior:contain;border-block:1px solid var(--line-soft)}
.filter-options label{padding:6px 4px;cursor:pointer}
.filter-options label:hover,.filter-options label:focus-within{background:var(--hover)}
.filter-options input{margin:0;accent-color:var(--accent-text)}
.filter-options small{margin-left:auto}
.filter-options p{text-align:center}
.filter-panel .el-pagination{margin-top:8px;justify-content:center}
.filter-actions{padding-top:10px}
.filter-actions .el-button{margin:0}
.filter-actions .el-button:first-child{margin-right:auto}
</style>
