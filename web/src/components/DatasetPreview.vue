<script setup>
import {useDatasetLabels} from '../dataset-labels'
import TableFrame from './TableFrame.vue'
import WidePreview from './WidePreview.vue'
import {wideThreshold} from '../preview-window'
import {computed, inject, ref, shallowRef, watch} from 'vue'
import {Search} from '@element-plus/icons-vue'
import {api} from '../api'
import {useTableFilters} from '../table-filters'
import {datasetDraftKey,rememberForm} from '../form-drafts'
import ColumnProfile from './ColumnProfile.vue'
import TableFilters from './TableFilters.vue'
import {pageSizes, useTablePagination} from '../table-pagination'
import {filterColumns} from '../field-labels'
import {useFieldLabels} from '../use-field-labels'

const {datasetLabel}=useDatasetLabels()
const props = defineProps({dataset: {type:Object, required:true}, themeKey:String})
const theme = inject('platformTheme')
const {aliases,fieldLabel}=useFieldLabels(undefined,()=>props.dataset)
const columnSearch=ref('')
const visibleColumns=computed(()=>filterColumns(props.dataset.columns,columnSearch.value,aliases.value))
const fields = computed(() => props.dataset.columns.map(({name}) => ({key:name, label:fieldLabel(name)})))
const dictionary = computed(() => new Map((props.dataset.dictionary||[]).map(entry=>[entry.field,entry])))
const {drafts, conditions} = useTableFilters()
const {page, pageSize} = useTablePagination()
const search = ref(''), keyword = ref('')
const preview = shallowRef({rows:[], total:0}), loading = ref(false), error = ref(''), retry = ref(0)
const revision = computed(() => props.dataset.revision || 1)
function searchPreview() { keyword.value = search.value; page.value = 1 }
function resetSearch() { columnSearch.value=''; search.value = ''; searchPreview() }
function loadValues(field, query, signal) {
  const params = new URLSearchParams({revision:revision.value, field, query})
  return api(`/datasets/${props.dataset.id}/preview-values?${params}`, {signal})
}
watch(conditions, () => { page.value = 1 }, {flush:'sync'})
rememberForm(datasetDraftKey(props.dataset,'preview'),
  () => ({filters:drafts.value,search:search.value,keyword:keyword.value,page:page.value,pageSize:pageSize.value}),
  saved => {
    drafts.value=saved.filters;search.value=saved.search;keyword.value=saved.keyword
    if (pageSizes.includes(saved.pageSize)) pageSize.value=saved.pageSize
    page.value=saved.page
  })
const wide=computed(()=>visibleColumns.value.length>wideThreshold)
const slice=ref({from:0,to:40})
watch(columnSearch,()=>{slice.value={from:0,to:40}})
const projection=computed(()=>{
  if(props.dataset.columns.length<=wideThreshold)return ''
  const cols=wide.value?visibleColumns.value.slice(slice.value.from,slice.value.to):visibleColumns.value
  return JSON.stringify(cols.map(c=>c.name))
})
const binding=computed(()=>JSON.stringify([props.dataset.id, revision.value, page.value, pageSize.value, conditions.value, keyword.value]))
let loadedKey=''
watch([binding,projection,retry],async ([key,projected],_,onCleanup)=>{
  const columns=projected?JSON.parse(projected):undefined
  const samePage=key===loadedKey
  error.value=''
  if(columns&&!columns.length){loading.value=false;return}
  if(samePage&&columns&&(!preview.value.rows.length||columns.every(name=>Object.hasOwn(preview.value.rows[0],name)))){
    loading.value=false
    return
  }
  const controller=new AbortController()
  onCleanup(()=>controller.abort())
  loading.value=!samePage
  try{
    const filters=Object.fromEntries(conditions.value.map(({key,values})=>[key,values]))
    const result=await api(`/datasets/${props.dataset.id}/preview?page=${page.value}&page_size=${pageSize.value}&revision=${revision.value}`,{
      method:'POST', signal:controller.signal, body:JSON.stringify({filters,query:keyword.value,columns})
    })
    if(controller.signal.aborted)return
    if(samePage&&columns){
      // 同一页按需追加列，切换行页或筛选条件时整页释放。
      result.rows=result.rows.map((row,i)=>({...preview.value.rows[i],...row}))
    }
    loadedKey=key
    preview.value=result
  }catch(e){
    if(!controller.signal.aborted){error.value=e.message;loadedKey='';preview.value={rows:[],total:0}}
  }finally{
    if(!controller.signal.aborted)loading.value=false
  }
},{immediate:true})
</script>

<template>
  <section class="panel" aria-label="数据预览">
    <div class="panel-heading">
      <div><h2>{{datasetLabel(dataset)}} <span class="subtle">/ 数据预览 · 版本 {{revision}}</span></h2>
        <p class="muted">{{dataset.rows.toLocaleString()}} 行 · {{fields.length}} 个字段 · {{dataset.duplicates}} 条重复行</p>
      </div>
      <div class="preview-actions"><el-input v-model="columnSearch" placeholder="搜索字段名或中文名称" aria-label="搜索预览字段" :prefix-icon="Search" clearable/><slot/></div>
    </div>
    <TableFilters v-model="drafts" :fields="fields" :load-values="loadValues" :has-search="!!(search || keyword || columnSearch)" @reset="resetSearch">
      <template #search><el-input v-model="search" placeholder="搜索数据内容，回车查询" :prefix-icon="Search" aria-label="搜索数据内容" clearable @keyup.enter="searchPreview" @clear="searchPreview"/></template>
    </TableFilters>
    <div v-if="error" role="alert">{{error}} <el-button link type="primary" @click="retry++">重试</el-button></div>
    <p v-else-if="!visibleColumns.length" class="muted" role="status">没有匹配的字段，请调整字段名或中文名称。</p>
    <template v-else>
      <TableFrame :max-height="theme.table==='fixed'?380:''" v-slot="{tableSize}">
        <WidePreview v-if="wide" v-loading="loading" :style="{maxHeight:tableSize.maxHeight?tableSize.maxHeight+'px':'',height:tableSize.height?tableSize.height+'px':''}"
          :columns="visibleColumns" :rows="preview.rows" :dataset="dataset" :dictionary="dictionary" :theme-key="themeKey" :busy="loading" @window="slice=$event"/>
        <el-table v-else v-bind="tableSize" v-loading="loading" :data="preview.rows" stripe empty-text="无匹配数据">
          <el-table-column v-for="c in visibleColumns" :key="c.name" :prop="c.name" :label="c.name" min-width="124" show-overflow-tooltip>
            <template #header><ColumnProfile :dataset-id="dataset.id" :revision="revision" :column="c.name" :theme-key="themeKey" :entry="dictionary.get(c.name)"/></template>
            <template #default="{row}">
              <span v-if="row[c.name] == null" class="muted" title="缺失值">—</span>
              <span v-else-if="row[c.name] === ''" class="muted">空字符串</span>
              <template v-else>{{row[c.name]}}</template>
            </template>
          </el-table-column>
        </el-table>
      </TableFrame>
      <el-pagination v-model:current-page="page" v-model:page-size="pageSize" :page-sizes="pageSizes" :total="preview.total" :pager-count="5" layout="total,sizes,prev,pager,next"/>
    </template>
  </section>
</template>

<style scoped>
.preview-actions{display:flex;flex-wrap:wrap;gap:8px}
.preview-actions>.el-input{width:216px}
.preview-actions :deep(.el-button+.el-button){margin-left:0}
</style>
