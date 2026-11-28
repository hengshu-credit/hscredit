<script setup>
import TableFrame from './TableFrame.vue'
import {computed,inject,ref,watch} from 'vue'
import TableFilters from './TableFilters.vue'
import {pageSizes, useTablePagination} from '../table-pagination'
import {filterRows, summaryFields, useTableFilters} from '../table-filters'
const props=defineProps({rows:{type:Array,default:()=>[]},columnGroups:{type:Array,default:()=>[]},height:{default:440},fieldFilters:Boolean,compact:Boolean,fill:Boolean,showTools:{type:Boolean,default:true},formatValue:Function})
const theme=inject('platformTheme',{table:'auto'})
const {page, pageSize, pageRows} = useTablePagination()
const search=ref('')
const {drafts,conditions}=useTableFilters()
const columns=computed(()=>props.columnGroups.length?props.columnGroups:Object.keys(props.rows[0]||{}).map(key=>({key,label:key})))
const alignColumn=key=>{
  if(!props.compact)return undefined
  return typeof props.rows.find(row=>row[key]!=null)?.[key]==='number'?'right':'left'
}
const fields=computed(()=>summaryFields(columns.value))
const filtered=computed(()=>filterRows(props.rows,fields.value,conditions.value).filter(r=>!search.value||Object.values(r).some(v=>String(v).toLowerCase().includes(search.value.toLowerCase()))))
watch(()=>props.rows,()=>{page.value=1;search.value='';drafts.value=[]})
watch([search,conditions],()=>page.value=1)
const format=(v,name)=>props.formatValue?props.formatValue(name,v):v===null||v===undefined?'—':typeof v==='number'&&!Number.isInteger(v)?Number(v.toPrecision(6)):typeof v==='object'?JSON.stringify(v):String(v)
</script>
<template><div class="data-table" :class="{'data-table-fill':fill,'data-table-compact':compact}">
  <TableFilters v-if="fieldFilters" v-model="drafts" :fields="fields" :rows="rows" :has-search="!!search" @reset="search=''">
    <template #search><el-input v-model="search" placeholder="搜索表格内容" clearable aria-label="搜索表格内容"/></template>
  </TableFilters>
  <div v-if="showTools" class="table-tools"><span class="muted" role="status">{{fieldFilters ? `显示 ${filtered.length} / ${rows.length} 个字段` : `共 ${filtered.length} 条`}}</span><el-input v-if="!fieldFilters" v-model="search" placeholder="搜索表格内容" clearable aria-label="搜索表格内容" style="width:240px"/></div>
  <TableFrame :fill="fill" :max-height="theme.table==='fixed'?height:''" v-slot="{tableSize}">
    <el-table v-bind="tableSize" :data="pageRows(filtered)" stripe :empty-text="fieldFilters?'没有符合条件的字段':'暂无结果'" style="width:100%">
      <template v-for="c in columns" :key="c.key||c.label">
        <el-table-column v-if="c.children" :label="c.label" align="center"><el-table-column v-for="child in c.children" :key="child.key" :prop="child.key" :label="child.label" :min-width="compact?100:124" :align="alignColumn(child.key)" sortable show-overflow-tooltip><template #default="{row}">{{format(row[child.key],child.label)}}</template></el-table-column></el-table-column>
        <el-table-column v-else :prop="c.key" :label="c.label" :fixed="c.fixed" :align="alignColumn(c.key)" :min-width="compact&&!c.fixed?100:124" sortable show-overflow-tooltip><template #default="{row}">{{format(row[c.key],c.label)}}</template></el-table-column>
      </template>
    </el-table>
  </TableFrame>
  <el-pagination v-show="filtered.length>pageSizes[0]" v-model:current-page="page" v-model:page-size="pageSize" :page-sizes="pageSizes"
    :total="filtered.length" :pager-count="5" layout="sizes,prev,pager,next,total"/>
</div></template>
<style scoped>
.data-table-compact :deep(.el-table.el-table--border .el-table__cell){border-right:0}
.data-table-compact :deep(.el-table thead.is-group th.el-table__cell){background-color:var(--table-head)}
.data-table-compact :deep(.el-table--border::after),.data-table-compact :deep(.el-table__border-left-patch),.data-table-compact :deep(.el-table--border .el-table__inner-wrapper::after){display:none}
.data-table-compact :deep(.el-table){height:auto;font-variant-numeric:tabular-nums}

.data-table-fill{display:flex;flex-direction:column;flex:1 0 120px;min-height:120px;min-width:0}
</style>
