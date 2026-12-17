<script setup>
import {computed,onBeforeUnmount,onMounted,reactive,ref,watch} from 'vue'
import ColumnProfile from './ColumnProfile.vue'
import {columnWidth,previewSlots,previewWindow} from '../preview-window'

const props=defineProps({columns:Array,rows:Array,themeKey:String,dataset:Object,dictionary:Map,busy:Boolean})
const emit=defineEmits(['window'])
const pane=ref(null),left=ref(0),width=ref(1280)
const pinned=reactive(new Set())
const range=computed(()=>previewWindow(props.columns.length,left.value,width.value))
const slots=computed(()=>previewSlots(props.columns,range.value,pinned))
watch(()=>[range.value.from,range.value.to],([from,to])=>emit('window',{from,to}),{immediate:true})
let observer,animation
function sync(){
  if(animation)return
  animation=requestAnimationFrame(()=>{
    animation=0
    if(!pane.value)return
    left.value=pane.value.scrollLeft
    width.value=pane.value.clientWidth
  })
}
watch(()=>props.columns,()=>{
  if(pane.value)pane.value.scrollLeft=0
  left.value=0
  pinned.clear()
})
onMounted(()=>{
  observer=new ResizeObserver(sync)
  observer.observe(pane.value)
})
onBeforeUnmount(()=>{observer?.disconnect();cancelAnimationFrame(animation)})
</script>

<template>
  <div class="wide-preview" ref="pane" tabindex="0" role="region" aria-label="宽表数据" :aria-busy="busy" @scroll.passive="sync">
    <table :style="{width:columns.length*columnWidth+'px'}" :aria-colcount="columns.length">
      <colgroup><col v-for="s in slots" :key="s.key" :style="{width:s.width+'px'}"/></colgroup>
      <thead><tr>
        <th v-for="s in slots" :key="s.key" scope="col" :aria-colindex="s.index+1||undefined" :aria-hidden="!s.column" :class="{spacer:!s.column}">
          <ColumnProfile v-if="s.column" :dataset-id="dataset.id" :revision="dataset.revision||1" :column="s.column.name"
            :entry="dictionary.get(s.column.name)" :theme-key="themeKey" @pin="active=>active?pinned.add(s.column.name):pinned.delete(s.column.name)"/>
        </th>
      </tr></thead>
      <tbody>
        <tr v-for="(row,i) in rows" :key="i">
          <td v-for="s in slots" :key="s.key" :aria-colindex="s.index+1||undefined" :aria-hidden="!s.column"
            :class="{spacer:!s.column}" :title="s.column?String(row[s.column.name]??''):undefined">
            <template v-if="s.column">
              <span v-if="!Object.hasOwn(row,s.column.name)" class="muted">…</span>
              <span v-else-if="row[s.column.name]==null" class="muted">—</span>
              <span v-else-if="row[s.column.name]===''" class="muted">空字符串</span>
              <template v-else>{{row[s.column.name]}}</template>
            </template>
          </td>
        </tr>
      </tbody>
    </table>
    <p v-if="!busy&&!rows.length" class="muted">无匹配数据</p>
  </div>
</template>

<style scoped>
.wide-preview{overflow:auto;max-width:100%;overflow-anchor:none}
table{table-layout:fixed;border-spacing:0;background:var(--table-row);color:var(--text);font-size:var(--font-body);font-variant-numeric:tabular-nums}
th,td{padding:0 12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;text-align:left;box-sizing:border-box}
.spacer{padding:0}
th{position:sticky;top:0;background:var(--table-head);height:var(--table-header-height);border-bottom:1px solid var(--table-rule);z-index:1}
td{height:var(--table-row-height)}
tbody tr:nth-child(even){background:var(--table-stripe)}
tbody tr:hover{background:var(--table-hover)}
p{position:sticky;left:0;text-align:center}
</style>

