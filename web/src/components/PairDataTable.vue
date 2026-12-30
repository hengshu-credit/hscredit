<script setup>
import {ref} from 'vue'
import ChartFrame from './ChartFrame.vue'
import DataTable from './DataTable.vue'

defineOptions({inheritAttrs:false})
defineProps({label:{type:String,required:true}})
const size=defineModel({type:Object})
const preview=ref(null)
const table=ref(null)
function scrollToGroup(index){
  const root=table.value?.$el
  const heading=root?.querySelectorAll('thead.is-group tr:first-child th:not(.is-leaf)')[index]
  if(!heading)return
  // 取实际表头位置，兼容用户拖动列宽、缩窄表格后取消部分冻结列。
  const fixed=parseFloat(getComputedStyle(root).getPropertyValue('--fixed-column-width'))||0
  const scrollTop=root.querySelector('.el-table__body-wrapper .el-scrollbar__wrap')?.scrollTop||0
  table.value.scrollTo({scrollLeft:index?Math.max(0,heading.offsetLeft-fixed):0,scrollTop})
}
defineExpose({scrollToGroup})
</script>

<template>
  <ChartFrame v-model="size" class="pair-table" :label="label" @preview="preview=$event">
    <DataTable ref="table" v-bind="$attrs" data-assistant-stats compact :aria-label="label" :fill="!!(preview??size)?.height"/>
  </ChartFrame>
</template>

<style scoped>
/* 未拖动时沿用表格按行数自适应的高度。指定高度后，工具栏和表格共同填满外框。 */
.pair-table{--chart-height:auto}
.pair-table :deep(.chart-frame){display:flex;flex-direction:column;min-width:0}
</style>
