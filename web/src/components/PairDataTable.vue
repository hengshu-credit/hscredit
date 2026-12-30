<script setup>
import {ref} from 'vue'
import ChartFrame from './ChartFrame.vue'
import DataTable from './DataTable.vue'

defineOptions({inheritAttrs:false})
defineProps({label:{type:String,required:true}})
const size=defineModel({type:Object})
const preview=ref(null)
</script>

<template>
  <ChartFrame v-model="size" class="pair-table" :label="label" @preview="preview=$event">
    <DataTable v-bind="$attrs" data-assistant-stats compact :aria-label="label" :fill="!!(preview??size)?.height"/>
  </ChartFrame>
</template>

<style scoped>
/* 未拖动时沿用表格按行数自适应的高度。指定高度后，工具栏和表格共同填满外框。 */
.pair-table{--chart-height:auto}
.pair-table :deep(.chart-frame){display:flex;flex-direction:column;min-width:0}
</style>
