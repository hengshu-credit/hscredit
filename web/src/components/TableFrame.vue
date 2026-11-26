<script setup>
import {computed, ref} from 'vue'
import HeightResizeHandle from './HeightResizeHandle.vue'

const props = defineProps({height:[String,Number], maxHeight:[String,Number]})
const viewport = ref(null)
const chosen = defineModel({type:Number, default:null})
const tableSize = computed(() => ({
  height: chosen.value ?? props.height ?? '',
  maxHeight: chosen.value === null ? props.maxHeight ?? '' : '',
}))
const viewportStyle = computed(() => chosen.value === null ? {} : {height:chosen.value+'px', maxHeight:'none'})
</script>

<template>
  <div class="table-frame">
    <div ref="viewport" class="table-frame-content"><slot :table-size="tableSize" :viewport-style="viewportStyle"/></div>
    <HeightResizeHandle v-model="chosen" class="table-height-handle" :target="viewport" :min-height="72" label="调整表格高度"/>
  </div>
</template>

<style scoped>
.table-frame,.table-frame-content{min-width:0}
</style>
