<script setup>
import {computed, ref} from 'vue'
import HeightResizeHandle from './HeightResizeHandle.vue'

const props = defineProps({height:[String,Number], maxHeight:[String,Number], fill:Boolean})
const viewport = ref(null)
const chosen = defineModel({type:Number, default:null})
// 切换到填满外框时显式清除表格高度上限，否则 Element Plus 会保留内联 max-height。
const tableSize = computed(() => props.fill?{height:'100%',maxHeight:''}:({
  height: chosen.value ?? props.height ?? '',
  maxHeight: chosen.value === null ? props.maxHeight ?? '' : '',
}))
const viewportStyle = computed(() => props.fill?{height:'100%', maxHeight:'none'}:chosen.value === null ? {} : {height:chosen.value+'px', maxHeight:'none'})
</script>

<template>
  <div class="table-frame" :class="{'table-frame-fill':fill}">
    <div ref="viewport" class="table-frame-content"><slot :table-size="tableSize" :viewport-style="viewportStyle"/></div>
    <HeightResizeHandle v-if="!fill" v-model="chosen" class="table-height-handle" :target="viewport" :min-height="72" label="调整表格高度"/>
  </div>
</template>

<style scoped>
.table-frame,.table-frame-content{min-width:0}
.table-frame-fill{display:flex;flex-direction:column;flex:1 0 72px;min-height:72px}
.table-frame-fill>.table-frame-content{flex:1;min-height:0}
</style>
