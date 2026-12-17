<script setup>
import {computed,ref} from 'vue'
import HeightResizeHandle from './HeightResizeHandle.vue'

const props=defineProps({label:{type:String,required:true},multiple:Boolean})
const control=ref(null),height=ref(null)
const resized=computed(()=>props.multiple&&height.value!==null)
</script>

<template>
  <div class="field-select">
    <div ref="control" class="field-select-control" :class="{'is-resized':resized}" :style="resized?{height:height+'px'}:null">
      <slot/>
    </div>
    <HeightResizeHandle v-if="multiple" v-model="height" :target="control" :label="'调整'+label+'输入框高度'"/>
  </div>
</template>

<style scoped>
.field-select{width:100%;min-width:0}
.field-select-control{display:flex;min-width:0;min-height:var(--control-height)}
.field-select-control.is-resized :deep(.el-select__wrapper){height:100%}
.field-select-control.is-resized :deep(.el-select__selection){align-self:stretch;align-content:flex-start;overflow-y:auto;overscroll-behavior:contain}
</style>
