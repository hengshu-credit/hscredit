<script setup>
import {ref} from 'vue'
import CodeEditor from './CodeEditor.vue'

defineProps({source:{type:String,required:true},modelInfo:Object})
const open=ref(false)
</script>
<template>
  <details class="flow-implementation" @toggle="open=$event.currentTarget.open">
    <summary class="flow-section-title">算子实现</summary>
    <p v-if="modelInfo"><code>{{modelInfo.module}}.{{modelInfo.class_name}}</code></p>
    <CodeEditor v-if="open" :model-value="source" language="python" label="算子实现源码" read-only :rows="12"/>
  </details>
</template>
<style scoped>
.flow-implementation{border-top:1px solid var(--line-soft);padding-top:10px}
.flow-implementation summary{cursor:pointer;font-size:var(--font-caption)}
.flow-implementation[open]>summary{margin-bottom:8px}
</style>
