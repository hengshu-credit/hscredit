<script setup>
import {inject} from 'vue'
import {useDatasetLabels} from '../dataset-labels'
import {dataKey} from '../assistant-data'

const selection=defineModel(String)
defineProps({busy:Boolean,native:Boolean,ready:Boolean})
const emit=defineEmits(['cite','manage'])
const datasets=inject('platformDatasets')
const {datasetLabel}=useDatasetLabels()
</script>

<template>
  <div v-if="datasets.length||native" class="tool-source">
    <template v-if="datasets.length">
      <el-select v-model="selection" :disabled="busy" filterable clearable value-on-clear=""
        aria-label="分析工具数据集" placeholder="选择分析数据集（可选）">
        <el-option v-for="d in datasets" :key="dataKey(d)" :value="dataKey(d)"
          :label="datasetLabel(d)+(d.kind==='graph'?' · 图':'')+' · 版本 '+(d.revision||1)"/>
      </el-select>
      <el-button v-if="native" link type="primary" :disabled="busy||!selection||!ready" title="将数据引用加入草稿，仅本轮有效"
        @click="emit('cite')">引用数据</el-button>
    </template>
    <el-button v-else link type="primary" @click="emit('manage')">前往数据管理</el-button>
  </div>
</template>

<style scoped>
.tool-source{display:flex;align-items:center;gap:8px;flex:none;padding:10px 12px;border-bottom:1px solid var(--line-soft)}
.el-select{flex:1;min-width:0}
.el-button{font-size:var(--font-caption)}
</style>
