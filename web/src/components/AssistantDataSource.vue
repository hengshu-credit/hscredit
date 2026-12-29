<script setup>
import {computed,inject} from 'vue'
import {useDatasetLabels} from '../dataset-labels'
import {dataKey} from '../assistant-data'
import SamplePicker from './SamplePicker.vue'

const selection=defineModel(String)
defineProps({busy:Boolean,ready:Boolean})
const emit=defineEmits(['cite','manage'])
const datasets=inject('platformDatasets')
const {assetTree}=useDatasetLabels()
const datasetId=computed({
  get:()=>datasets.value.find(d=>dataKey(d)===selection.value)?.id||'',
  set:id=>{selection.value=dataKey(datasets.value.find(d=>d.id===id))},
})
</script>

<template>
  <div class="tool-source">
    <template v-if="datasets.length">
      <SamplePicker v-model="datasetId" :tree="assetTree" :disabled="busy" label="分析工具数据集" placeholder="选择分析数据集（可选）"/>
      <el-button link type="primary" :disabled="busy||!selection||!ready" title="将数据引用加入草稿，仅本轮有效"
        @click="emit('cite')">引用数据</el-button>
    </template>
    <el-button v-else link type="primary" @click="emit('manage')">前往数据管理</el-button>
  </div>
</template>

<style scoped>
.tool-source{display:flex;align-items:center;gap:8px;flex:none;padding:10px 12px;border-bottom:1px solid var(--line-soft)}
.tool-source :deep(.el-select){flex:1;min-width:0}
.el-button{font-size:var(--font-caption)}
</style>
