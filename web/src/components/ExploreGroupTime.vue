<script setup>
import {timeFrequencies} from '../explore-fields'

defineProps({modelValue:String})
const emit=defineEmits(['update:modelValue'])
const formats={'%Y-%m':'年月','%m月':'月份（跨年）','%H时':'小时（跨日）','%w':'星期（日为 0）'}
</script>

<template>
  <el-select class="compact-choice" :model-value="modelValue??''" :empty-values="[null,undefined]"
    aria-label="时间分组频率或格式" filterable allow-create default-first-option placeholder="输入 2W 或 %Y-%m"
    @update:model-value="emit('update:modelValue',$event.trim()||null)">
    <el-option-group label="时间频率 · 可输入 2W、15D">
      <el-option v-for="(label,value) in timeFrequencies" :key="value" :value="value" :label="label+' · '+value"/>
    </el-option-group>
    <el-option-group label="时间格式 · 可输入 %Y年%m月">
      <el-option v-for="(label,value) in formats" :key="value" :value="value" :label="label+' · '+value"/>
    </el-option-group>
    <el-option value="" label="按原值"/>
  </el-select>
</template>
