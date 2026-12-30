<script setup>
import {computed} from 'vue'
import {isSplitParameter} from '../binning-input'
import {parameterText,parseParameterValue} from '../parameter-overrides'
import FieldSelect from './FieldSelect.vue'
import CrossValidationSetting from './CrossValidationSetting.vue'
import CodeEditor from './CodeEditor.vue'
import {emptyLabel,optionLabel,splitExample} from '../parameter-adjustments'

// 表单和已调整列表共用控件。底层覆盖值以文本编辑，undefined 表示移除，"null" 是显式空值。
const props=defineProps({s:Object,modelValue:null,values:Object,frequencies:Array,inline:Boolean})
const emit=defineEmits(['update:modelValue','commit'])
const text=computed(()=>props.modelValue)
const selected=computed(()=>{
  if(text.value===undefined)return props.s.default
  try{return parseParameterValue(text.value,props.s.key)}catch{return undefined}
})
const choice=computed(()=>text.value===undefined&&props.s.default===null?undefined:parameterText(selected.value))
function change(value){
  emit('update:modelValue',value)
  emit('commit')
}
function selectChoice(value){
  // 轴参数的「沿用」清除覆盖值，其他参数仍区分显式 null 与省略。
  const inherit=props.s.scope==='pair_binning'&&props.s.default===null&&value==='null'
  change(inherit?undefined:value)
}
function input(value){
  emit('update:modelValue',value)
}
</script>
<template>
  <div v-if="s.scope" class="params-value">
    <span v-if="s.unavailable" class="muted">{{text}}</span>
    <el-select v-else-if="s.scope==='summary'&&s.key==='freq'" filterable allow-create default-first-option clearable
      :model-value="selected" :aria-label="s.group+' '+s.key" placeholder="选择或输入 pandas 频率后按回车"
      @change="v=>change(v?.trim()||undefined)">
      <el-option v-for="c in frequencies" :key="c.value" :value="c.value" :label="c.label"/>
    </el-select>
    <el-select v-else-if="s.choices" :model-value="choice"
      :placeholder="emptyLabel(s)" :aria-label="s.group+' '+s.key" :clearable="text!==undefined" filterable
      @change="selectChoice">
      <el-option v-for="v in s.choices" :key="parameterText(v)" :label="optionLabel(s,v)" :value="parameterText(v)"/>
    </el-select>
    <el-switch v-else-if="typeof s.default==='boolean'&&typeof selected==='boolean'" :model-value="selected" :aria-label="s.group+' '+s.key" @change="v=>change(parameterText(v))"/>
    <el-input v-else-if="isSplitParameter(s.key)" type="textarea" :autosize="{minRows:2,maxRows:7}" :model-value="text??''" :placeholder="splitExample(s.key)" :aria-label="s.group+' '+s.key" @update:model-value="input" @blur="emit('commit')"/>
    <el-input v-else :model-value="text??''" :placeholder="s.default==null?emptyLabel(s):JSON.stringify(s.default)" :aria-label="s.group+' '+s.key" @update:model-value="input" @blur="emit('commit')" @keydown.enter="!$event.isComposing&&$event.target.blur()"/>
    <el-button v-if="!inline&&text!==undefined" link :aria-label="'删除 '+s.key+' 覆盖值'" @click="change(undefined)">删除</el-button>
  </div>
  <span v-else-if="s.when&&!s.when(values)" class="muted">{{JSON.stringify(text)}} · {{s.requires}}</span>
  <CrossValidationSetting v-else-if="s.type==='cv'" :model-value="text" @update:model-value="change"/>
  <FieldSelect v-else-if="s.fields" :model-value="text" :fields="s.fields" :multiple="s.multi" :limit="s.limit" :label="s.label" clearable @update:model-value="change"/>
  <el-select v-else-if="s.choices" :class="{'scrollable-tags':s.multi}" :model-value="text" :aria-label="s.label" :multiple="s.multi" filterable :allow-create="s.custom" default-first-option @change="change">
    <el-option v-for="c in s.choices" :key="c.value" :value="c.value" :label="c.label"/>
  </el-select>
  <CodeEditor v-else-if="s.type==='json'" :model-value="text" :label="s.label" :schema="s.schema" :rows="4" binning-input @update:model-value="input" @focusout="emit('commit')"/>
  <el-input v-else-if="s.jsonValue" :model-value="text" :aria-label="s.label" @update:model-value="input" @blur="emit('commit')" @keydown.enter="!$event.isComposing&&$event.target.blur()"/>
  <el-switch v-else-if="typeof s.default==='boolean'" :model-value="text" :aria-label="s.label" @change="change"/>
  <el-input-number v-else-if="typeof s.default==='number'" :model-value="text" :aria-label="s.label" :controls="false" :min="s.min" :max="s.max" :step="s.step||1" :step-strictly="s.integer" @update:model-value="v=>input(inline?v:v??s.default)" @blur="emit('commit')" @keydown.enter="$event.target.blur()"/>
  <el-input v-else :model-value="text" :aria-label="s.label" @update:model-value="input" @blur="emit('commit')" @keydown.enter="!$event.isComposing&&$event.target.blur()"/>
</template>

<style scoped>
.params-value{display:flex;align-items:center;gap:8px}
.el-input-number{width:100%}
</style>
