<script setup>
import {useFieldLabels} from '../use-field-labels'
import {computed,ref} from 'vue'
import {Setting} from '@element-plus/icons-vue'
import {fieldChoices} from '../explore-formats'
import {timeFrequencies as frequencies} from '../explore-fields'
const {fieldLabel}=useFieldLabels()

const props=defineProps({field:String,kind:String,format:String,options:Object,bins:Number,freq:String})
const emit=defineEmits(['apply'])
const opened=ref(false),draft=ref({})
const title=computed(()=>fieldLabel(props.field)+' · '+fieldChoices(props.kind).find(([id])=>id===props.format)?.[1])
const usesBins=computed(()=>['numeric','text'].includes(props.kind)&&props.format!=='box')
function open(){
  draft.value={bins:props.bins??20,freq:props.freq||'M',top_n:30,pieLabels:'auto',horizontal:false,showEmpty:true,...props.options}
  opened.value=true
}
function apply(){
  const next={...props.options}
  if(usesBins.value)next.bins=draft.value.bins
  if(props.kind==='date')next.freq=draft.value.freq
  if(props.kind==='category')next.top_n=draft.value.top_n
  if(props.kind==='boolean')next.showEmpty=draft.value.showEmpty
  if(props.format==='pie')next.pieLabels=draft.value.pieLabels
  if(props.format==='box')next.horizontal=draft.value.horizontal
  emit('apply',next)
  opened.value=false
}
</script>
<template>
  <el-button size="small" :icon="Setting" :title="fieldLabel(field)+'的分布设置'" :aria-label="field+'的分布设置'" aria-haspopup="dialog" @click="open"/>
  <el-dialog v-model="opened" :title="title" width="min(420px, 94vw)" align-center append-to-body destroy-on-close>
    <el-form label-position="top" @submit.prevent="apply">
      <el-form-item v-if="usesBins" label="分布格数"><el-input-number v-model="draft.bins" :min="2" :max="100" :precision="0"/></el-form-item>
      <el-form-item v-if="kind==='date'" label="时间汇总频率"><el-select v-model="draft.freq" filterable allow-create default-first-option><el-option v-for="(label,value) in frequencies" :key="value" :value="value" :label="label"/></el-select><small class="muted">支持自定义频率，如 2W、15D。</small></el-form-item>
      <el-form-item v-if="kind==='category'" label="保留前几类"><el-input-number v-model="draft.top_n" :min="1" :max="30" :precision="0"/><small class="muted">其余类别合并计数。</small></el-form-item>
      <el-form-item v-if="format==='box'" label="箱线图方向"><el-radio-group v-model="draft.horizontal"><el-radio-button :value="false">纵向</el-radio-button><el-radio-button :value="true">横向</el-radio-button></el-radio-group></el-form-item>
      <el-form-item v-if="format==='pie'" label="扇区标签"><el-select v-model="draft.pieLabels"><el-option value="auto" label="自动"/><el-option value="show" label="显示"/><el-option value="hide" label="隐藏"/></el-select></el-form-item>
      <el-checkbox v-if="kind==='boolean'" v-model="draft.showEmpty">显示样本数为零的类别</el-checkbox>
    </el-form>
    <template #footer><el-button @click="opened=false">取消</el-button><el-button type="primary" :disabled="(usesBins&&!draft.bins)||(kind==='category'&&!draft.top_n)||(kind==='date'&&!draft.freq)" @click="apply">应用配置</el-button></template>
    <WindowResizeHandle/>
  </el-dialog>
</template>
