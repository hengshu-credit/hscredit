<script setup>
import {computed,provide,ref,watch} from 'vue'
import {Setting} from '@element-plus/icons-vue'
import TargetFields from './TargetFields.vue'
import TargetStatistics from './TargetStatistics.vue'
import {copyTargetDraft,useTargetConfig} from '../target-config'
import {useFieldLabels} from '../use-field-labels'
const props=defineProps({config:{type:Object,required:true},dataset:{type:Object,required:true},training:{type:Boolean,default:true}})
const {conditionLabel}=useFieldLabels(undefined,()=>props.dataset)
const emit=defineEmits(['applied'])
provide('targetPreviewCache',{})
const opened=ref(false)
const editor=useTargetConfig(()=>props.dataset,()=>props.config.purpose)
const modes={none:'无标签',target:'现有标签',overdue:'逾期天数',dict:'标签字典'}
const showPrimary=computed(()=>props.training&&props.config.purpose==='training'&&!props.config.error&&props.config.draft.mode!=='none')
const summary=computed(()=>{
  if(props.config.error)return props.config.error
  if(props.config.draft.mode==='none')return '无标签'
  const target=showPrimary.value?props.config.primary:props.config.conditions[0]
  return modes[props.config.draft.mode]+' · '+(props.config.draft.mode==='dict'?target:conditionLabel(target))
})
watch([()=>props.dataset.id,()=>props.dataset.revision],()=>{opened.value=false})
function edit(){copyTargetDraft(editor.draft,props.config.draft);opened.value=true}
function apply(){
  if(editor.error)return
  copyTargetDraft(props.config.draft,editor.draft)
  props.config.markCustom?.()
  opened.value=false
  emit('applied',props.config.payload)
}
function resetDefault(){
  props.config.resetDefault()
  emit('applied',props.config.payload)
}
</script>
<template>
  <div class="config-summary">
    <div>
      <strong>目标变量</strong><small>{{config.purpose==='explore'?'可选':'必选'}}</small>
      <span :class="{'config-invalid':config.error}">{{summary}}<el-tag v-if="showPrimary" size="small">主标签</el-tag><template v-if="!config.error&&config.conditions.length>1">（共 {{config.conditions.length}} 个口径）</template></span>
    </div>
    <div class="target-actions">
      <el-button v-if="config.hasDefault&&config.custom" link type="primary" @click="resetDefault">恢复数据集默认</el-button>
      <el-button plain :icon="Setting" @click="edit">配置目标变量</el-button>
    </div>
  </div>
  <TargetStatistics :config="config" :dataset="dataset" :training="training"/>
  <el-dialog class="workspace-dialog" v-model="opened" title="配置目标变量" style="height:min(860px,92dvh)" width="min(1180px, 95vw)" append-to-body destroy-on-close :close-on-click-modal="false">
    <div class="parameter-body"><TargetFields :config="editor" :dataset="dataset" :training="training"/></div>
    <template #footer><el-button @click="opened=false">取消</el-button><el-button type="primary" :disabled="!!editor.error" @click="apply">应用配置</el-button></template>
    <WindowResizeHandle/>
  </el-dialog>
</template>
<style scoped>
.config-summary>.target-actions{flex:none;align-items:center;justify-content:flex-end}
.config-summary .el-tag{margin-left:6px;vertical-align:middle}
.target-actions .el-button{margin:0}
@media(max-width:650px){
  .config-summary{flex-wrap:wrap}
  .config-summary>.target-actions{flex:1 1 100%}
}
</style>
