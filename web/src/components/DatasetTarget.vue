<script setup>
import {computed,ref} from 'vue'
import {ElMessage} from 'element-plus'
import {api} from '../api'
import {windowMessageBox} from '../window-message-box'
import {useDatasetLabels} from '../dataset-labels'
import {datasetTargetDefinition,useTargetConfig} from '../target-config'
import TargetFields from './TargetFields.vue'

const props=defineProps({dataset:{type:Object,required:true},datasets:{type:Array,required:true}})
const emit=defineEmits(['saved','close'])
const {datasetLabel}=useDatasetLabels()
const editor=useTargetConfig(()=>props.dataset,'training')
const applying=ref(false),busy=ref(false),error=ref('')
const source=computed(()=>props.datasets.find(item=>item.id===props.dataset.target_source_id))
const parent=computed(()=>props.datasets.find(item=>item.id===props.dataset.target_parent_id))
const own=computed(()=>source.value?.id===props.dataset.id)
const descendants=computed(()=>{
  const result=[]
  function visit(row){
    if(!row.isGroup)result.push(row)
    row.children?.forEach(visit)
  }
  props.dataset.children?.forEach(visit)
  return result
})
const overrides=computed(()=>descendants.value.filter(item=>item.target_source_id===item.id))
async function save(reset=false){
  if(busy.value||(!reset&&editor.error))return
  const apply=!reset&&applying.value
  if(apply&&overrides.value.length){
    const names=overrides.value.slice(0,4).map(row=>datasetLabel(row)).join('、')
    try{
      const count=overrides.value.length
      await windowMessageBox.confirm(`将覆盖 ${count} 个子数据集的独立定义（${names}${count>4?'等':''}），使其跟随父级。各业务页的单独修改会保留。`,
        '应用到子数据集',{type:'warning',confirmButtonText:'确认应用',cancelButtonText:'取消'})
    }catch{return}
  }
  busy.value=true
  error.value=''
  try{
    const dataset=props.dataset
    await api('/datasets/'+dataset.id+'/target',{method:'PUT',body:JSON.stringify({
      expected_revision:dataset.revision||1,expected_target_revision:dataset.target_revision||0,
      definition:reset?null:datasetTargetDefinition(editor),apply_to_children:apply,
    })})
    ElMessage.success(reset?(parent.value?'已恢复继承':'已清除默认目标变量'):apply?'目标变量已保存并应用到子数据集':'目标变量已保存')
    emit('saved')
  }catch(e){error.value=e.message}
  finally{busy.value=false}
}
</script>
<template>
  <el-dialog :model-value="true" title="配置目标变量" class="workspace-dialog dataset-target-dialog" style="height:min(900px,92dvh)"
             width="min(1180px, 95vw)" append-to-body :close-on-click-modal="false" :close-on-press-escape="!busy"
             :show-close="!busy" @close="emit('close')">
    <div class="parameter-body">
      <div class="origin">
        <strong>{{datasetLabel(dataset)}}</strong>
        <span v-if="own">已单独配置</span>
        <span v-else-if="source">继承自 {{datasetLabel(source)}}</span>
        <span v-else>尚未设置默认目标变量</span>
      </div>
      <TargetFields :config="editor" :dataset="dataset"/>
    </div>
    <template #footer>
      <p v-if="error" role="alert">{{error}}</p>
      <div class="target-footer">
        <template v-if="descendants.length">
          <el-checkbox v-model="applying" :disabled="busy">应用到子数据集</el-checkbox>
          <span class="muted">未单独配置的子集自动跟随。勾选后覆盖 {{overrides.length}} 个独立配置。</span>
        </template>
        <div class="buttons">
          <el-button v-if="own" link type="primary" :disabled="busy" @click="save(true)">{{parent?'恢复继承':'清除默认'}}</el-button>
          <el-button :disabled="busy" @click="emit('close')">取消</el-button>
          <el-button type="primary" :loading="busy" :disabled="!!editor.error" @click="save()">保存配置</el-button>
        </div>
      </div>
    </template>
    <WindowResizeHandle/>
  </el-dialog>
</template>
<style scoped>
.origin,.target-footer,.buttons{display:flex;align-items:center;flex-wrap:wrap;gap:8px 12px}
.origin{background:var(--soft);color:var(--muted);margin-bottom:14px;padding:10px 12px;overflow-wrap:anywhere}
.origin strong{color:var(--text)}
.buttons{margin-left:auto}
.buttons .el-button,.target-footer .el-checkbox{margin:0}
[role=alert]{text-align:left;color:var(--danger);margin:0 0 10px}
</style>
