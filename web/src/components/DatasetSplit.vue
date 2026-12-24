<script setup>
import {useDatasetLabels} from '../dataset-labels'
import TableFrame from './TableFrame.vue'
import {computed,nextTick,provide,ref,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {api} from '../api'
import {datasetDraftKey,readDraft,writeDraft} from '../form-drafts'
import DataTable from './DataTable.vue'
import FieldSelect from './FieldSelect.vue'
import SplitEditor from './SplitEditor.vue'
import {datasetPlans,initialPlanId,splitParentKey,uniqueSampleName,restoreSplitConfig,sampleRows,splitNamesInUse} from '../split-editor'
import {datasetNode,serializeTree,treeError,leafNames} from '../split-tree'
import '../split-tree.css'
import '../split-editor.css'

const {datasetLabel}=useDatasetLabels()
const props=defineProps({modelValue:Boolean,dataset:Object,planId:String,outputName:String,datasets:{type:Array,default:()=>[]}})
provide('fieldPickerDataset',computed(()=>props.dataset))
const emit=defineEmits(['update:modelValue','saved'])
const preview=ref(null),previewKey=ref(''),error=ref(''),previewing=ref(false),saving=ref(false)
const tree=ref(datasetNode('')),editorKey=ref(0)
const plan=ref(null)
const field=ref(''),policy=ref('check'),initialKey=ref('[]'),publishedKey=ref(''),results=ref(null)
const isolation=computed(()=>field.value?{field:field.value,policy:policy.value}:null)
let loadedKey=''
const groupPath=computed(()=>props.dataset?.group_path)
const sourceId=computed(()=>groupPath.value?props.dataset.parent_id:props.dataset?.id)
const sourceLabel=computed(()=>datasetLabel(sourceId.value)||plan.value?.source_name)
const plans=computed(()=>datasetPlans(props.datasets.filter(d=>!d.group_path),sourceId.value))
const previousRows=computed(()=>new Map((plans.value.get(plan.value?.plan_id)||[]).map(d=>[d.name,d.rows])))
const siblingNames=ref([])
const occupied=computed(()=>[...siblingNames.value,...splitNamesInUse(props.datasets,sourceId.value,plan.value?.plan_id)])
const query=computed(()=>plan.value?'?'+new URLSearchParams({plan_id:plan.value.plan_id,plan_revision:plan.value.plan_revision}):'')
const selectionKey=()=>datasetDraftKey(props.dataset,'split-selected-plan')
function selectPlan(id,reset=false){
  const members=plans.value.get(id)||[]
  plan.value=members[0]?.splitting||null
  siblingNames.value=[]
  tree.value=plan.value?restoreSplitConfig(plan.value.config,props.dataset,members):datasetNode(uniqueSampleName(`${props.dataset.name}_划分结果`,occupied.value))
  if(groupPath.value){
    const branch=sampleRows(tree.value).find(row=>row.key===JSON.stringify(groupPath.value))
    if(!branch)throw new Error('分组已更新，请刷新后重新打开')
    const owned=new Set(leafNames(branch.node))
    siblingNames.value=leafNames(tree.value).filter(name=>!owned.has(name))
    tree.value=branch.node
  }
  loadedKey=datasetDraftKey(props.dataset,JSON.stringify(['split',plan.value?.plan_id,plan.value?.plan_revision,groupPath.value]))
  field.value=plan.value?.config.isolation?.field||''
  policy.value=plan.value?.config.isolation?.policy||'check'
  publishedKey.value=fingerprint.value
  const saved=!reset&&readDraft(loadedKey)
  if(saved){
    tree.value=saved.tree||saved
    if(saved.tree){
      field.value=saved.isolation?.field||''
      policy.value=saved.isolation?.policy||'check'
    }
  }
  initialKey.value=splitParentKey(tree.value,id===props.planId?props.outputName:'')
  if(!groupPath.value)writeDraft(selectionKey(),id || 'new')
  editorKey.value++
  requestNumber++
  previewing.value=false
  preview.value=null
  error.value=''
}
// 编辑分组时，预览还包含整套方案中未编辑的其他分支。
const previewNames=computed(()=>{
  const names=new Map((plans.value.get(plan.value?.plan_id)||[]).map(d=>[d.name,datasetLabel(d)]))
  const parents=new Map()
  for(const row of sampleRows(tree.value)){
    const path=row.depth?parents.get(row.parent)+'/'+row.name.trim():datasetLabel(props.dataset)
    parents.set(row.node,path)
    if(row.node.type==='dataset')names.set(row.name.trim(),path)
  }
  return names
})
const previewName=name=>previewNames.value.get(name)||name
const outputCount=computed(()=>tree.value.type==='dataset'?0:preview.value?preview.value.parts.filter(p=>p.rows>0).length:leafNames(tree.value).length)
let requestNumber=0
const revision=computed(()=>props.dataset?.revision||1),columns=computed(()=>props.dataset?.columns||[])
const payload=computed(()=>({expected_revision:revision.value,tree:serializeTree(tree.value),isolation:isolation.value})),fingerprint=computed(()=>JSON.stringify([props.dataset?.id,query.value,payload.value]))
const validation=computed(()=>tree.value.type==='dataset'?'请选择一种方式开始划分':treeError(tree.value,occupied.value))
const canSave=computed(()=>preview.value&&previewKey.value===fingerprint.value&&!validation.value&&!previewing.value&&!saving.value)
watch(()=>props.modelValue,open=>{
  if(!open){requestNumber++;return}
  const saved=readDraft(selectionKey())
  selectPlan(initialPlanId(plans.value,props.planId,saved))
})
watch(fingerprint,()=>{preview.value=null;error.value=''})
watch([tree,isolation],()=>{if(loadedKey && props.modelValue)writeDraft(loadedKey,fingerprint.value===publishedKey.value?null:{tree:tree.value,isolation:isolation.value})}, {deep:true})
async function doPreview(){
  if(validation.value)return
  const number=++requestNumber,key=fingerprint.value,id=props.dataset.id,body=JSON.stringify(payload.value)
  previewing.value=true;preview.value=null;error.value=''
  try{
    const result=await api(`/datasets/${id}/split-tree/preview${query.value}`,{method:'POST',body})
    if(number!==requestNumber||key!==fingerprint.value||!props.modelValue)return
    preview.value=result;previewKey.value=key
    await nextTick()
    results.value?.scrollIntoView({block:'nearest'})
  }
  catch(e){if(number===requestNumber&&key===fingerprint.value)error.value=e.message}
  finally{if(number===requestNumber)previewing.value=false}
}
async function apply(){
  if(!canSave.value)return
  saving.value=true;error.value=''
  try{
    const result=await api(`/datasets/${props.dataset.id}/split-tree/apply${query.value}`,{method:'POST',body:JSON.stringify(payload.value)})
    writeDraft(loadedKey,null)
    if(!groupPath.value)writeDraft(selectionKey(),result.datasets[0]?.splitting?.plan_id || null)
    emit('saved',result.datasets);emit('update:modelValue',false)
    ElMessage.success(`已${plan.value?'更新':'保存'}划分方案，共 ${result.datasets.length} 个子集`)
  }
  catch(e){error.value=e.message;preview.value=null}
  finally{saving.value=false}
}
</script>

<template>
  <el-dialog class="workspace-dialog" :model-value="modelValue" :title="plan?'更新划分':'划分数据集'" width="min(1320px, 97vw)" top="4vh" :close-on-click-modal="false" :close-on-press-escape="!saving" :show-close="!saving" @update:model-value="emit('update:modelValue',$event)">
    <div class="split-source">
      <strong>{{datasetLabel(dataset)}}</strong><el-tag effect="plain">数据版本 {{revision}}</el-tag><span class="muted">{{dataset?.rows.toLocaleString()}} 行 · {{columns.length}} 个字段</span>
      <template v-if="plan"><el-tag effect="plain">方案版本 {{plan.plan_revision}}</el-tag>
        <el-button v-if="publishedKey!==fingerprint" link type="primary" :disabled="saving" @click="selectPlan(plan.plan_id,true)">恢复已保存方案</el-button>
      </template>
    </div>
    <el-alert v-if="error" :title="error" type="error" show-icon :closable="false"/>
    <el-form @submit.prevent label-position="top" :disabled="saving">
      <div class="split-options">
        <el-form-item v-if="plans.size&&!groupPath" label="划分方案"><el-select :model-value="plan?.plan_id||'new'" aria-label="划分方案" @change="selectPlan">
          <el-option v-for="[id,members] in plans" :key="id" :value="id" :label="members.map(datasetLabel).join('、')"/>
          <el-option label="新建划分方案" value="new"/>
        </el-select></el-form-item>
        <el-form-item label="跨子集查重字段（可选）">
          <FieldSelect v-model="field" :fields="columns" clearable label="跨子集查重字段" placeholder="例如用户编码、客户编号" @change="policy='check'"/>
        </el-form-item>
        <el-form-item v-if="field" label="重复记录处理">
          <el-select v-model="policy" aria-label="重复记录处理">
            <el-option label="仅检查，不排除记录" value="check"/>
            <el-option label="保留首次出现的子集" value="first"/>
            <el-option label="保留最后出现的子集" value="last"/>
          </el-select>
        </el-form-item>
      </div>
      <p v-if="field" class="split-policy muted">按预览表从上到下的顺序，检查整套方案的最终子集。同一子集内可保留多条记录。{{policy==='check'?'需要把同一客户的全部记录分在一起时，可对相应分支选择「按分组」。':'同一编号仅保留在'+(policy==='first'?'最靠前':'最靠后')+'的命中子集，排除其他子集中的对应记录。'}}</p>
      <SplitEditor :key="editorKey" :initial-key="initialKey" :node="tree" :dataset="dataset" :existing="occupied" :disabled="saving" @replace="tree=$event"/>
    </el-form>
    <section v-if="preview" ref="results" class="split-results">
      <h3>{{groupPath?'整体方案划分结果预览':'划分结果预览'}}</h3>
      <template v-if="preview.isolation">
        <el-alert :title="`按「${field}」查重，${preview.isolation.overlap_keys.toLocaleString()} 个编号出现在多个子集${policy==='check'?'，未按编号排除记录。':'，已排除 '+preview.isolation.excluded_rows.toLocaleString()+' 行，处理后跨子集重复为 0。'}`" :type="preview.isolation.overlap_keys&&policy==='check'?'warning':'success'" :closable="false" show-icon/>
        <div v-if="preview.isolation.pairs.length" class="split-pairs">
          <strong>处理前共同编号数</strong>
          <span v-for="(pair,i) in preview.isolation.pairs" :key="i">{{previewName(pair.left)}} 与 {{previewName(pair.right)}} · {{pair.count.toLocaleString()}}</span>
        </div>
      </template>
      <el-alert v-if="preview.excluded_rows>(preview.isolation?.excluded_rows||0)" :title="`本次共排除 ${preview.excluded_rows.toLocaleString()} 行，可展开查看划分明细。`" type="warning" :closable="false" show-icon/>
      <el-alert v-if="preview.empty_datasets?.length" class="split-tree-empty" :title="`以下结果没有样本，保存后不会出现在当前方案中：${preview.empty_datasets.map(previewName).join('、')}`" type="warning" :closable="false"/>
      <TableFrame v-slot="{tableSize}">
        <el-table v-bind="tableSize" :data="preview.parts" stripe>
          <el-table-column label="数据集名称" min-width="210" show-overflow-tooltip><template #default="{row}">{{previewName(row.name)}}</template></el-table-column>
          <el-table-column v-if="plan" label="原行数" width="100"><template #default="{row}">{{previousRows.get(row.name)?.toLocaleString()??'—'}}</template></el-table-column>
          <el-table-column label="预览行数" width="100"><template #default="{row}">{{row.rows.toLocaleString()}}</template></el-table-column>
          <el-table-column label="占源数据比例" width="108"><template #default="{row}">{{(row.fraction*100).toFixed(2)}}%</template></el-table-column><el-table-column v-if="preview.parts.some(p=>p.groups!==undefined)" prop="groups" label="分组数" width="84"/><el-table-column v-if="preview.parts.some(p=>p.time_min)" label="时间范围" min-width="220"><template #default="{row}">{{row.time_min?`${row.time_min} ～ ${row.time_max}`:"—"}}</template></el-table-column><el-table-column prop="path" label="划分路径" min-width="250" show-overflow-tooltip/></el-table>
      </TableFrame>
      <el-collapse v-if="preview.trace"><el-collapse-item title="查看逐步划分明细"><DataTable :rows="preview.trace.map(t=>({'路径':t.path,'动作':t.action,'输入行数':t.input_rows??null,'命中或输出行数':t.rows,'数据集':previewName(t.name)||'','排除原因':t.reason||''}))" height="360"/></el-collapse-item></el-collapse>
      <el-collapse><el-collapse-item v-for="(part,index) in preview.parts" :key="index" :title="`${previewName(part.name)} · 前 5 行样本`" :name="index"><DataTable field-headers :rows="part.preview" height="260"/><template v-if="part.strata"><h4>分层类别样本数（最多显示 50 类）</h4><DataTable :rows="part.strata" height="200"/></template></el-collapse-item></el-collapse>
    </section>
    <template #footer>
      <div class="split-footer">
        <span class="muted" role="status">
          <template v-if="validation">{{validation}}</template>
          <template v-else-if="groupPath">正在编辑「{{datasetLabel(dataset)}}」分支，将更新「{{sourceLabel}}」的整体划分。</template>
          <template v-else-if="plan">更新后生成子集新版本，历史任务仍使用原版本。</template>
          <template v-else>预览各子集的样本后保存划分。</template>
        </span>
        <div>
          <el-button :disabled="saving" @click="emit('update:modelValue',false)">取消</el-button>
          <el-button type="primary" :plain="!!preview" :disabled="!!validation||saving" :loading="previewing" @click="doPreview">预览划分结果</el-button>
          <el-button type="primary" :disabled="!canSave" :loading="saving" @click="apply"><template v-if="groupPath">更新整体方案</template><template v-else>{{plan?'更新划分':'保存划分'}}（{{outputCount}} 个子集）</template></el-button>
        </div>
      </div>
    </template>
    <WindowResizeHandle/>
  </el-dialog>
</template>

<style scoped>
.split-options{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,270px),1fr));gap:0 18px}.split-options .el-form-item{min-width:0}
.split-policy{margin:0 0 16px;line-height:1.6}.split-pairs{display:flex;flex-wrap:wrap;gap:6px 20px;margin:12px 0;font-size:13px;max-height:145px;overflow:auto;overflow-wrap:anywhere}
.split-source,.split-footer{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.split-source{margin-bottom:20px}.split-results{margin-top:24px}.split-results .el-alert{margin-bottom:12px}.split-footer{justify-content:space-between}.split-footer>div{display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end;margin-left:auto}.split-footer .el-button+.el-button{margin-left:0}
</style>

