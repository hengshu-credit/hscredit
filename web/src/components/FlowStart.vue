<script setup>
import {computed,ref,shallowRef,watch,provide} from 'vue'
import {Plus,Right} from '@element-plus/icons-vue'
import {api} from '../api'
import {useDatasetLabels} from '../dataset-labels'
import {annotatedColumns} from '../field-labels'
import {starterGraph,starters} from '../flow-starters'
import {datasetLabelParams,labelFields,nodeSummary} from '../flow-graph'
import FieldSelect from './FieldSelect.vue'
import DatasetImport from './DatasetImport.vue'
import GraphDatasetImport from './GraphDatasetImport.vue'

const props=defineProps({catalog:Object,datasets:Array,hint:Object,direction:String})
const emit=defineEmits(['add','start','created'])
const {datasetLabel}=useDatasetLabels()
const kind=ref(''),id=ref(''),data=shallowRef(null),error=ref(''),pending=ref(false)
const target=ref(''),features=ref([]),positive=ref(1)
provide('fieldPickerDataset',data)
const graph=computed(()=>kind.value==='graph')
const choices=computed(()=>props.datasets.filter(d=>(d.kind==='graph')===graph.value))
const columns=computed(()=>annotatedColumns(data.value))
const targets=computed(()=>columns.value.filter(c=>kind.value==='regression'?c.kind==='numeric':c.unique===2))
const values=computed(()=>targets.value.find(c=>c.name===target.value)?.values||[])
const useDefault=ref(false)
const defaults=computed(()=>kind.value==='regression'?null:datasetLabelParams(data.value))
const definition=computed(()=>useDefault.value&&defaults.value)
const fields=computed(()=>definition.value?labelFields(definition.value,columns.value).filter(c=>!c.labelSource&&!c.labelField):columns.value.filter(c=>c.name!==target.value))
const exploration=computed(()=>kind.value==='exploration')
const ready=computed(()=>data.value&&!pending.value&&(graph.value||(definition.value||target.value||exploration.value)&&features.value.length))
function imported(d){
  emit('created')
  id.value=d.id
}
function open(key){
  kind.value=key
  const items=choices.value
  id.value=items.find(d=>d.id===props.hint?.id)?.id||(items.length===1?items[0].id:'')
}
watch(target,name=>{
  features.value=features.value.filter(f=>f!==name)
  positive.value=values.value.some(v=>v.value===1)?1:values.value[0]?.value??1
})
watch(useDefault,()=>{
  const available=new Set(fields.value.map(c=>c.name))
  features.value=features.value.filter(name=>available.has(name))
})
watch([kind,id],async([key,selected],_,cleanup)=>{
  data.value=null;target.value='';features.value=[];useDefault.value=false;error.value='';pending.value=false
  if(!key||!selected)return
  const revision=choices.value.find(d=>d.id===selected)?.revision||1
  const ctl=new AbortController()
  cleanup(()=>ctl.abort())
  pending.value=true
  try{
    const d=await api('/datasets/'+encodeURIComponent(selected)+'?revision='+revision,{signal:ctl.signal})
    if(ctl.signal.aborted)return
    data.value=d
    if(!graph.value){
      useDefault.value=!!defaults.value
      if(!useDefault.value&&key!=='regression'&&targets.value.some(c=>c.name===d.default_target))target.value=d.default_target
      const names=new Set(fields.value.map(c=>c.name))
      const suggested=(d.default_features||[]).filter(name=>names.has(name))
      features.value=exploration.value?suggested.slice(0,3):suggested
    }
  }catch(e){if(!ctl.signal.aborted)error.value=e.message}
  finally{if(!ctl.signal.aborted)pending.value=false}
})
function create(){
  try{
    const next=starterGraph(kind.value,props.catalog,data.value,{target:definition.value?undefined:target.value,features:features.value,positive:positive.value,direction:props.direction})
    emit('start',next)
  }catch(e){error.value=e.message}
}
</script>
<template>
  <div class="flow-start">
    <div class="start-body">
      <h3>从一份数据开始</h3>
      <p>选择目标，自动连接到报告。也可以从左侧拖入节点自由搭建。</p>
      <div class="start-options">
        <button v-for="([label,desc],key) in starters" :key="key" type="button" @click="open(key)">
          <strong>{{label}}</strong><span>{{desc}}</span><el-icon><Right/></el-icon>
        </button>
      </div>
      <el-button :icon="Plus" type="primary" plain @click="emit('add','pandas_frame')">添加数据源</el-button>
    </div>
    <el-dialog :model-value="!!kind" :title="kind?starters[kind][0]+'流程':''" width="min(510px,94vw)" append-to-body @close="kind=''">
      <template v-if="kind&&!choices.length">
        <p class="starter-desc">先导入{{graph?'图数据':'数据表'}}，再继续配置{{starters[kind][0]}}。</p>
        <GraphDatasetImport v-if="graph" @imported="imported"/>
        <DatasetImport v-else embedded :model-value="true" locked-source="file" draft-key="flow-start-file" @imported="imported"/>
      </template>
      <el-form v-else-if="kind" label-position="top" @submit.prevent>
        <p class="starter-desc">{{starters[kind][1]}}。生成后可修改节点和参数，确认后再运行。</p>
        <el-form-item :label="graph?'图数据集':'数据集'">
          <el-select v-model="id" filterable aria-label="起始数据集" placeholder="选择数据集版本">
            <el-option v-for="d in choices" :key="d.id" :value="d.id" :label="datasetLabel(d)+' · v'+(d.revision||1)"/>
          </el-select>
        </el-form-item>
        <p v-if="pending" role="status">正在读取字段…</p>
        <template v-if="data&&!graph">
          <el-form-item v-if="defaults" label="目标变量">
            <el-checkbox v-model="useDefault">使用数据集默认目标</el-checkbox>
            <small v-if="definition" class="muted starter-target">{{nodeSummary({op:'label_definition',params:definition})}}</small>
          </el-form-item>
          <el-form-item v-if="!definition" :label="kind==='regression'?'连续目标':exploration?'分类标签（可选）':'分类标签'">
            <FieldSelect v-model="target" :clearable="exploration" label="目标字段" :fields="targets" :placeholder="kind==='regression'?'选择数值字段':'选择二分类字段'"/>
            <small v-if="!targets.length&&!exploration" class="muted">{{kind==='regression'?'此数据集没有数值目标。':'未找到二分类字段。也可从数据源开始，用标签定义节点配置逾期口径。'}}</small>
          </el-form-item>
          <el-form-item v-if="!definition&&kind!=='regression'&&target&&values.length" label="正类取值">
            <el-select v-model="positive" aria-label="正类取值"><el-option v-for="v in values" :key="v.value" :value="v.value" :label="String(v.value)"/></el-select>
          </el-form-item>
          <el-form-item :label="exploration?'探索字段（1 至 3 个）':'特征字段'">
            <FieldSelect v-model="features" multiple :fields="fields" :limit="exploration?3:undefined" label="特征字段"/>
          </el-form-item>
        </template>
        <p v-if="error" role="alert">{{error}}</p>
      </el-form>
      <template #footer>
        <el-button @click="kind=''">取消</el-button>
        <el-button v-if="choices.length" type="primary" :disabled="!ready" @click="create">生成画布</el-button>
      </template>
    </el-dialog>
  </div>
</template>
<style scoped>
.starter-target{width:100%;overflow-wrap:anywhere}
.flow-start{position:relative;grid-row:2;grid-column:1;display:grid;place-items:safe center;min-height:0;overflow:auto;pointer-events:none;padding:14px}
.start-body{pointer-events:auto;max-width:590px;width:100%;text-align:center;padding:22px;background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);box-shadow:0 6px 28px var(--shadow)}
.start-body h3{margin:0;font-size:18px}
.start-body p,.starter-desc{margin:8px 0 18px;font-size:13px;color:var(--muted);line-height:1.55}
.start-options{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-bottom:18px}
.start-options button{cursor:pointer;text-align:left;display:grid;grid-template-columns:1fr auto;align-items:center;gap:4px;padding:12px 14px;color:var(--text);background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);font-size:14px}
.start-options button:hover,.start-options button:focus-visible{color:var(--accent-text);border-color:var(--accent-text);background:var(--accent-soft)}
.start-options button span{color:var(--muted);font-size:12px;grid-column:1}
.start-options button .el-icon{grid-area:1/2/3/3;color:var(--muted)}
@container(max-width:530px){
  .start-options button span{display:none}
  .start-body{padding:12px}
  .start-options button{padding:8px}
}
</style>
