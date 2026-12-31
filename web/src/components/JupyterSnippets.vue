<script setup>
import {computed,reactive,ref,watch} from 'vue'
import {Close,CopyDocument,Refresh,Tickets} from '@element-plus/icons-vue'
import {ElMessage} from 'element-plus'
import {useDatasetLabels} from '../dataset-labels'
import {snippetCode} from '../jupyter'
import SamplePicker from './SamplePicker.vue'

const props=defineProps({open:Boolean,dataset:Object})
const emit=defineEmits(['select','refresh','close'])
const {assetTree}=useDatasetLabels()
const form=reactive({kind:'list',columns:[],pin:true,rows:5,group:'',value:'',agg:'sum'})
const graph=computed(()=>props.dataset?.kind==='graph')
const fields=computed(()=>(props.dataset?.columns||[]).map(({name,kind})=>({label:name,value:name,kind})))
const aggregates={sum:'求和',mean:'均值',count:'非空计数',nunique:'去重计数',min:'最小值',max:'最大值'}
const numericOnly=computed(()=>['sum','mean'].includes(form.agg))
const values=computed(()=>fields.value.filter(f=>f.value!==form.group&&(!numericOnly.value||f.kind==='numeric')))
const preview=computed(()=>{
  try{return {code:snippetCode(props.dataset,form)}}
  catch(error){return {error:error.message}}
})

// 收起面板时保留表单。只有切换数据集或版本才重置字段，刷新同版目录不会影响编辑。
watch([()=>props.dataset?.id,()=>props.dataset?.revision],()=>{
  form.kind=!props.dataset?'list':graph.value?'graph':'read'
  form.columns=[]
  form.group=''
  form.value=''
},{immediate:true})
watch(()=>form.kind,kind=>{
  if(kind!=='group'||form.group)return
  const fieldsList=fields.value
  form.group=(fieldsList.find(f=>f.kind!=='numeric')||fieldsList[0])?.value||''
  if(!values.value.length)form.agg='count'
  form.value=values.value[0]?.value||''
})
watch([()=>form.group,()=>form.agg],()=>{
  if(form.value&&!values.value.some(f=>f.value===form.value))form.value=''
})

const source=ref(null)
async function copy(){
  if(!preview.value.code)return
  try{
    await navigator.clipboard.writeText(preview.value.code)
    ElMessage.success('已复制 Python 代码')
  }catch{
    source.value?.select()
    ElMessage.warning('浏览器未允许写入剪贴板，请手动复制已选代码。')
  }
}
</script>

<template>
  <aside v-if="open" id="jupyter-snippets" aria-label="代码片段">
    <header>
      <h2><el-icon><Tickets/></el-icon>代码片段</h2>
      <el-button text :icon="Close" title="关闭代码片段" aria-label="关闭代码片段" @click="emit('close')"/>
    </header>
    <div class="snippet-body">
      <div class="snippet-field">
        <div class="snippet-line">
          <strong>平台数据集</strong>
          <el-button link type="primary" :icon="Refresh" @click="emit('refresh')">刷新数据集</el-button>
        </div>
        <SamplePicker v-if="assetTree.length" :tree="assetTree" :model-value="dataset?.id||''"
          label="平台数据集" placeholder="选择原表或划分子集" @update:model-value="emit('select',$event)"/>
        <span v-else class="muted">暂无数据集，<a href="#datasets">前往数据管理导入</a></span>
        <div v-if="dataset" class="snippet-line">
          <small class="muted">{{dataset.rows.toLocaleString()}} {{graph?'个标签':'行 · '+fields.length.toLocaleString()+' 列'}}</small>
          <el-checkbox v-if="form.kind!=='list'" v-model="form.pin" size="small" title="取消勾选后读取最新版本">固定版本 v{{dataset.revision||1}}</el-checkbox>
        </div>
      </div>
      <el-radio-group v-if="dataset" v-model="form.kind" class="snippet-kinds" aria-label="代码片段类型">
        <el-radio-button v-if="graph" value="graph">图概况</el-radio-button>
        <template v-else>
          <el-radio-button value="read">读取预览</el-radio-button>
          <el-radio-button value="summary">字段概览</el-radio-button>
          <el-radio-button value="group" :disabled="fields.length<2">分组汇总</el-radio-button>
        </template>
        <el-radio-button value="list">查看目录</el-radio-button>
      </el-radio-group>
      <template v-if="form.kind==='read'||form.kind==='summary'">
        <div class="snippet-field">
          <div class="snippet-line"><strong>读取字段</strong><small class="muted">{{form.columns.length?'已选 '+form.columns.length+' 列':'默认读取全部字段'}}</small></div>
          <el-select-v2 v-model="form.columns" :options="fields" multiple filterable clearable collapse-tags
            collapse-tags-tooltip aria-label="读取字段" placeholder="搜索并选择字段，可多选"/>
        </div>
        <div v-if="form.kind==='read'" class="snippet-line">
          <strong>预览行数</strong>
          <el-input-number v-model="form.rows" :min="1" :max="100" :precision="0" aria-label="预览行数"/>
        </div>
      </template>
      <template v-else-if="form.kind==='group'">
        <div class="snippet-field">
          <strong>分组字段</strong>
          <el-select-v2 v-model="form.group" :options="fields" aria-label="分组字段" filterable placeholder="选择分组字段"/>
        </div>
        <div class="snippet-pair">
          <div class="snippet-field">
            <strong>统计字段</strong>
            <el-select-v2 v-model="form.value" :options="values" aria-label="统计字段" filterable
              :placeholder="numericOnly?'选择数值字段':'选择统计字段'" no-data-text="无可选字段，请更换聚合方式或分组字段"/>
          </div>
          <div class="snippet-field">
            <strong>聚合方式</strong>
            <el-select v-model="form.agg" aria-label="聚合方式">
              <el-option v-for="(label,key) in aggregates" :key="key" :label="label" :value="key"/>
            </el-select>
          </div>
        </div>
      </template>
      <div class="snippet-field snippet-preview">
        <div class="snippet-line">
          <strong>Python 代码</strong>
          <el-button type="primary" size="small" :icon="CopyDocument" :disabled="!preview.code" @click="copy">复制代码</el-button>
        </div>
        <textarea v-if="preview.code" ref="source" :value="preview.code" readonly aria-label="Python 代码预览" spellcheck="false"/>
        <span v-else role="alert">{{preview.error}}</span>
        <small class="muted">粘贴到 Python 笔记本的单元格中，按 <kbd>Shift + Enter</kbd> 运行。</small>
      </div>
    </div>
  </aside>
</template>

<style scoped>
#jupyter-snippets{--control-height:var(--toolbar-control-height);--el-component-size:var(--control-height);flex:none;display:flex;flex-direction:column;width:min(390px,100%);min-height:0;background:var(--surface);color:var(--text);border-left:1px solid var(--border)}
header,.snippet-line{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap}
header{flex:none;min-height:42px;border-bottom:1px solid var(--border);padding:5px 10px 5px 16px}
header h2{margin:0;font-size:var(--font-section)}
header .el-icon{color:var(--accent-text)}
.snippet-body{display:flex;flex:1;flex-direction:column;gap:15px;overflow:auto;padding:12px 16px}
.snippet-body>*{flex:none}
.snippet-field{display:grid;grid-template-columns:minmax(0,1fr);gap:6px;min-width:0}
.snippet-line>.el-input-number{width:124px}
.snippet-kinds{display:flex;flex-wrap:nowrap}
.snippet-kinds :deep(.el-radio-button){flex:1;min-width:0}
.snippet-kinds :deep(.el-radio-button__inner){width:100%;font-size:var(--font-caption);padding:0 2px;justify-content:center}
.snippet-pair{display:grid;grid-template-columns:minmax(0,1fr) min(112px,42%);gap:10px}
.snippet-body .snippet-preview{flex:1;min-height:195px;grid-template-rows:auto minmax(120px,1fr) auto}
textarea{width:100%;min-height:0;resize:none;padding:10px 12px;border:1px solid var(--border);background:var(--soft);color:var(--text);font:var(--font-caption)/var(--code-line-height) var(--code-font);overflow-wrap:anywhere;tab-size:4}
textarea:focus{outline:1px solid var(--accent-text);outline-offset:-1px}
[role=alert]{color:var(--danger)}
@container (max-width:900px){
  #jupyter-snippets{position:absolute;inset:0 0 0 auto;z-index:2;box-shadow:-4px 0 12px var(--shadow)}
}
</style>
