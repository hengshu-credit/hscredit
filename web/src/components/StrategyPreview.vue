<script setup>
import {computed,onBeforeUnmount,ref,watch} from 'vue'
import {api} from '../api'
import {useFieldLabels,useTargetLabels} from '../use-field-labels'
import {strategyChart,useStrategyPreview} from '../strategy-preview'
import Chart from './Chart.vue'
import ChartFrame from './ChartFrame.vue'
import DataTable from './DataTable.vue'
import DecisionTree from './DecisionTree.vue'
import TreeNodeStatistics from './TreeNodeStatistics.vue'
import PairBinning from './PairBinning.vue'
import StrategyBinTables from './StrategyBinTables.vue'

const props=defineProps({config:Object,primary:String,legacy:Boolean,treeEditor:Object})
const {fieldLabel,conditionLabel}=useFieldLabels()
useTargetLabels(()=>props.config)
const treeFields=computed(()=>props.legacy&&['binary','multiway'].includes(props.config.strategy_mode))
const selected=ref('')
const activeField=computed(()=>props.config.features.includes(selected.value)?selected.value:props.config.features[0])
const request=computed(()=>treeFields.value?{...props.config,features:[activeField.value]}:props.config)
const {result,loading,error,retry,applyTreeEdit,applyTreeEdits,history,checking,editFailure}=useStrategyPreview(
  request,api,()=>props.legacy,()=>props.treeEditor?.snapshotRows(),()=>props.treeEditor?.proposed
)
const controller=new AbortController()
onBeforeUnmount(()=>controller.abort())
function applyList(edits,commit){
  if(props.legacy)return commit()
  return applyTreeEdits(edits,controller.signal,commit)
}
const editNodes=computed(()=>result.value?.edit_nodes)
defineExpose({applyList,checking,editFailure,editNodes})
const mode=computed(()=>treeFields.value?'single':props.config.strategy_mode)
const leafOnly=computed(()=>props.config.library_params?.tree_report?.leaf_only===true)
const title=computed(()=>({single:'单变量分箱',pair:'二维分箱',binary:'二叉树',multiway:'多叉树'})[mode.value]+
  (['binary','multiway'].includes(mode.value)?(leafOnly.value?'叶节点':'全部节点'):''))
const fields=computed(()=>request.value.features.map(fieldLabel).join(' × '))
const target=computed(()=>typeof props.config.target==='object'&&props.config.target!==null?props.primary:conditionLabel(props.primary))
const rows=computed(()=>result.value?.nodes??result.value?.rows??[])
const basis=ref('compare'),activeNode=ref(null),treeView=ref(null)
const amountLabel=computed(()=>props.config.amount?fieldLabel(props.config.amount):'')
watch(()=>props.config.amount,()=>{basis.value='compare'})
watch(result,()=>{activeNode.value=null})
const chart=computed(()=>strategyChart(rows.value,mode.value))
const columns=computed(()=>Object.keys(rows.value[0]||{}).map(key=>{
  const description=key==='分箱标签'||key==='指标含义'
  const minWidth=description?(props.config.strategy_mode==='single'?156:310):key==='分箱'?80:100
  return {key,label:key==='指标含义'?'节点条件':key,minWidth}
}))
const percent=value=>(100*value).toFixed(2)+'%'
function format(key,value){
  if(value==null)return '—'
  if(typeof value!=='number')return value
  if(key==='样本占比'||key==='坏样本率')return percent(value)
  if(key.endsWith('值'))return value.toFixed(4)
  return value.toLocaleString()
}
</script>

<template>
  <section class="panel strategy-preview" aria-label="策略分析预览" :aria-busy="loading">
    <header class="panel-heading">
      <h2>{{title}}分析 <span class="muted" :title="fields">/ {{fields}}</span></h2>
      <el-select v-if="treeFields&&config.features.length>1" class="compact-choice" filterable :model-value="activeField"
                 aria-label="切换预览字段" @change="selected=$event">
        <el-option v-for="field in config.features" :key="field" :label="fieldLabel(field)" :value="field"/>
      </el-select>
      <span class="muted">拟合样本 · {{target}}（主标签）</span>
    </header>
    <p v-if="loading" class="muted" role="status">正在计算{{title}}统计…</p>
    <el-alert v-else-if="error" type="error" :closable="false">
      <template #title>{{error}} <el-button link type="primary" @click="retry++">重新计算</el-button></template>
    </el-alert>
    <template v-else-if="rows.length||result?.tree?.nodes.length">
      <p v-if="legacy&&mode!=='pair'" class="muted">{{treeFields?'当前服务可逐个预览字段分箱，点击「生成分析」查看树节点。':'当前展示探索分箱，完整参数以生成的报告为准。'}}</p>
      <div class="preview-stats">
        <span>有效样本 <strong>{{result.total.toLocaleString()}}</strong></span>
        <span>坏样本 <strong>{{result.bad.toLocaleString()}}</strong></span>
        <span>整体坏样本率 <strong>{{percent(result.bad/result.total)}}</strong></span>
        <span v-if="result.excluded">剔除样本 <strong>{{result.excluded.toLocaleString()}}</strong></span>
        <span v-if="result.nodes">统计{{leafOnly?'叶节点':'节点'}} <strong>{{rows.length}}</strong> 个<template v-if="!leafOnly">，含 {{result.rows.length}} 个叶节点。父子样本有重叠。</template></span>
      </div>
      <DecisionTree v-if="result.tree?.nodes.length" ref="treeView" v-model:basis="basis" v-model:active-node="activeNode"
                    :tree="result.tree" :options="config.library_params?.tree_plot" :amount-label="amountLabel"
                    :editor="treeEditor" :apply-edit="applyTreeEdit" :history="history"/>
      <PairBinning v-if="mode==='pair'" :features="config.features" :grid="result.grid" :merged="result.rows" :marginals="result.marginals"
                   :tables="result.bin_tables" :amount-label="amountLabel"/>
      <el-empty v-else-if="!rows.length" description="当前筛选条件下没有可统计的节点" :image-size="52"/>
      <TreeNodeStatistics v-else-if="result.nodes" :result="result" :config="config" :primary="primary" :basis="basis"
                          :side-by-side="treeView?.sideBySide" :amount-label="amountLabel" v-model:active-node="activeNode"/>
      <template v-else>
        <ChartFrame :label="title"><Chart :option="chart" :aria-label="title+'样本分布与坏样本率'"/></ChartFrame>
        <StrategyBinTables v-if="result.bin_tables?.length" :tables="result.bin_tables" :amount-label="amountLabel" :label="title+'统计表'" :height="390"/>
        <DataTable v-else data-assistant-stats compact continuous :rows="rows" :column-groups="columns" :height="390" :format-value="format" :show-tools="rows.length>10" :aria-label="title+'统计表'"/>
      </template>
    </template>
    <el-empty v-else description="当前配置没有可展示的分组" :image-size="52"/>
  </section>
</template>

<style scoped>
.strategy-preview{margin-top:16px;min-width:0}
.panel-heading{display:flex;flex-wrap:wrap;gap:6px 16px}
.panel-heading h2{display:flex;gap:6px;min-width:0;max-width:100%;white-space:nowrap}
.panel-heading h2 span{font-weight:400;overflow:hidden;text-overflow:ellipsis}
.panel-heading .el-select{width:min(260px,100%)}
.panel-heading .muted,.preview-stats{font-size:var(--font-caption)}
.preview-stats{display:flex;gap:8px 24px;flex-wrap:wrap;color:var(--muted);margin-bottom:12px}
.preview-stats strong{color:var(--text);font-size:var(--font-body);margin-left:4px;font-variant-numeric:tabular-nums}
.chart-area{margin-bottom:12px}
</style>
