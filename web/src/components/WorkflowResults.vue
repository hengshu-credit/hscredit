<script setup>
import {useDatasetLabels} from '../dataset-labels'
import TableFrame from './TableFrame.vue'
import {computed,ref,watch} from 'vue'
import FeatureSection from './FeatureSection.vue'
import PairFeaturePanels from './PairFeaturePanels.vue'
import StrategyBinTables from './StrategyBinTables.vue'
import DeferredPanel from './DeferredPanel.vue'
import DataTable from './DataTable.vue'
import ReportImage from './ReportImage.vue'
import {chartImages} from '../use-image'
import WorkbookReport from './WorkbookReport.vue'
import ModelComparison from './ModelComparison.vue'
import TaskOutput from './TaskOutput.vue'
import {taskStatusType} from '../task-center'
import {download} from '../api'
import {ElMessage} from 'element-plus'
import {useFieldLabels,useReportDataset,useTargetLabels} from '../use-field-labels'
import {binValue} from '../pair-binning'
import {metricStyles} from '../report-format'
const {jobDatasetLabel}=useDatasetLabels()
const props=defineProps({job:Object,selectable:Boolean,outputText:String,outputError:String,preview:Object})
const emit=defineEmits(['select'])
const chosen=ref([])
const result=computed(()=>props.job?.result||{})
const tables=computed(()=>Object.entries(result.value.tables||{}).filter(([name])=>!name.startsWith('报告预览')))
const comparisons=computed(()=>tables.value.filter(([name])=>name.startsWith('跨样本指标 / ')))
const comparisonName=ref('')
watch(comparisons,items=>{comparisonName.value=items[0]?.[0]||''},{immediate:true})
const candidates=computed(()=>[...(result.value.candidates||[]),...(result.value.branches||[])].filter(row=>
  result.value.strategy_mode!=='pair'||row.name!=='二维分箱 -3'||Object.values(row.metrics||{}).some(m=>m.样本总数>0)))
const dataset=ref(''),tableName=ref('')
const fieldSource=useReportDataset(()=>props.job,()=>dataset.value)
const {fieldLabel}=useFieldLabels(undefined,()=>fieldSource.value)
const {reportLabel}=useTargetLabels(()=>props.job?.config,()=>fieldSource.value,()=>props.job)
const tableLabel=title=>reportLabel(title.split(' / ').map(fieldLabel).join(' / '))
const ruleField=ref('')
const ruleFields=computed(()=>{
  const resultMap=new Map()
  for(const row of candidates.value){
    // 旧报告没有规则字段清单，按原始表达式中的标识符与本次分析字段取交集。
    const names=result.value.rule_fields?.[row.id]
    if(names)resultMap.set(row.id,names)
    else{
      const tokens=new Set((row.expression||'').match(/[\p{L}\p{N}_]+/gu)||[])
      resultMap.set(row.id,(result.value.features||[]).filter(name=>tokens.has(name)||row.expression?.includes('`'+name+'`')))
    }
  }
  return resultMap
})
const ruleOptions=computed(()=>[...new Set([...ruleFields.value.values()].flat())])
const visibleRules=computed(()=>ruleField.value?candidates.value.filter(row=>ruleFields.value.get(row.id).includes(ruleField.value)):candidates.value)
const ruleStyles=computed(()=>metricStyles([{key:'样本占比'},{key:'坏样本率'}],candidates.value.map(row=>row.metrics?.[dataset.value]).filter(Boolean)))
const ruleCellStyle=({row,column})=>ruleStyles.value(row.metrics?.[dataset.value],column.label)
watch(()=>props.job?.id,()=>{chosen.value=[];ruleField.value=''})
const datasets=computed(()=>result.value.datasets||Object.keys(candidates.value[0]?.metrics||{}))
watch(datasets,names=>{dataset.value=names[0]||''},{immediate:true})
function matchesDataset(name){
  const owner=datasets.value.find(d=>name.startsWith(d+' / ')||name.endsWith(' / '+d))
  return !owner || owner===dataset.value
}
const relevantTables=computed(()=>tables.value.filter(([name])=>!name.startsWith('候选规则 / ')&&!name.startsWith('跨样本指标 / ')&&matchesDataset(name)))
watch(relevantTables,items=>{tableName.value=items[0]?.[0]||''},{immediate:true})
const workbook=computed(()=>props.job.artifacts?.includes('comparison.xlsx')?'comparison.xlsx':result.value.workbooks?.[dataset.value])
const downloads=computed(()=> (props.job?.artifacts||[]).filter(file=>!file.endsWith('.png')&&!file.endsWith('.xlsx')))
const activeRows=computed(()=>result.value.tables?.[tableName.value]||[])
const primaryTable=computed(()=>relevantTables.value.find(([name])=>name===dataset.value+' / 2D分箱表'||name.startsWith('树规则表')&&(!name.includes(' / ')||name.endsWith(' / '+dataset.value)))?.[0])
const gridTable=computed(()=>result.value.tables?.[dataset.value+' / 2D分箱明细表'])
const binTables=computed(()=>result.value.bin_tables?.[dataset.value])
const amountLabel=computed(()=>props.job.config?.amount?fieldLabel(props.job.config.amount):'')
// 工作簿图片由 Excel 预览按需读取。先过滤再拼模型名，避免同一张图在图表页重复列出。
const standalone=img=>!img.title.startsWith('报告预览')
const images=computed(()=>[
  ...(result.value.images||[]).filter(standalone),
  ...Object.values(result.value.visuals||{}).flatMap(v=>(v.images||[]).filter(standalone).map(img=>({...img,title:v.name+' / '+img.title}))),
])
const reportImages=computed(()=>chartImages(props.job.id,images.value.filter(img=>matchesDataset(img.title)),reportLabel))
const primaryImages=computed(()=>chartImages(props.job.id,images.value.filter(i=>i.title==='树图'||i.title===dataset.value+' / 2D分箱图'),reportLabel))
async function save(file){try{await download(props.job.id,file)}catch(e){ElMessage.error(e.message)}}
</script>
<template>
  <section v-if="job" class="panel workflow-results">
    <div class="panel-heading"><div><h2>{{job.kind==='explain'?'样本解释结果':'分析结果'}}</h2><span class="muted">{{jobDatasetLabel(job)}} · 版本 {{job.dataset_revision||1}}</span></div><el-tag :type="taskStatusType(job.status)">{{job.status}}</el-tag></div>
    <el-alert v-if="outputError" :title="'任务进度更新失败，正在重试。'+outputError" type="warning" :closable="false"/>
    <TaskOutput :key="job.id" :job="job" :text="outputText"/>
    <section v-if="job.status==='运行中'&&preview?.title&&preview.rows?.length">
      <div class="panel-heading"><h3>阶段结果 · {{reportLabel(preview.title)}}</h3><span class="muted">预览 {{preview.rows.length}} / {{preview.total}} 行，最多 16 列</span></div>
      <DataTable :rows="preview.rows" compact :show-tools="false"/>
    </section>
    <template v-if="job.status==='失败'">
      <section v-for="[name,rows] in tables" :key="name"><h3>{{tableLabel(name)}}</h3><DataTable :rows="rows" :report-headers="result.table_headers?.[name]"/></section>
    </template>
    <p v-if="result.best_model" class="muted">默认制品 model.joblib · {{result.visuals?.[result.best_model]?.name||result.best_model}}<template v-if="result.validation_scores?.[result.best_model]!=null"> · 验证 AUC {{result.validation_scores[result.best_model].toFixed(4)}}</template> · 分类阈值 {{job.config.threshold}}</p>
    <p v-if="result.note" class="muted">{{result.note}}</p>
    <template v-if="job.status==='成功'">
      <ModelComparison v-if="result.model_comparison?.performance?.length" :key="'comparison-'+job.id" :report="result.model_comparison"
        :downloadable="job.artifacts?.includes('comparison.xlsx')" @download="save"/>
      <div v-if="datasets.length>1" class="result-sample"><label>查看评估样本</label><el-select v-model="dataset" aria-label="查看评估样本"><el-option v-for="label in datasets" :key="label" :value="label" :label="reportLabel(label)"/></el-select></div>
      <section v-if="comparisons.length">
        <div class="panel-heading"><h3>跨样本指标</h3><el-select v-if="comparisons.length>1" v-model="comparisonName" aria-label="选择模型和评估标签" style="width:min(320px,100%)">
          <el-option v-for="([name]) in comparisons" :key="name" :value="name" :label="reportLabel(name.slice('跨样本指标 / '.length))"/>
        </el-select><span v-else class="muted">{{reportLabel(comparisonName.slice('跨样本指标 / '.length))}}</span></div>
        <DataTable :rows="result.tables[comparisonName]||[]" :report-headers="result.table_headers?.[comparisonName]"/>
      </section>
      <section v-if="selectable&&candidates.length">
        <h3>{{result.strategy_mode==='pair'?'二维分箱规则表':['binary','multiway'].includes(result.strategy_mode)?'树节点规则表':'单变量分箱规则表'}}</h3>
        <p class="muted">名称可修改；多选后按“或”合并为一条规则，也可逐条加入规则集。切换数据集可核对同一规则的命中表现。</p>
        <div v-if="ruleOptions.length" class="result-sample">
          <el-select v-model="ruleField" filterable clearable aria-label="按规则字段筛选" placeholder="搜索规则字段名或中文名称">
            <el-option v-for="name in ruleOptions" :key="name" :label="fieldLabel(name)" :value="name"/>
          </el-select>
          <span class="muted">显示 {{visibleRules.length}} / {{candidates.length}} 条规则，已选 {{chosen.length}} 条</span>
        </div>
        <TableFrame max-height="420" v-slot="{tableSize}">
          <el-table v-bind="tableSize" :key="job.id" :data="visibleRules" :cell-style="ruleCellStyle" row-key="id" @selection-change="chosen=$event">
            <el-table-column type="selection" reserve-selection width="40"/>
            <el-table-column label="规则名称" min-width="176"><template #default="{row}"><el-input v-model="row.name" aria-label="规则名称"/></template></el-table-column>
            <el-table-column v-if="ruleOptions.length" label="涉及字段" min-width="168" show-overflow-tooltip><template #default="{row}">{{ruleFields.get(row.id).map(fieldLabel).join('、')}}</template></el-table-column>
            <el-table-column v-for="metric in ['样本总数','样本占比','坏样本率','LIFT值']" :key="metric" :label="metric==='样本总数'?'命中样本数':metric" align="right" min-width="92"><template #default="{row}">{{binValue(metric,row.metrics?.[dataset]?.[metric])}}</template></el-table-column>
            <el-table-column prop="expression" label="精确执行表达式" min-width="320" show-overflow-tooltip>
              <template #default="{row}"><code class="rule-expr">{{row.expression}}</code></template>
            </el-table-column>
          </el-table>
        </TableFrame>
        <div class="download-bar"><el-button :disabled="!chosen.length" @click="emit('select',chosen.map(r=>({...r})))">逐条加入规则集</el-button><el-button :disabled="!chosen.length" @click="emit('select',[{name:chosen.map(r=>r.name).join(' 或 ').slice(0,100),expression:chosen.map(r=>'('+r.expression+')').join(' | ')}])">合并选中分箱并命名</el-button></div>
      </section>
      <section v-if="primaryTable">
        <div class="report-visual-grid"><ReportImage v-for="(img,index) in primaryImages" lazy :key="job.id+img.file" :images="primaryImages" :index="index"/></div>
        <PairFeaturePanels v-if="gridTable&&result.pair_distributions?.[dataset]?.length===2" :marginals="result.pair_distributions[dataset]" :grid="gridTable"
                           :tables="binTables" :amount-label="amountLabel"/>
        <h3>{{result.strategy_mode==='pair'?'合并分箱表':tableLabel(primaryTable)}}</h3>
        <template v-if="result.strategy_mode==='pair'&&binTables?.length">
          <StrategyBinTables label="合并分箱表" :tables="binTables" :amount-label="amountLabel"/>
          <h3>逐格明细表</h3>
          <StrategyBinTables label="逐格明细表" :tables="binTables" part="grid" :amount-label="amountLabel" :height="420"/>
        </template>
        <template v-else>
          <DataTable data-assistant-stats :continuous="result.strategy_mode==='pair'" :rows="result.tables[primaryTable]" :report-headers="result.table_headers?.[primaryTable]"/>
          <template v-if="gridTable">
            <h3>逐格明细表 · 主标签</h3>
            <DataTable data-assistant-stats continuous :rows="gridTable" :format-value="binValue"/>
          </template>
        </template>
      </section>
      <section v-if="result.features?.length">
        <h3>各变量分箱与稳定性</h3>
        <div :class="{'feature-pair':result.strategy_mode==='pair'}">
          <DeferredPanel v-for="feature in result.features" :key="job.id+feature" :label="fieldLabel(feature)">
            <FeatureSection :feature="feature" :job="job.id" :dataset="dataset" :tables="tables" :table-headers="result.table_headers" :images="images"
                            :bin-tables="result.strategy_mode==='single'?binTables:undefined" :amount-label="amountLabel"/>
          </DeferredPanel>
        </div>
      </section>
      <el-tabs v-if="relevantTables.length||reportImages.length" :key="job.id+dataset">
        <el-tab-pane v-if="relevantTables.length" label="评估表格" lazy>
          <el-select v-model="tableName" filterable aria-label="选择评估表格"><el-option v-for="([name]) in relevantTables" :key="name" :label="tableLabel(name)" :value="name"/></el-select>
          <DataTable :continuous="tableName.includes('分箱')" :rows="activeRows" :report-headers="result.table_headers?.[tableName]"/>
        </el-tab-pane>
        <el-tab-pane v-if="reportImages.length" label="分布、趋势与解释图" lazy>
          <div class="report-visual-grid"><ReportImage v-for="(img,index) in reportImages" lazy :key="img.file" :images="reportImages" :index="index"/></div>
        </el-tab-pane>
      </el-tabs>
      <div v-if="downloads.length" class="download-bar"><el-button v-for="file in downloads" :key="file" @click="save(file)">下载 {{file}}</el-button></div>
      <WorkbookReport :key="job.id" :job="job" :preferred-file="workbook" :field-source="fieldSource||null" foldable/>
    </template>
  </section>
</template>
<style scoped>
.rule-expr{font:var(--font-caption)/1.6 var(--code-font);white-space:nowrap}
.report-visual-grid>.report-image:only-child{grid-column:1/-1}
.result-sample{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:14px 0}.result-sample .el-select{width:min(360px,100%)}
.feature-pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.feature-pair>section{min-width:0}@media(max-width:900px){.feature-pair{grid-template-columns:1fr}}
</style>
