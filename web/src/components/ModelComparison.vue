<script setup>
import {computed,inject,onBeforeUnmount,onMounted,ref,watch} from 'vue'
import {Download} from '@element-plus/icons-vue'
import {comparisonColumns,comparisonPalette,comparisonSlice,curveChart,curveTypes,metricChart,metricValue,sampleChart,trendChart,trendSlice} from '../model-comparison'
import {profileValue} from '../column-profile'
import Chart from './Chart.vue'
import ChartFrame from './ChartFrame.vue'
import DataTable from './DataTable.vue'

const props=defineProps({report:{type:Object,required:true},downloadable:Boolean})
defineEmits(['download'])
const {targetLabel,reportLabel}=inject('targetLabels')
const tab=ref('performance'),sizes=ref({})
const surface=ref('#ffffff')
function refreshTheme(){surface.value=getComputedStyle(document.documentElement).getPropertyValue('--surface').trim()||'#ffffff'}
onMounted(()=>{refreshTheme();window.addEventListener('hscredit-theme-change',refreshTheme)})
onBeforeUnmount(()=>window.removeEventListener('hscredit-theme-change',refreshTheme))
const colors=computed(()=>comparisonPalette(Math.max(props.report.models.length,props.report.labels.length),surface.value))
const multiLabel=props.report.labels.length>1
const multiModel=props.report.models.length>1
const title=!multiModel&&multiLabel?'多标签评估':'模型对比'
const axis=ref((!multiModel||props.report.datasets.length===1)&&multiLabel?'标签':'数据集')
const label=ref(props.report.primary_label),dataset=ref(props.report.preferred_dataset)
const curveAxis=ref(!multiModel&&multiLabel?'标签':'模型')
const model=ref((props.report.models.find(row=>row.默认模型==='是')||props.report.models[0]).模型)
const curveName=ref('ROC')
const curve=computed(()=>curveTypes.find(item=>item.key===curveName.value))
const overlay=computed(()=>curveChart(props.report,curve.value,{
  axis:curveAxis.value,dataset:dataset.value,label:label.value,model:model.value,
},curveAxis.value==='标签'?targetLabel:String,colors.value))
const metricName=ref(props.report.metrics[0].name)
const metrics=computed(()=>new Map(props.report.metrics.map(item=>[item.name,item])))
const metric=computed(()=>metrics.value.get(metricName.value))
const multipleAxes=computed(()=>props.report.datasets.length>1&&props.report.labels.length>1)
// 看完曲线可以向下直接核对同一批样本的数值，柱图仍可单独切换指标。
watch(curveAxis,value=>{
  if(multipleAxes.value)axis.value=value==='标签'?'标签':'数据集'
})
watch(curve,value=>{
  if(metrics.value.has(value.metric))metricName.value=value.metric
})
const slice=computed(()=>comparisonSlice(props.report,axis.value,label.value,dataset.value))
const chart=computed(()=>metricChart(slice.value,props.report.models,metric.value,axis.value==='标签'?targetLabel:reportLabel,colors.value))
const allRows=ref(false)
const performanceRows=computed(()=>allRows.value?props.report.performance:slice.value.rows)
const performanceColumns=computed(()=>comparisonColumns([
  '模型',...(allRows.value?['数据集','标签']:[axis.value]),metricName.value,...metrics.value.keys(),'有效样本数','坏样本率',
]))
const hasValues=computed(()=>slice.value.rows.some(row=>Number.isFinite(row[metricName.value])))
const trendAxis=ref(curveAxis.value),trendDimension=ref('时间'),trendGroup=ref()
const standardMetrics=['AUC','KS','PSI'],overview=standardMetrics.join('、')
const trendMetric=ref(overview),allTrends=ref(false)
const across=ref(props.report.datasets.length>1),requestedType=ref('')
const trendSource=computed(()=>props.report.datasets.find(item=>item.数据集===dataset.value))
const trend=computed(()=>trendSlice(props.report,{
  axis:trendAxis.value,dataset:dataset.value,label:label.value,model:model.value,
  dimension:trendDimension.value,group:trendGroup.value,across:across.value,
}))
// “全部数据集”只用于时间轴，保留分组、曲线和样本分布页的单一数据集选择。
const trendDataset=computed({
  get:()=>trend.value.time&&across.value?true:dataset.value,
  set(value){
    if(trend.value.time)across.value=value===true
    if(value!==true)dataset.value=value
  },
})
const trendType=computed(()=>trend.value.canLine&&requestedType.value||trend.value.defaultType)
watch([trendDimension,across,dataset,trendGroup],()=>{requestedType.value=''})
const trendColors=computed(()=>comparisonPalette(trend.value.series.length,surface.value))
const trendNames=computed(()=>trendMetric.value===overview?standardMetrics:[trendMetric.value])
const trendPanels=computed(()=>trendNames.value.map(name=>({
  name,option:trendChart(trend.value,metrics.value.get(name),trendAxis.value==='标签'?targetLabel:String,trendColors.value,
    {type:trendType.value,sourceLabel:reportLabel}),
})))
const trendColumns=computed(()=>{
  const {dimension,time}=trend.value
  const scope=allTrends.value?['模型','数据集','标签','维度','分组','期间']:[
    trendAxis.value,...(time?['期间','数据集']:[]),...(dimension!=='时间'?['分组']:[]),
  ]
  return comparisonColumns([...scope,...trendNames.value,'样本数','有效样本数','坏样本数','坏样本率',...metrics.value.keys(),'模型','标签','数据集'])
})
const frequencies={Y:'年',Q:'季度',M:'月',W:'周',D:'日',h:'小时'}
const dimensions=computed(()=>[...new Set(props.report.distribution.map(row=>row.维度))])
const dimension=ref(dimensions.value.includes('总体')?'总体':dimensions.value[0])
const overall=computed(()=>dimension.value==='总体')
const sampleRows=computed(()=>props.report.distribution.filter(row=>row.标签===label.value&&row.维度===dimension.value&&(overall.value||row.数据集===dataset.value)))
const sampleAxis=computed(()=>overall.value?'数据集':'分组')
const distribution=computed(()=>sampleChart(sampleRows.value,sampleRows.value.map(row=>overall.value?reportLabel(row.数据集):row.分组),colors.value))
const distributionColumns=computed(()=>comparisonColumns([sampleAxis.value,...Object.keys(sampleRows.value[0]||{}).filter(name=>!['标签','分组','数据集','维度'].includes(name))]))
const chooseLabel=computed(()=>tab.value==='samples'||axis.value==='数据集')
const chooseDataset=computed(()=>tab.value==='samples'?!overall.value:axis.value==='标签')
const amountFormat=new Intl.NumberFormat('zh-CN',{minimumFractionDigits:2,maximumFractionDigits:2})
function format(name,value){
  if(name==='数据集')return reportLabel(value)
  if(metrics.value.has(name))return metricValue(metrics.value.get(name),value)
  if(name==='验证AUC')return metricValue(metrics.value.get('AUC'),value)
  if(['金额合计','有效金额','坏样本金额'].includes(name)&&Number.isFinite(value))return amountFormat.format(value)
  return profileValue(name,value)
}
</script>

<template>
  <section class="model-comparison" :aria-label="title+'报告'">
    <header>
      <h3>{{title}} <span class="muted">{{report.models.length}} 个模型 · {{report.datasets.length}} 个数据集 · {{report.labels.length}} 个标签</span></h3>
      <el-button v-if="downloadable" type="primary" plain :icon="Download" @click="$emit('download','comparison.xlsx')">下载模型对比报告（Excel）</el-button>
    </header>
    <p class="training muted">训练主标签 <strong>{{targetLabel(report.primary_label)}}</strong><template v-if="multiLabel"> · 每个模型只用该标签训练。评估不同标签时，复用同一个已拟合模型。</template></p>
    <el-tabs v-model="tab">
      <el-tab-pane label="效果对比" name="performance"/>
      <el-tab-pane v-if="report.trends" label="分组与时间" name="trends"/>
      <el-tab-pane label="样本分布" name="samples"/>
      <el-tab-pane label="模型摘要" name="models"/>
    </el-tabs>
    <section v-if="tab==='performance'&&report.curves?.length" class="curves" aria-label="评估曲线">
      <div class="filters">
        <el-radio-group v-if="multiLabel&&multiModel" v-model="curveAxis" aria-label="曲线对比方式">
          <el-radio-button value="模型">多模型</el-radio-button>
          <el-radio-button value="标签">多标签</el-radio-button>
        </el-radio-group>
        <label>曲线类型
          <el-select v-model="curveName" aria-label="曲线类型">
            <el-option v-for="item in curveTypes" :key="item.key" :value="item.key" :label="item.title||item.key"/>
          </el-select>
        </label>
        <label class="scope">数据集
          <el-select v-if="report.datasets.length>1" v-model="dataset" aria-label="曲线数据集" filterable>
            <el-option v-for="item in report.datasets" :key="item.数据集" :value="item.数据集" :label="reportLabel(item.数据集)"/>
          </el-select>
          <strong v-else>{{reportLabel(dataset)}}</strong>
        </label>
        <label v-if="curveAxis==='模型'" class="scope">评估标签
          <el-select v-if="multiLabel" v-model="label" aria-label="曲线评估标签" filterable>
            <el-option v-for="item in report.labels" :key="item.标签" :value="item.标签" :label="targetLabel(item.标签)"/>
          </el-select>
          <strong v-else>{{targetLabel(label)}}</strong>
        </label>
        <label v-else class="scope">模型
          <el-select v-if="multiModel" v-model="model" aria-label="曲线模型" filterable>
            <el-option v-for="item in report.models" :key="item.模型" :value="item.模型"/>
          </el-select>
          <strong v-else>{{model}}</strong>
        </label>
      </div>
      <p v-if="curve.threshold" class="muted">图例显示判坏阈值为 {{report.threshold}} 时的{{curve.key}}，坏样本概率达到阈值即判为坏样本。</p>
      <ChartFrame v-if="overlay" v-model="sizes.curves" label="评估曲线">
        <Chart :option="overlay" :aria-label="'多'+curveAxis+'对比 · '+(curve.title||curve.key)+'曲线'"/>
      </ChartFrame>
      <p v-else class="empty muted" role="status">当前范围没有可绘制的{{curve.title||curve.key}}曲线</p>
      <h4>指标对比</h4>
    </section>
    <div v-if="tab==='performance'||tab==='samples'" class="filters">
      <template v-if="tab==='performance'">
        <el-radio-group v-if="multipleAxes" v-model="axis" aria-label="对比维度">
          <el-radio-button value="数据集">按数据集</el-radio-button>
          <el-radio-button value="标签">按标签</el-radio-button>
        </el-radio-group>
        <label>对比指标
          <el-select v-model="metricName" aria-label="对比指标">
            <el-option v-for="item in report.metrics" :key="item.name" :value="item.name"/>
          </el-select>
        </label>
      </template>
      <label v-else-if="dimensions.length>1">分布维度
        <el-select v-model="dimension" aria-label="分布维度">
          <el-option v-for="name in dimensions" :key="name" :value="name"/>
        </el-select>
      </label>
      <label v-if="chooseLabel" class="scope">评估标签
        <el-select v-if="report.labels.length>1" v-model="label" aria-label="对比评估标签" filterable>
          <el-option v-for="item in report.labels" :key="item.标签" :value="item.标签" :label="targetLabel(item.标签)"/>
        </el-select>
        <strong v-else>{{targetLabel(label)}}</strong>
      </label>
      <label v-if="chooseDataset" class="scope">数据集
        <el-select v-if="report.datasets.length>1" v-model="dataset" aria-label="对比数据集" filterable>
          <el-option v-for="item in report.datasets" :key="item.数据集" :value="item.数据集" :label="reportLabel(item.数据集)"/>
        </el-select>
        <strong v-else>{{reportLabel(dataset)}}</strong>
      </label>
    </div>
    <template v-if="tab==='performance'">
      <p class="muted"><strong>{{metric.name}} · {{metric.direction==='min'?'越低越好':'越高越好'}}</strong>　{{metric.description}}<template v-if="['准确率','精确率','召回率','F1'].includes(metric.name)">　坏样本概率 ≥ {{report.threshold}} 判为坏样本。</template></p>
      <ChartFrame v-if="hasValues" v-model="sizes.performance" label="模型效果对比">
        <Chart :option="chart" :aria-label="'各模型按'+axis+'对比'+metric.name"/>
      </ChartFrame>
      <p v-else class="empty muted" role="status">当前范围没有可绘制的 {{metric.name}} 数值</p>
      <header v-if="multipleAxes" class="details">
        <h4>指标明细</h4>
        <el-switch v-model="allRows" active-text="展示全部数据集和标签" aria-label="展示全部数据集和标签"/>
      </header>
      <DataTable :key="axis+metricName+allRows" data-assistant-stats compact :show-tools="performanceRows.length>10" :rows="performanceRows"
        :column-groups="performanceColumns" :format-value="format"/>
    </template>
    <p v-else-if="tab==='trends'&&!report.trends.length" class="empty muted">在「配置运行参数」的「评估报告」中选择时间字段或分组字段，重新运行后可查看各模型的分组与时间趋势。</p>
    <section v-else-if="tab==='trends'" class="trends" aria-label="分组与时间表现">
      <div class="filters">
        <el-radio-group v-if="multiLabel&&multiModel" v-model="trendAxis" aria-label="趋势对比方式">
          <el-radio-button value="模型">多模型</el-radio-button>
          <el-radio-button value="标签">多标签</el-radio-button>
        </el-radio-group>
        <label class="scope">数据集
          <el-select v-if="report.datasets.length>1" v-model="trendDataset" aria-label="趋势数据集" filterable>
            <el-option v-if="trend.time" :value="true" label="全部数据集"/>
            <el-option v-for="item in report.datasets" :key="item.数据集" :value="item.数据集" :label="reportLabel(item.数据集)"/>
          </el-select>
          <strong v-else>{{reportLabel(dataset)}}</strong>
        </label>
        <label v-if="trendAxis==='模型'" class="scope">评估标签
          <el-select v-if="multiLabel" v-model="label" aria-label="趋势评估标签" filterable>
            <el-option v-for="item in report.labels" :key="item.标签" :value="item.标签" :label="targetLabel(item.标签)"/>
          </el-select>
          <strong v-else>{{targetLabel(label)}}</strong>
        </label>
        <label v-else class="scope">模型
          <el-select v-if="multiModel" v-model="model" aria-label="趋势模型" filterable>
            <el-option v-for="item in report.models" :key="item.模型" :value="item.模型"/>
          </el-select>
          <strong v-else>{{model}}</strong>
        </label>
      </div>
      <div class="filters">
        <el-radio-group v-if="trend.dimensions.length>1" :model-value="trend.dimension" @update:model-value="trendDimension=$event" aria-label="趋势维度">
          <el-radio-button v-for="key in trend.dimensions" :key="key" :value="key">{{key==='分组时间'?'分组内时间':key}}</el-radio-button>
        </el-radio-group>
        <label v-if="trend.groups.length" class="scope">分组
          <el-select :model-value="trend.group" @update:model-value="trendGroup=$event" filterable aria-label="趋势分组">
            <el-option v-for="name in trend.groups" :key="name" :value="name"/>
          </el-select>
        </label>
        <label>展示指标
          <el-select v-model="trendMetric" aria-label="趋势指标">
            <el-option :value="overview"/>
            <el-option v-for="item in report.metrics" :key="item.name" :value="item.name"/>
          </el-select>
        </label>
        <el-radio-group v-if="trend.time" :model-value="trendType" @update:model-value="requestedType=$event" aria-label="趋势图类型">
          <el-radio-button value="line" :disabled="!trend.canLine">折线图</el-radio-button>
          <el-radio-button value="bar">柱状图</el-radio-button>
        </el-radio-group>
      </div>
      <div v-if="trend.time&&across&&trend.ranges.length" class="trend-sources muted">
        <span v-for="item in trend.ranges" :key="item.dataset">
          <strong>{{reportLabel(item.dataset)}}</strong> {{item.start}}<template v-if="item.start!==item.end"> 至 {{item.end}}</template>
        </span>
      </div>
      <p class="muted">
        <template v-if="trend.dimension!=='时间'&&trendSource.分组字段">分组字段 <strong>{{trendSource.分组字段}}</strong> · </template>
        <template v-if="trend.time&&trendSource.时间字段">时间字段 <strong>{{trendSource.时间字段}}</strong>（{{frequencies[trendSource.时间频率]||trendSource.时间频率}}） · </template>
        <template v-if="trend.overlap">时间范围重叠，各数据集分别展示。</template>
        <template v-if="trend.time">没有连续两期有效值的系列以柱形展示。</template>
        PSI 以同一模型、同一标签的全部有效训练样本为基准。<template v-if="trend.hasMissing">日期缺失的样本仅列在明细中。</template>
      </p>
      <div class="trend-grid">
        <article v-for="panel in trendPanels" :key="panel.name">
          <h4>{{panel.name}} <span class="muted">{{metrics.get(panel.name).direction==='min'?'越低越好':'越高越好'}}</span></h4>
          <ChartFrame v-if="panel.option" v-model="sizes[panel.name]" :label="panel.name+'趋势'">
            <Chart :option="panel.option" :aria-label="panel.name+' · '+trend.dimension+'对比'"/>
          </ChartFrame>
          <p v-else class="empty muted" role="status">当前范围没有可绘制的 {{panel.name}} 数值</p>
        </article>
      </div>
      <header class="details">
        <h4>分组与时间明细</h4>
        <el-switch v-model="allTrends" active-text="展示全部分组与时间明细" aria-label="展示全部分组与时间明细"/>
      </header>
      <DataTable :key="allTrends+'-'+trend.dimension+'-'+trendAxis+'-'+trendMetric" data-assistant-stats compact
        :rows="allTrends?report.trends:trend.rows" :column-groups="trendColumns" :format-value="format"/>
    </section>
    <template v-else-if="tab==='samples'">
      <ChartFrame v-if="sampleRows.length" v-model="sizes.samples" label="样本分布">
        <Chart :option="distribution" :aria-label="dimension+'样本数与坏样本率'"/>
      </ChartFrame>
      <DataTable data-assistant-stats compact :show-tools="sampleRows.length>10" :rows="sampleRows" :column-groups="distributionColumns" :format-value="format"/>
      <h4>数据集介绍</h4>
      <DataTable compact :show-tools="false" :rows="report.datasets" :column-groups="comparisonColumns(Object.keys(report.datasets[0]))" :format-value="format"/>
      <h4>标签定义</h4>
      <DataTable compact :show-tools="false" :rows="report.labels" :column-groups="comparisonColumns(Object.keys(report.labels[0]))" :format-value="format"/>
    </template>
    <template v-else>
      <p class="muted">训练标签 <strong>{{targetLabel(report.primary_label)}}</strong> · 分类阈值 {{report.threshold}}<template v-if="report.models.length>1"> · 默认模型按训练内验证 AUC 选出</template></p>
      <DataTable compact :show-tools="false" :rows="report.models" :column-groups="comparisonColumns(Object.keys(report.models[0]))" :format-value="format"/>
    </template>
  </section>
</template>

<style scoped>
.model-comparison{container-type:inline-size;min-width:0;margin-bottom:16px}
header,.filters{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between}
h3{display:flex;align-items:baseline;flex-wrap:wrap;gap:4px 12px;margin:0}
h4{margin:16px 0 8px}
.details{margin-bottom:8px}
.details h4{margin:0}
.muted{font-weight:400;margin:0;overflow-wrap:anywhere}
.training{margin-top:8px}
.curves{--chart-height:350px}
.curves h4{border-top:1px solid var(--line-soft);padding-top:14px}
.curves .filters>label{width:min(176px,100%)}
.curves .filters>label.scope{width:min(312px,100%)}
.trend-sources{display:flex;flex-wrap:wrap;gap:4px 18px;margin-bottom:6px}
.trend-sources strong{margin-right:4px}
.trend-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:12px 0}
.trend-grid article{min-width:0;border:1px solid var(--line-soft);padding:12px}
.trend-grid article:only-child{grid-column:1/-1;--chart-height:336px}
.trend-grid h4{display:flex;align-items:center;justify-content:space-between;margin:0 0 10px}
.trend-grid .chart-area{margin-bottom:0}
.trend-grid .empty{min-height:280px}
@container (max-width:980px){.trend-grid{grid-template-columns:minmax(0,1fr)}}
strong{font-weight:600;color:var(--text);overflow-wrap:anywhere}
.filters{margin-bottom:10px}
.filters>.el-radio-group{flex-wrap:nowrap}
.filters>label{display:grid;grid-template-columns:auto minmax(0,1fr);align-items:center;gap:8px;min-width:0;width:min(216px,100%);font-size:var(--font-caption);color:var(--muted)}
.filters>label.scope{width:min(324px,100%)}
.empty{display:grid;place-items:center;min-height:140px;background:var(--soft)}
.chart-area,.empty,p.muted{margin-bottom:10px}
@container (max-width:520px){
  .model-comparison .filters>label,.model-comparison .filters>label.scope{width:100%}
  .model-comparison :deep(.el-table-fixed-column--left){position:relative!important;left:auto!important}
}
</style>
