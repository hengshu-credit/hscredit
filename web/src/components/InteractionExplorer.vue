<script setup>
import {useFieldLabels,useTargetLabels} from '../use-field-labels'
import ExploreChartGrid from './ExploreChartGrid.vue'
import {Setting} from '@element-plus/icons-vue'
import {computed,defineAsyncComponent,reactive,ref,shallowRef,watch} from 'vue'
import {api} from '../api'
import {groupNames} from '../chart-palette'
import {correlationColor} from '../correlation-chart'
import {rememberForm} from '../form-drafts'
import {restoreExploreLayout} from '../chart-layout'
import Chart from './Chart.vue'
import ChartFrame from './ChartFrame.vue'
import DataTable from './DataTable.vue'
import ExplorePivot from './ExplorePivot.vue'
import {chosenFormat,crossCounts,fieldChoices,kindNames,pairChart,pairChoices} from '../explore-formats'
import {distributionView,groupLabel} from '../grouped-distribution'
import {profileValue} from '../column-profile'
const {fieldLabel}=useFieldLabels()

const Chart3D=defineAsyncComponent(()=>import('./Chart3D.vue'))
const props=defineProps({result:{type:Object,required:true},job:Object,fieldPreview:Object,updating:Boolean,axisSettings:Map,formats:{type:Map,required:true},pairFormats:{type:Map,required:true},themeKey:String})
const emit=defineEmits(['format','pair-format'])
const {targetLabel}=useTargetLabels(()=>props.fieldPreview?.body.labels||props.job?.config)
const filters=reactive(new Map()),show3D=ref(true),labelled=ref(true),jointView=ref('chart')
const targetName=ref(props.result.target_counts?.[0]?.['标签']||''),population=ref('valid'),targetCounts=shallowRef(props.result.target_counts||[])
const result=shallowRef(props.result),targetError=ref(''),loadingSample=ref(false),retry=ref(0)
const groups=computed(()=>groupNames(props.result))
const fieldGroups=computed(()=>groups.value.map(groupLabel))
const groupPages=reactive(new Map())
const appliedTarget=ref(''),appliedPopulation=ref('valid')
let targetSelectionRestored=false
const defaults={top:425,bottom:305,columns:3,chartHeight:280}
const layout=reactive({...defaults})
const sizes=ref({})
const fieldKey=name=>'field:'+name
const pairKey=key=>'pair:'+key
const viewKey=props.job?.id||JSON.stringify([props.fieldPreview.path,props.fieldPreview.body.revision,props.fieldPreview.body.features])
rememberForm('explore-view/'+viewKey,
  ()=>({layout,sizes:sizes.value,filters:[...filters],joint:jointView.value,show3D:show3D.value,labelled:labelled.value}),
  saved=>{
    const restored=restoreExploreLayout(saved)
    Object.assign(layout,restored.layout)
    sizes.value=restored.sizes
    if(!saved.sizes && result.value.axes.length!==2 && layout.chartHeight!==defaults.chartHeight){
      for(const axis of result.value.axes)sizes.value[fieldKey(axis.name)]={height:layout.chartHeight}
      for(const pair of result.value.pairs)sizes.value[pairKey(JSON.stringify(pair.indices.map(i=>result.value.axes[i].name)))]={height:layout.chartHeight}
      layout.chartHeight=defaults.chartHeight
    }
    for(const [key,value] of saved.filters)filters.set(key,value)
    jointView.value=saved.joint;show3D.value=saved.show3D;labelled.value=saved.labelled
    if(Object.hasOwn(saved,'target')){
      targetSelectionRestored=true
      targetName.value=props.fieldPreview&&!targetCounts.value.some(row=>row['标签']===saved.target)?'':saved.target||''
    }
    population.value=saved.population||'valid'
  })
// 预览切换为已完成任务时继续使用同一数据版本的标签口径。
const targetKey=JSON.stringify([props.job?.datasetId||props.fieldPreview?.datasetId,props.job?.revision||props.fieldPreview?.body.revision])
rememberForm('explore-target/'+targetKey,
  ()=>({name:targetName.value,population:population.value}),
  saved=>{
    targetSelectionRestored=true
    if(props.result.target_counts||!props.job?.hasTargets){
      targetName.value=targetCounts.value.some(row=>row['标签']===saved.name)?saved.name:''
    }else targetName.value=saved.name||''
    population.value=saved.population||'valid'
  })
watch([targetName,population,retry],async ([name,sample],_,cleanup)=>{
  const controller=new AbortController()
  cleanup(()=>controller.abort())
  targetError.value=''
  loadingSample.value=!!name
  const path=props.fieldPreview?.path||('/jobs/'+props.job.id+'/target-view')
  try{
    if(props.job?.hasTargets&&!props.result.target_counts&&!targetCounts.value.length){
      const counts=await api(path,{signal:controller.signal})
      if(controller.signal.aborted)return
      targetCounts.value=counts
      if(name&&!counts.some(row=>row['标签']===name)){targetName.value='';return}
      if(!targetSelectionRestored&&!targetName.value)targetName.value=counts[0]?.['标签']||''
    }
    if(name){
      const options=props.fieldPreview?{method:'POST',body:JSON.stringify(props.fieldPreview.body)}:{}
      const chart=await api(path+'?'+new URLSearchParams({target:name,population:sample}),{...options,signal:controller.signal})
      if(controller.signal.aborted)return
      result.value=chart
    }else{
      result.value=props.result
    }
    appliedTarget.value=name
    appliedPopulation.value=sample
  }catch(e){if(!controller.signal.aborted)targetError.value=e.message}
  finally{if(!controller.signal.aborted)loadingSample.value=false}
},{immediate:true})
const cards=computed(()=>(result.value?.distributions||[]).map(dist=>{
  const choices=fieldChoices(dist.kind),format=chosenFormat(choices,props.formats.get(dist.feature))
  const options=props.axisSettings?.get(dist.feature)||{}
  const key=JSON.stringify([dist.feature,result.value.target,props.fieldPreview?.body.group_time||props.job?.config.group_time])
  const view=distributionView(dist,format,options,filters.get(key),groupPages.get(key))
  return {key,choices,format,...view}
}))
function selectGroup(card,index){
  groupPages.delete(card.key)
  filters.set(card.key,index<0?index:card.groups[index].name)
}
const pairs=computed(()=>(result.value?.pairs||[]).map(pair=>{
  const names=pair.indices.map(i=>result.value.axes[i].name)
  const key=JSON.stringify(names),choices=pairChoices(pair.indices.map(i=>result.value.axes[i].kind))
  const format=chosenFormat(choices,props.pairFormats.get(key))
  const labels=[...new Set(pair.density.map(r=>r['标签']))]
  const group=result.value.target&&labels.includes(filters.get(key))?filters.get(key):null
  const categories=format==='stack'?pair.order[1]:['scatter','means'].includes(format)?groups.value:[]
  return {pair,key,names,choices,format,labels,group,categories,option:format==='table'?null:pairChart(pair,result.value.axes,format,group)}
}))
const pivotBrief=ref(null)
function resetLayout(){ sizes.value={}; Object.assign(layout,defaults) }
const grids=computed(()=>{
  const paired=pairs.value.map(pair=>({key:pairKey(pair.key),pair}))
  const margins=cards.value.map(card=>({key:fieldKey(card.dist.feature),card}))
  if(margins.length===2&&paired.length){
    const [x,y]=margins
    return [{key:'two',columns:2,items:[paired[0],y,x,{key:'brief',brief:true}],
      heights:[Math.max(layout.top,(sizes.value[paired[0].key]?.height||0)+116,(sizes.value[y.key]?.height||0)+116),
        Math.max(layout.bottom,(sizes.value[x.key]?.height||0)+100)]}]
  }
  return [{key:'pairs',title:'二维交叉分析',items:paired},{key:'fields',title:margins.length>1?'字段分布':'',items:margins}]
    .filter(g=>g.items.length).map(g=>({...g,columns:layout.columns,
      heights:[Math.max(layout.chartHeight,...g.items.map(item=>sizes.value[item.key]?.height||0))+90]}))
})
const labelColumns=['标签','有效样本','好样本','坏样本','剔除样本','坏样本率'].map(key=>({key,label:key}))
const formatLabel=(key,value)=>value==null?'—':key==='坏样本率'?(100*value).toFixed(2)+'%':typeof value==='number'?value.toLocaleString():value
const pairBrief=computed(()=>{
  const item=pairs.value[0]
  if(!item)return null
  const cells=crossCounts(item.pair,item.group)
  const total=cells.reduce((sum,c)=>sum+c.count,0)
  const largest=cells.reduce((best,c)=>!best||c.count>best.count?c:best,null)
  return {total,largest,occupied:cells.length}
})
const sampleScope=computed(()=>appliedTarget.value?targetLabel(appliedTarget.value)+' · '+({valid:'有效样本',good:'好样本',bad:'坏样本'}[appliedPopulation.value]):'')
const count=n=>n?.toLocaleString()??'—'
</script>

<template>
  <section class="panel exploration-result" aria-label="组合分析结果">
    <header class="result-heading"><h2>分析结果</h2><span v-if="updating" class="muted" role="status">正在更新所选字段的预览…</span><div class="result-actions"><span class="muted">{{job?.name||fieldPreview?.name}} · {{count(props.result.total)}} 行 · {{props.result.axes.length}} 个字段</span>
      <el-popover trigger="click" placement="bottom-end" :width="280">
        <template #reference><el-button size="small" :icon="Setting">布局与显示</el-button></template>
        <div class="layout-settings">
          <label v-if="result.axes.length>2">每行图表数<el-radio-group v-model="layout.columns" size="small" aria-label="每行图表数"><el-radio-button v-for="n in [1,2,3]" :key="n" :value="n">{{n}} 列</el-radio-button></el-radio-group></label>
          <p>拖动图表间的分隔条调整宽高，双击恢复该方向的默认尺寸。</p>
          <el-button size="small" @click="resetLayout">恢复默认布局</el-button>
        </div>
      </el-popover></div></header>
    <section v-if="targetCounts.length" class="target-results" aria-label="目标标签概况">
      <h3>目标标签概况</h3>
      <DataTable data-assistant-stats :rows="targetCounts" :column-groups="labelColumns" :format-value="formatLabel" :show-tools="targetCounts.length>1" :height="230"/>
      <div class="target-controls"><label>图表目标标签 <el-select class="compact-choice" filterable v-model="targetName" size="small" :empty-values="[null, undefined]"><el-option value="" label="全部样本"/><el-option v-for="row in targetCounts" :key="row['标签']" :value="row['标签']" :label="targetLabel(row['标签'])"/></el-select></label>
        <label v-if="targetName">样本范围 <el-select class="compact-choice" v-model="population" size="small" :empty-values="[null, undefined]"><el-option value="valid" label="有效样本"/><el-option value="good" label="好样本"/><el-option value="bad" label="坏样本"/></el-select></label>
        <span v-if="targetName&&!loadingSample&&!targetError" class="muted">当前样本 {{count(result.total)}} 行</span>
      </div>
    </section>
    <p v-if="targetError" role="alert">{{targetError}} <el-button link @click="retry++">重试</el-button></p>
    <p v-if="loadingSample" role="status">正在按目标标签更新图表…</p>
    <details v-if="result.axes.length===3" class="three-d" :open="show3D" @toggle="show3D=$event.target.open"><summary><strong>三变量联合分析</strong><small class="muted">{{sampleScope?sampleScope+' · ':''}}{{count(result.valid)}} 行共同有效</small></summary>
      <template v-if="show3D"><div class="joint-toolbar"><el-radio-group v-model="jointView" size="small" aria-label="联合视图"><el-radio-button value="chart">三维分布</el-radio-button><el-radio-button value="pivot">多级透视表</el-radio-button></el-radio-group>
        <el-checkbox v-if="jointView==='chart'&&(result.target||appliedTarget)" v-model="labelled">按 {{result.target?fieldLabel(result.target):targetLabel(appliedTarget)}} 着色</el-checkbox></div>
        <template v-if="jointView==='chart'">
          <ChartFrame v-model="sizes.joint" label="三维分布" style="--chart-height:520px"><Chart3D :data="result" :groups="groups" :labelled="labelled" :theme-key="themeKey"/></ChartFrame>
        </template>
        <KeepAlive><ExplorePivot v-if="jointView==='pivot'" :axes="result.axes" :row-fields="result.axes.slice(0,2).map(a=>a.name)" :column-fields="[result.axes[2].name]" :view-key="viewKey" :job="job" :field-preview="fieldPreview" :target="appliedTarget" :population="appliedPopulation"/></KeepAlive>
      </template>
    </details>
    <template v-for="section in grids" :key="section.key">
      <h3 v-if="section.title" class="section-title">{{section.title}}</h3>
      <ExploreChartGrid v-model="sizes['grid:'+section.key]" :items="section.items" :columns="section.columns" :heights="section.heights" v-slot="{item:{pair:item,card,brief}}">
        <section v-if="item" class="subplot pair-panel" :aria-label="item.names.join(' × ')+'的交叉结果'">
          <div class="plot-content">
            <header><h4>{{item.names.map(fieldLabel).join(' × ')}}</h4><el-select class="compact-choice" :data-assistant-format="item.choices.find(([id])=>id===item.format)?.[1]" :aria-label="item.names.join(' × ')+'的交叉图形'" :model-value="item.format" @update:model-value="emit('pair-format',item.key,$event)" size="small" :empty-values="[null, undefined]"><el-option v-for="[id,label] in item.choices" :key="id" :value="id" :label="label"/></el-select></header>
            <div class="pair-info"><span v-if="sampleScope" class="muted">{{sampleScope}}</span><span v-if="item.format!=='table'" class="muted">有效配对 {{count(item.pair.valid)}}<template v-if="item.format==='scatter'"> · 全组散点 {{count(item.pair.points.length)}}</template><template v-if="item.pair.pearson!=null"> · 全组 Pearson r <strong :style="{color:correlationColor(item.pair.pearson)}">{{item.pair.pearson.toFixed(3)}}</strong></template></span>
              <label v-if="result.target">{{fieldLabel(result.target)}} <el-select class="compact-choice" filterable :aria-label="item.names.join(' × ')+'的分组筛选'" :model-value="item.group===null?-1:item.labels.indexOf(item.group)" @update:model-value="filters.set(item.key,item.labels[Number($event)]??null)" size="small" :empty-values="[null, undefined]"><el-option :value="-1" label="全部"/><el-option v-for="(name,i) in item.labels" :key="name" :value="i" :label="name"/></el-select></label>
            </div>
            <div v-if="item.option" class="grid-chart"><Chart :option="item.option" :groups="item.categories" :theme-key="themeKey"/></div>
            <KeepAlive><ExplorePivot fill v-if="item.format==='table'" :axes="result.axes" :row-fields="[item.names[1]]" :column-fields="[item.names[0]]" :view-key="viewKey" :job="job" :field-preview="fieldPreview" :group="item.group" :target="appliedTarget" :population="appliedPopulation" @summary="pivotBrief=$event"/></KeepAlive>
          </div>
          <details v-if="item.format==='means'" open><summary>均值与配对样本数</summary><DataTable data-assistant-stats :rows="item.pair.means.filter(r=>item.group===null||r['标签']===item.group)" :height="260"/></details>
        </section>
      <section v-else-if="brief&&pairBrief" class="subplot brief">
        <header><h4>交叉摘要</h4></header>
        <template v-if="pairs[0].format==='table'"><dl v-if="pivotBrief">
          <dt>参与透视</dt><dd>{{count(pivotBrief.samples)}} 行</dd><dt>行列组合</dt><dd>{{count(pivotBrief.rows)}} 行 × {{count(pivotBrief.columns)}} 列</dd>
          <dt>{{pivotBrief.metric}}</dt><dd>{{pivotBrief.total}}</dd>
        </dl><p v-else class="muted">等待透视表结果</p></template>
        <dl v-else><dt>{{pairs[0].group===null?'有效配对':'所选组有效配对'}}</dt><dd>{{count(pairBrief.total)}} 行</dd>
          <dt>占当前样本</dt><dd>{{(result.total?100*pairBrief.total/result.total:0).toFixed(2)}}%</dd>
          <dt>非空交叉格</dt><dd>{{count(pairBrief.occupied)}}</dd>
          <template v-if="pairBrief.largest"><dt>最高频组合</dt><dd>{{pairBrief.largest.x}} × {{pairBrief.largest.y}}（{{count(pairBrief.largest.count)}} 行）</dd></template>
          <template v-if="pairs[0].group===null&&pairs[0].pair.pearson!=null"><dt>Pearson r</dt><dd :style="{color:correlationColor(pairs[0].pair.pearson)}">{{pairs[0].pair.pearson.toFixed(3)}}</dd></template>
        </dl>
      </section>
      <section v-else-if="card" class="subplot marginal" :aria-label="card.dist.feature+'的分析结果'">
        <div class="plot-content">
          <header><h4>{{fieldLabel(card.dist.feature)}}</h4><el-select class="compact-choice" :data-assistant-format="card.choices.find(([id])=>id===card.format)?.[1]" :aria-label="card.dist.feature+'的结果图形'" :model-value="card.format" @update:model-value="emit('format',card.dist.feature,$event)" size="small" :empty-values="[null, undefined]"><el-option v-for="[id,label] in card.choices" :key="id" :value="id" :label="label"/></el-select></header>
          <div class="pair-info">
            <span class="muted">{{sampleScope?sampleScope+' · ':''}}{{kindNames[card.dist.kind]}} · 有效 {{count(card.dist.valid)}} · 缺失 {{count(card.dist.missing)}} · 唯一值 {{count(card.dist.unique)}}<template v-if="card.dist.invalid"> · 无效 {{count(card.dist.invalid)}}</template></span>
            <div v-if="card.groups.length" class="field-groups">
              <label>{{fieldLabel(result.target)}}
                <el-select class="compact-choice" filterable :aria-label="card.dist.feature+'的分布分组'" :model-value="card.index" @update:model-value="selectGroup(card,$event)" size="small" :empty-values="[null, undefined]">
                  <el-option :value="-1" label="全部分组"/>
                  <el-option :value="-2" label="合计"/>
                  <el-option v-for="(group,i) in card.groups" :key="group.name" :label="groupLabel(group.name)" :value="i"/>
                </el-select>
              </label>
              <el-pagination v-if="card.pages>1" size="small" :current-page="card.current" :page-count="card.pages" layout="prev,slot,next" @update:current-page="groupPages.set(card.key,$event)">
                <span>{{card.current}} / {{card.pages}} 页</span>
              </el-pagination>
            </div>
          </div>
          <div v-if="card.option" class="grid-chart">
            <Chart :option="card.option" :groups="card.groups.length&&card.index===-1?fieldGroups:[]" :theme-key="themeKey"/>
            <div v-if="card.pieLabels" class="pie-labels"><span v-for="name in card.pieLabels" :key="name" :title="name">{{name}}</span></div>
          </div>
          <DataTable data-assistant-stats v-else fill :rows="card.rows" :header-filters="!!card.groups.length" :total-key="card.groups.length?'区间':undefined" :format-value="card.groups.length?profileValue:undefined" :height="270"/>
          <p v-if="card.sparse" class="muted">分组与区间较多，仅列出非空区间和合计。</p>
          <p v-if="card.format==='box'" class="muted">须线为最小值和最大值，箱体显示上下四分位数及中位数。</p>
          <p v-else-if="card.dist.kind==='date'" class="muted">{{card.dist.distribution_note}}</p>
          <p v-else-if="card.dist.kind==='text'" class="muted">按非缺失文本的字符数统计。</p>
        </div>
        <details v-if="card.overview.length" open><summary>按 {{fieldLabel(result.target)}} 汇总</summary><DataTable data-assistant-stats header-filters total-key="分组标签" :rows="card.overview" :format-value="profileValue" :height="260"/></details>
      </section>
      </ExploreChartGrid>
    </template>
    <p v-if="pairs.length" class="muted result-note">{{result.note}}</p>
  </section>
</template>

<style scoped>
.exploration-result{container-type:inline-size}
.result-heading,.result-actions,.subplot header,.joint-toolbar,.pair-info,.target-controls{display:flex;align-items:center;flex-wrap:wrap;gap:8px 14px}
.result-heading,.subplot header,.pair-info{justify-content:space-between}
.result-heading{margin-bottom:12px}.result-heading h2,.subplot h4{margin:0}
.target-results h3,.section-title{font-size:var(--font-section);margin:14px 0 8px}
.target-controls{padding:10px 0}.target-controls label,.layout-settings label{display:flex;align-items:center;gap:8px;font-size:var(--font-body)}
.target-controls .el-select{width:145px}.layout-settings p{color:var(--muted);margin:8px 0 12px}
.three-d{padding:12px;border:1px solid var(--border);margin:12px 0 18px;min-width:0}
.three-d>summary{cursor:pointer;color:var(--accent-text);font-size:var(--font-section)}
.three-d>summary small{font-size:var(--font-caption);font-weight:400;margin-inline-start:12px}
.joint-toolbar{border-top:1px solid var(--line-soft);padding:10px 0}
.subplot{display:flex;flex:1 1 0;flex-direction:column;min-width:0;min-height:0;overflow:auto;border:1px solid var(--border)}
.plot-content{display:flex;flex-direction:column;flex:1 0 auto;height:calc(var(--plot-height) - 2px);min-width:0;overflow:auto}
.plot-content,.brief{padding:12px}
.subplot header,.plot-content>p,.pair-info,.subplot details{flex:none}.subplot h4{font-size:var(--font-section);overflow-wrap:anywhere}
.subplot header h4{flex:1 1 12em;min-width:0}
.subplot header .el-select{align-self:flex-start}
.subplot details{margin:0 12px 12px;border-top:1px solid var(--line-soft)}
.subplot summary{cursor:pointer;color:var(--accent-text);font-size:var(--font-body);padding-top:10px}
.subplot header .el-select,.pair-info .el-select{width:145px;max-width:100%}.pair-info,.subplot p{font-size:var(--font-caption);margin:5px 0}
.field-groups,.field-groups label{display:flex;align-items:center;flex-wrap:wrap;gap:6px;min-width:0;overflow-wrap:anywhere}
.field-groups .el-pagination{padding:0;margin:0}
.pie-labels{display:flex;position:absolute;inset:auto 0 0;pointer-events:none;text-align:center;font-size:var(--font-caption)}
.pie-labels span{flex:1;min-width:0;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.grid-chart:has(.pie-labels) :deep(.chart){height:calc(100% - 22px)}
.grid-chart{flex:1 0 200px;min-width:240px;position:relative}.grid-chart :deep(.chart){position:absolute;inset:0;width:100%;height:100%}
.brief dl{display:grid;grid-template-columns:auto 1fr;gap:12px;margin:14px 0;font-size:var(--font-body)}.brief dt{color:var(--muted)}.brief dd{margin:0;overflow-wrap:anywhere}
.result-note{font-size:var(--font-caption);margin:10px 0 0}
</style>
