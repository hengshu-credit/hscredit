<script setup>
import {computed,onBeforeUnmount,onMounted,ref,shallowRef,useId,watch} from 'vue'
import {api} from '../api'
import {useTargetLabels} from '../use-field-labels'
import {profileValue} from '../column-profile'
import {profileBinChart,profileBinRows,profilePath,useBinSettings} from '../profile-binning'
import {featureBinValue} from '../report-columns'
import Chart from './Chart.vue'
import DataTable from './DataTable.vue'

const props=defineProps({dataset:Object,visible:Boolean,themeKey:String})
const profile=defineModel('profile',{type:Object,required:true})
const emit=defineEmits(['resize'])
const {targetLabel}=useTargetLabels(()=>props.dataset.target_definition,()=>props.dataset)
const selected=ref(profile.value.target_index)
const active=computed(()=>profile.value.binning[selected.value])
const settings=computed(()=>profile.value.bin_options)
const {method,count,canSetCount,busy,error,reset,reload}=useBinSettings(
  ()=>settings.value??{methods:[]},
  (config,signal)=>api(profilePath(props.dataset,profile.value.column,config),{signal}),
  result=>{
    const label=result.binning.findIndex(item=>item.name===active.value.name)
    profile.value=result
    selected.value=label<0?result.target_index:label
  },
)
const root=ref(),table=ref(),sort=shallowRef(null),hover=ref(-1),capacity=ref(15)
const group='column-bins-'+useId()
const rows=computed(()=>profileBinRows(active.value.rows,sort.value,profile.value.kind))
const option=computed(()=>profileBinChart(rows.value,capacity.value))
const first=ref(0),last=ref(capacity.value-1)
const visibleRows=computed(()=>rows.value.slice(first.value,last.value+1))
const activeRow=computed(()=>rows.value[hover.value])
function setRange(from,to){
  hover.value=-1
  first.value=from
  last.value=to
  table.value?.scrollTo({scrollTop:0})
}
watch([rows,capacity],()=>setRange(0,capacity.value-1),{immediate:true})
function pointToRow(index){
  hover.value=index
  if(index<first.value||index>last.value)return
  const body=table.value?.$el.querySelector('.el-table__body-wrapper .el-scrollbar__wrap')
  const row=body?.querySelectorAll('tbody tr')[index-first.value]
  if(!row)return
  const rect=row.getBoundingClientRect(),pane=body.getBoundingClientRect()
  if(rect.top<pane.top)body.scrollTop-=pane.top-rect.top
  else if(rect.bottom>pane.bottom)body.scrollTop+=rect.bottom-pane.bottom
}
function pointToBin(row){
  // Element Plus 会代理行对象，使用稳定的箱号定位排序后的横轴。
  hover.value=row?rows.value.findIndex(item=>item.箱号===row.箱号):-1
}
let observer
onMounted(()=>{
  observer=new ResizeObserver(([entry])=>{
    const width=entry.contentRect.width
    if(width>0)capacity.value=Math.max(4,Math.floor((width-110)/38))
  })
  observer.observe(root.value)
})
onBeforeUnmount(()=>observer.disconnect())
const columns=[
  {key:'分箱标签',label:'分箱',minWidth:184,fixed:'left'},
  ...['样本总数','样本占比','好样本数','坏样本数','坏样本率','LIFT值','分档WOE值','分档IV值','分档KS值']
    .map(key=>({key,label:key,minWidth:key==='分档WOE值'?116:100})),
]
watch([active,error],()=>emit('resize'))
</script>

<template>
  <div ref="root" class="profile-bins">
    <div class="profile-target">
      <span>目标标签</span>
      <el-select v-if="profile.binning.length>1" v-model="selected" :teleported="false" aria-label="目标标签" size="small" @keydown.esc.stop>
        <el-option v-for="(item,i) in profile.binning" :key="item.name" :label="targetLabel(item.name)" :value="i">
          <span>{{targetLabel(item.name)}}</span>
          <el-tag v-if="i===profile.target_index" size="small" effect="plain">主标签</el-tag>
        </el-option>
      </el-select>
      <strong v-else>{{targetLabel(active.name)}}</strong>
      <el-tag v-if="selected===profile.target_index" size="small" effect="plain">主标签</el-tag>
    </div>
    <div v-if="settings" class="profile-bin-settings">
      <label class="profile-method">分箱方法
        <el-select v-if="settings.methods.length>1" v-model="method" :teleported="false" aria-label="分箱方法" size="small" @keydown.esc.stop>
          <el-option v-for="item in settings.methods" :key="item.value" :label="item.label" :value="item.value"/>
        </el-select>
        <strong v-else>{{settings.methods[0]?.label}}</strong>
      </label>
      <label v-if="canSetCount" class="profile-count">分箱数
        <el-input-number v-model="count" :min="settings.min" :max="settings.max" :precision="0" :step="1" size="small" aria-label="分箱数" title="普通分箱上限，缺失和无效值单列"/>
      </label>
      <span class="muted" role="status">{{busy?'正在分箱…':'实际 '+rows.length+' 箱'}}</span>
    </div>
    <div v-if="error" class="profile-bin-error" role="alert">
      <span>{{error}}，图表仍显示上次结果。</span>
      <el-button link type="primary" @click="reset">恢复配置</el-button>
      <el-button link type="primary" @click="reload">重试</el-button>
    </div>
    <div class="profile-cards">
      <div v-for="key in ['样本总数','坏样本数','坏样本率']" :key="key">
        <span>{{key==='样本总数'?'有效样本数':key}}</span><strong>{{profileValue(key,active.total[key])}}</strong>
      </div>
    </div>
    <div v-if="active.rows.length" v-loading="busy" :aria-busy="busy">
      <Chart v-if="visible" :option="option" :theme-key="themeKey" class="profile-chart" style="height:230px"
             :sync-group="group" :active-index="hover" @hover-index="pointToRow" @zoom-range="setRange"/>
      <DataTable ref="table" :rows="visibleRows" :column-groups="columns" :height="232" :show-tools="false" :format-value="featureBinValue"
                 continuous compact external-sort :highlight-row="activeRow" @sort-change="sort=$event" @row-hover="pointToBin"/>
      <p class="profile-note"><span v-if="rows.length>capacity">显示第 {{first+1}}–{{last+1}} 行，拖动图下滑块查看更多。</span>各标签共用分箱，坏样本率按箱内有效样本计算。<span v-if="profile.rows>active.total.样本总数">本标签剔除 {{(profile.rows-active.total.样本总数).toLocaleString()}} 行。</span></p>
    </div>
    <el-empty v-else description="当前标签没有有效样本" :image-size="45"/>
  </div>
</template>

<style scoped>
.profile-target{display:flex;align-items:center;gap:8px;margin:0 0 10px;font-size:var(--font-body);color:var(--text)}
.profile-target>span{flex:none}
.profile-target .el-select{flex:1;min-width:0}
.profile-target strong{overflow-wrap:anywhere}
.profile-bin-settings,.profile-bin-settings label,.profile-bin-error{display:flex;align-items:center;gap:8px}
.profile-bin-settings,.profile-bin-error{flex-wrap:wrap;gap:8px 16px;margin-bottom:10px;font-size:var(--font-body)}
.profile-bin-settings label{white-space:nowrap}
.profile-method{flex:1 1 205px;min-width:0}
.profile-method .el-select{flex:1;min-width:0}
.profile-count .el-input-number{width:110px}
.profile-bin-settings .muted{font-size:var(--font-caption);margin-left:auto}
.profile-bin-error{color:var(--el-color-danger)}
.profile-target :deep(.el-select-dropdown__item){display:flex;align-items:center;gap:6px}
.profile-target :deep(.el-select-dropdown__item>span:first-child){min-width:0;overflow:hidden;text-overflow:ellipsis}
.profile-bins .profile-chart{margin:8px 0}
.profile-bins .data-table{--fixed-column-width:184px}
.profile-bins :deep(.el-table--fluid-height){box-sizing:content-box}
.profile-bins :deep(.data-table-compact .el-scrollbar){padding-bottom:0}
.profile-bins :deep(.data-table-compact .el-scrollbar__view){padding-bottom:var(--scroll-height)}
</style>
