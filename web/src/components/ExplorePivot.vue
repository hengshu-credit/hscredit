<script setup>
import {computed,ref,watch} from 'vue'
import {api} from '../api'
import {rememberForm} from '../form-drafts'
import TableFrame from './TableFrame.vue'
import {useTablePagination} from '../table-pagination'
import {pivotRowSizes, pivotColumnSizes, pivotWindow, slicePivot} from '../pivot-pagination'

const props=defineProps({axes:Array,rowFields:Array,columnFields:Array,viewKey:String,job:Object,fieldPreview:Object,group:String,target:String,population:String,fill:Boolean})
const emit=defineEmits(['summary'])
const rows=ref([...props.rowFields]),cols=ref([...props.columnFields]),value=ref(''),method=ref('rows'),buckets=ref(true)
const {page, pageSize}=useTablePagination(30)
const {page:columnPage, pageSize:columnSize}=useTablePagination(12)
const nested=ref(true),totals=ref(true),rowHeight=ref(28),cellWidth=ref(94),digits=ref('auto')
const retry=ref(0),result=ref(null),busy=ref(false),error=ref('')
const tableHeight=ref(null), settingsOpen=ref(false)
const methods={rows:'样本数',count:'有效计数',nunique:'去重计数',sum:'求和',mean:'平均值',median:'中位数',min:'最小值',max:'最大值'}
const fields=computed(()=>props.axes.filter(axis=>props.rowFields.includes(axis.name)||props.columnFields.includes(axis.name)))
const valueFields=computed(()=>fields.value.filter(c=>['rows','count','nunique'].includes(method.value)||c.kind==='numeric'))
function swapFields(previous,next){
  const swap=name=>name===previous?next:name===next?previous:name
  rows.value=rows.value.map(swap)
  cols.value=cols.value.map(swap)
}
function moveField(name,fromRows){
  if(fromRows){
    rows.value=rows.value.filter(field=>field!==name)
    cols.value=[...cols.value,name]
  }else{
    cols.value=cols.value.filter(field=>field!==name)
    rows.value=[...rows.value,name]
  }
}
function changeMethod(next){
  method.value=next
  if(next==='rows'||!valueFields.value.some(c=>c.name===value.value))value.value=''
}
function changeValue(next){
  value.value=next||''
  if(!next)method.value='rows'
  else if(method.value==='rows')method.value=fields.value.find(c=>c.name===next)?.kind==='numeric'?'mean':'count'
}
const rowDepth=ref(0),colDepth=ref(0)
watch(rows,names=>{if(rowDepth.value>=names.length)rowDepth.value=0})
watch(cols,names=>{if(colDepth.value>=names.length)colDepth.value=0})
const shownRows=computed(()=>rows.value.slice(0,rowDepth.value||undefined))
const shownCols=computed(()=>cols.value.slice(0,colDepth.value||undefined))
function transpose(){
  const previous=rows.value
  rows.value=cols.value;cols.value=previous
  const depth=rowDepth.value
  rowDepth.value=colDepth.value;colDepth.value=depth
}
const spec=computed(()=>({rows:shownRows.value,columns:shownCols.value,value:value.value||null,aggregation:method.value,buckets:buckets.value,group:props.group??null,target:props.target||null,population:props.population||'valid'}))
const ready=computed(()=>rows.value.length&&cols.value.length&&(method.value==='rows'||value.value))
watch(spec,()=>{page.value=1;columnPage.value=1},{flush:'sync'})
rememberForm(JSON.stringify(['pivot',props.viewKey,props.rowFields,props.columnFields]),
  ()=>({rows:rows.value,cols:cols.value,value:value.value,method:method.value,buckets:buckets.value,nested:nested.value,totals:totals.value,rowHeight:rowHeight.value,cellWidth:cellWidth.value,digits:digits.value,rowDepth:rowDepth.value,colDepth:colDepth.value,page:page.value,columnPage:columnPage.value,pageSize:pageSize.value,columnSize:columnSize.value}),
  saved=>{
    rows.value=saved.rows;cols.value=saved.cols;value.value=saved.value;method.value=saved.method
    buckets.value=saved.buckets;nested.value=saved.nested;totals.value=saved.totals
    rowHeight.value=saved.rowHeight;cellWidth.value=saved.cellWidth;digits.value=saved.digits
    rowDepth.value=saved.rowDepth;colDepth.value=saved.colDepth
    if(pivotRowSizes.includes(saved.pageSize))pageSize.value=saved.pageSize
    if(pivotColumnSizes.includes(saved.columnSize))columnSize.value=saved.columnSize
    page.value=saved.page;columnPage.value=saved.columnPage
  })
let cachedWindow=null
watch([spec,page,columnPage,pageSize,columnSize,retry],async ([settings,r,c,height,width,attempt],previous,cleanup)=>{
  const controller=new AbortController()
  cleanup(()=>controller.abort())
  error.value='';busy.value=!!ready.value
  if(settings!==previous[0])result.value=null
  if(!ready.value){result.value=null;return}
  try{
    const window=pivotWindow(r,c,height,width)
    if(cachedWindow?.settings!==settings || cachedWindow.page!==window.page || cachedWindow.columnPage!==window.columnPage || cachedWindow.attempt!==attempt){
      const pivot={...settings,page:window.page,column_page:window.columnPage}
      const path=props.fieldPreview?.path||('/jobs/'+props.job.id+'/pivot')
      const body=props.fieldPreview?{...props.fieldPreview.body,pivot}:pivot
      const data=await api(path,{method:'POST',body:JSON.stringify(body),signal:controller.signal})
      if(controller.signal.aborted)return
      cachedWindow={settings,page:window.page,columnPage:window.columnPage,attempt,data}
    }
    result.value=slicePivot(cachedWindow.data,window)
  }catch(e){if(!controller.signal.aborted){result.value=null;error.value=e.message}}
  finally{if(!controller.signal.aborted)busy.value=false}
},{immediate:true})
const label=v=>v??'（缺失）'
const flat=tuple=>tuple.map(label).join(' / ')
const formatter=computed(()=>new Intl.NumberFormat('zh-CN',digits.value==='auto'?{maximumSignificantDigits:10}:{minimumFractionDigits:Number(digits.value),maximumFractionDigits:Number(digits.value)}))
const display=v=>v==null?'—':typeof v==='number'?formatter.value.format(v):v
watch(()=>result.value&&{samples:result.value.samples,rows:result.value.row_count,columns:result.value.column_count,
  total:display(result.value.total),metric:[value.value,methods[method.value]].filter(Boolean).join(' · ')},info=>emit('summary',info))
function span(keys,i,level){
  const same=j=>j>=0&&j<keys.length&&keys[i].slice(0,level+1).every((v,n)=>v===keys[j][n])
  if(same(i-1))return 0
  let end=i+1
  while(same(end))end++
  return end-i
}
</script>
<template>
  <div class="pivot" :class="{'pivot-fill':fill}">
    <div class="pivot-config">
    <div class="pivot-heading"><strong>透视维度</strong><div>
      <el-checkbox v-model="totals">显示合计</el-checkbox>
      <el-button size="small" @click="transpose">互换行列</el-button>
      <el-button size="small" :type="settingsOpen?'primary':undefined" plain :aria-expanded="settingsOpen" @click="settingsOpen=!settingsOpen">透视表设置</el-button>
    </div></div>
    <div class="pivot-controls">
      <fieldset v-for="[side,names] in [['行',rows],['列',cols]]" :key="side"><legend>{{side}}字段</legend>
        <div v-for="(name,i) in names" :key="i" class="pivot-slot">
          <el-select class="compact-choice" :aria-label="side+'字段第'+(i+1)+'层'" :model-value="name" @update:model-value="swapFields(name,$event)" size="small" :empty-values="[null, undefined]">
            <el-option v-for="axis in fields" :key="axis.name" :value="axis.name" :label="axis.name"/>
          </el-select>
          <el-button v-if="names.length>1" link :aria-label="'将'+name+'移至'+(side==='行'?'列':'行')" @click="moveField(name,side==='行')">{{side==='行'?'移至列':'移至行'}}</el-button>
        </div>
      </fieldset>
      <label>值字段<el-select class="compact-choice" :model-value="value" aria-label="值字段" @update:model-value="changeValue($event)" size="small" :empty-values="[null, undefined]"><el-option value="" :label="method==='rows'?'按样本计数':'选择值字段'"/><el-option v-for="axis in valueFields" :key="axis.name" :value="axis.name" :label="axis.name"/></el-select></label>
      <label>聚合方式<el-select class="compact-choice" :model-value="method" aria-label="聚合方式" @update:model-value="changeMethod($event)" size="small" :empty-values="[null, undefined]"><el-option v-for="(name,key) in methods" :key="key" :value="key" :disabled="!['rows','count','nunique'].includes(key)&&!fields.some(axis=>axis.kind==='numeric')" :label="name"/></el-select></label>
    </div>
    <div v-show="settingsOpen" class="pivot-settings" role="group" aria-label="透视表设置">
      <label>维度取值 <el-select class="compact-choice" v-model="buckets" aria-label="维度取值" size="small" :empty-values="[null, undefined]"><el-option :value="true" label="沿用分析轴分箱"/><el-option :value="false" label="原始取值"/></el-select></label>
      <label>表头 <el-select class="compact-choice" v-model="nested" aria-label="表头样式" size="small" :empty-values="[null, undefined]"><el-option :value="true" label="多级合并"/><el-option :value="false" label="平铺路径"/></el-select></label>
      <label>小数位 <el-select class="compact-choice" v-model="digits" aria-label="小数位" size="small" :empty-values="[null, undefined]"><el-option value="auto" label="自动"/><el-option v-for="d in [0,1,2,3,4,6]" :key="d" :value="String(d)" :label="d"/></el-select></label>
      <label>行高（px）<el-input-number v-model="rowHeight" :min="22" :max="64" size="small" controls-position="right" aria-label="透视行高" @change="v=>{if(v==null)rowHeight=28}"/></label>
      <label>列宽（px）<el-input-number v-model="cellWidth" :min="60" :max="240" size="small" controls-position="right" aria-label="透视列宽" @change="v=>{if(v==null)cellWidth=94}"/></label>
      <label v-if="rows.length>1">行展开至 <el-select class="compact-choice" v-model="rowDepth" aria-label="行展开至" size="small" :empty-values="[null, undefined]"><el-option :value="0" label="全部层级"/><el-option v-for="n in rows.length-1" :key="n" :value="n" :label="'第 '+n+' 层'"/></el-select></label>
      <label v-if="cols.length>1">列展开至 <el-select class="compact-choice" v-model="colDepth" aria-label="列展开至" size="small" :empty-values="[null, undefined]"><el-option :value="0" label="全部层级"/><el-option v-for="n in cols.length-1" :key="n" :value="n" :label="'第 '+n+' 层'"/></el-select></label>
    </div></div>
    <p v-if="error" role="alert">{{error}} <el-button link @click="retry++">重试</el-button></p>
    <p v-if="busy&&!result" role="status">正在计算透视表…</p>
    <p v-else-if="!ready" role="status">请选择行字段、列字段和当前聚合需要的值字段。</p>
    <template v-else-if="result">
      <p class="muted">{{shownRows.join(' / ')}} ＼ {{shownCols.join(' / ')}} · {{value}} {{methods[method]}} · {{result.samples.toLocaleString()}} 行样本</p>
      <TableFrame v-if="result.samples" v-model="tableHeight" :fill="fill" v-slot="{viewportStyle}">
      <div class="pivot-scroll" :style="viewportStyle" :aria-busy="busy" tabindex="0">
        <table aria-label="字段交叉透视表" :style="{'--cell-width':cellWidth+'px','--cell-height':rowHeight+'px'}">
          <thead><tr v-for="level in (nested?shownCols.length:1)" :key="level">
            <th v-if="level===1" :rowspan="nested?shownCols.length:1" :colspan="nested?shownRows.length:1">{{shownRows.join(' / ')}} ＼ {{shownCols.join(' / ')}}</th>
            <template v-for="(key,j) in result.column_keys" :key="j"><th v-if="!nested||span(result.column_keys,j,level-1)" :colspan="nested?span(result.column_keys,j,level-1):1" scope="col">{{nested?label(key[level-1]):flat(key)}}</th></template>
            <th v-if="totals&&level===1" :rowspan="nested?shownCols.length:1">行合计</th>
          </tr></thead>
          <tbody><tr v-for="(key,i) in result.row_keys" :key="i">
            <template v-if="nested"><template v-for="(v,k) in key" :key="k"><th v-if="span(result.row_keys,i,k)" :rowspan="span(result.row_keys,i,k)" scope="row">{{label(v)}}</th></template></template><th v-else scope="row">{{flat(key)}}</th>
            <td v-for="(v,j) in result.values[i]" :key="j">{{display(v)}}</td><td v-if="totals">{{display(result.row_totals[i])}}</td>
          </tr></tbody>
          <tfoot v-if="totals"><tr><th :colspan="nested?shownRows.length:1">列合计</th><td v-for="(v,j) in result.column_totals" :key="j">{{display(v)}}</td><td>{{display(result.total)}}</td></tr></tfoot>
        </table>
      </div></TableFrame><p v-else class="muted">没有有效配对样本</p>
      <div class="pivot-pages">
        <div v-if="result.row_count>pivotRowSizes[0]">行页 <el-pagination v-model:current-page="page" v-model:page-size="pageSize" :page-sizes="pivotRowSizes" :total="result.row_count" size="small" layout="sizes,prev,pager,next"/></div>
        <div v-if="result.column_count>pivotColumnSizes[0]">列页 <el-pagination v-model:current-page="columnPage" v-model:page-size="columnSize" :page-sizes="pivotColumnSizes" :total="result.column_count" size="small" layout="sizes,prev,pager,next"/></div>
      </div>
    </template>
  </div>
</template>
<style scoped>
.pivot{min-width:0;container-type:inline-size}
.pivot-fill{display:flex;flex-direction:column;flex:1 0 120px;min-height:120px}
.pivot-fill :is(.pivot-config,.pivot-pages,p){flex:none}
.pivot-config{border:1px solid var(--line-soft);background:var(--soft);padding:10px 12px;margin:6px 0}
.pivot-heading,.pivot-heading>div,.pivot-slot,.pivot-pages,.pivot-pages>div{display:flex;align-items:center;gap:6px}
.pivot-heading{justify-content:space-between;flex-wrap:wrap;margin-bottom:9px;font-size:var(--font-body)}.pivot-heading .el-button+.el-button{margin:0}
.pivot-controls,.pivot-settings{display:grid;align-items:start;gap:10px 16px;grid-template-columns:repeat(4,minmax(0,1fr))}
.pivot-controls fieldset{min-width:0;border:0;margin:0;padding:0}
.pivot-controls legend,.pivot-controls label,.pivot-settings label{font-size:var(--font-caption);color:var(--muted)}
.pivot-controls legend{padding:0;margin-bottom:4px}.pivot-controls label,.pivot-settings label{display:grid;gap:4px;min-width:0}
.pivot-config .el-select,.pivot-config .el-input-number{width:100%;min-width:0}.pivot-slot .el-select{flex:1}.pivot-slot+.pivot-slot{margin-top:4px}
.pivot-settings{grid-template-columns:repeat(auto-fit,minmax(min(128px,100%),1fr));border-top:1px solid var(--border);margin-top:10px;padding-top:10px}
.pivot-heading .el-checkbox{height:26px}
.pivot-scroll{overflow:auto;max-height:440px;border-block:2px solid var(--table-rule)}
.pivot table{border-collapse:separate;border-spacing:0;width:100%;font-size:12px;font-variant-numeric:tabular-nums;color:var(--text)}
.pivot :is(th,td){white-space:nowrap;min-width:var(--cell-width);height:var(--cell-height);padding:3px 8px;box-sizing:border-box;border-inline-end:1px solid var(--line-soft)}
.pivot td{text-align:right}.pivot th{text-align:left;font-weight:600}
.pivot thead{position:sticky;top:0;z-index:1}.pivot thead th{background:var(--table-head);border-bottom:1px solid var(--table-rule)}
.pivot tbody tr{background:var(--table-row)}.pivot tbody tr:nth-child(even){background:var(--table-stripe)}.pivot tbody tr:hover{background:var(--table-hover)}
.pivot tfoot :is(td,th){background:var(--table-head);border-top:1px solid var(--table-rule);font-weight:600}
.pivot-pages{justify-content:space-between;flex-wrap:wrap;gap:8px;padding-top:6px;font-size:var(--font-caption)}
.pivot-pages :deep(.el-pagination){margin:0}
@container(max-width:760px){.pivot-controls{grid-template-columns:repeat(2,minmax(0,1fr))}}
@container(max-width:330px){.pivot-controls{grid-template-columns:minmax(0,1fr)}}
</style>
