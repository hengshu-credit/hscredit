<script setup>
import {useFieldLabels} from '../use-field-labels'
import {computed,onActivated,ref,watch} from 'vue'
import {api} from '../api'
import {rememberForm} from '../form-drafts'
import TableFrame from './TableFrame.vue'
import {pivotSpan,usePivotViewport} from '../pivot-viewport'
const {fieldLabel}=useFieldLabels()

const props=defineProps({axes:Array,rowFields:Array,columnFields:Array,viewKey:String,job:Object,fieldPreview:Object,group:String,target:String,population:String,fill:Boolean})
const emit=defineEmits(['summary'])
const rows=ref([...props.rowFields]),cols=ref([...props.columnFields]),value=ref(''),method=ref('rows'),buckets=ref(true)
const nested=ref(true),totals=ref(true),rowHeight=ref(28),cellWidth=ref(94),digits=ref('auto')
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
rememberForm(JSON.stringify(['pivot',props.viewKey,props.rowFields,props.columnFields]),
  ()=>({rows:rows.value,cols:cols.value,value:value.value,method:method.value,buckets:buckets.value,nested:nested.value,totals:totals.value,rowHeight:rowHeight.value,cellWidth:cellWidth.value,digits:digits.value,rowDepth:rowDepth.value,colDepth:colDepth.value}),
  saved=>{
    rows.value=saved.rows;cols.value=saved.cols;value.value=saved.value;method.value=saved.method
    buckets.value=saved.buckets;nested.value=saved.nested;totals.value=saved.totals
    rowHeight.value=saved.rowHeight;cellWidth.value=saved.cellWidth;digits.value=saved.digits
    rowDepth.value=saved.rowDepth;colDepth.value=saved.colDepth
  })
const request=computed(()=>ready.value?{
  path:props.fieldPreview?.path||('/jobs/'+props.job.id+'/pivot'),
  preview:props.fieldPreview?.body,spec:spec.value,
}:null)
const pane=ref(null),top=ref(0),left=ref(0),width=ref(0),height=ref(0)
function sync(){
  const el=pane.value
  if(!el?.clientWidth||!el.clientHeight)return
  top.value=el.scrollTop;left.value=el.scrollLeft
  width.value=el.clientWidth;height.value=el.clientHeight
}
watch(pane,(el,_,cleanup)=>{
  if(!el)return
  const observer=new ResizeObserver(sync)
  observer.observe(el)
  cleanup(()=>observer.disconnect())
  sync()
},{flush:'post'})
onActivated(sync)
watch(request,()=>{
  pane.value?.scrollTo(0,0)
  top.value=0;left.value=0
})
const indexNames=computed(()=>nested.value?shownRows.value.map(fieldLabel):[shownRows.value.map(fieldLabel).join(' / ')])
const indexWidth=computed(()=>Math.min(nested.value?120:192,Math.floor((width.value||640)*.45/indexNames.value.length)))
const headHeight=computed(()=>nested.value?28+shownCols.value.length*(rowHeight.value||28):(rowHeight.value||28))
const size=computed(()=>({
  width:Math.max(0,width.value-indexWidth.value*indexNames.value.length),
  height:Math.max(0,height.value-headHeight.value),rowHeight:rowHeight.value||28,cellWidth:cellWidth.value||94,
}))
const view=computed(()=>({...size.value,top:top.value,left:left.value}))
const {meta,visible,grid,busy,error,retry}=usePivotViewport(request,view,api)
const layout=computed(()=>{
  if(!visible.value)return null
  const {rows,cols}=visible.value,{rowHeight:h,cellWidth:w}=size.value
  const before=cols.start*w,after=(meta.value.column_count-cols.end)*w
  const span=cols.end-cols.start+Number(!!before)+Number(!!after)
  const indexes=indexNames.value.length,extra=Number(totals.value)
  const dataWidth=Math.max(meta.value.column_count*w,size.value.width-extra*w)
  return {
    before,after,span,columns:span+indexes+extra,
    above:rows.start*h,below:(meta.value.row_count-rows.end)*h,
    style:{width:(indexWidth.value*indexes+dataWidth+extra*w)+'px',
      '--index-left':indexWidth.value*indexes+'px','--title-width':Math.min(size.value.width,dataWidth)+'px',
      '--head-height':headHeight.value+'px','--row-height':h+'px','--index-width':indexWidth.value+'px','--cell-width':w+'px'},
  }
})
const label=v=>v??'（缺失）'
const flat=tuple=>tuple.map(label).join(' / ')
const heading=(key,level)=>key?(nested.value?label(key[level]):flat(key)):''
const formatter=computed(()=>new Intl.NumberFormat('zh-CN',digits.value==='auto'?{maximumSignificantDigits:10}:{minimumFractionDigits:Number(digits.value),maximumFractionDigits:Number(digits.value)}))
const display=v=>v===undefined?'':v===null?'—':typeof v==='number'?formatter.value.format(v):v
watch(()=>meta.value&&{samples:meta.value.samples,rows:meta.value.row_count,columns:meta.value.column_count,
  total:display(meta.value.total),metric:[fieldLabel(value.value),methods[method.value]].filter(Boolean).join(' · ')},info=>emit('summary',info))
const span=(keys,i,level)=>nested.value?pivotSpan(keys,i,level):1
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
          <el-select filterable class="compact-choice" :aria-label="side+'字段第'+(i+1)+'层'" :model-value="name" @update:model-value="swapFields(name,$event)" size="small" :empty-values="[null, undefined]">
            <el-option v-for="axis in fields" :key="axis.name" :value="axis.name" :label="fieldLabel(axis.name)"/>
          </el-select>
          <el-button v-if="names.length>1" link :aria-label="'将'+name+'移至'+(side==='行'?'列':'行')" @click="moveField(name,side==='行')">{{side==='行'?'移至列':'移至行'}}</el-button>
        </div>
      </fieldset>
      <label>值字段<el-select filterable class="compact-choice" :model-value="value" aria-label="值字段" @update:model-value="changeValue($event)" size="small" :empty-values="[null, undefined]"><el-option value="" :label="method==='rows'?'按样本计数':'选择值字段'"/><el-option v-for="axis in valueFields" :key="axis.name" :value="axis.name" :label="fieldLabel(axis.name)"/></el-select></label>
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
    <p v-if="error" role="alert">{{error}} <el-button link @click="retry">重试</el-button></p>
    <p v-if="busy&&!meta" role="status">正在计算透视表…</p>
    <p v-else-if="!ready" role="status">请选择行字段、列字段和当前聚合需要的值字段。</p>
    <template v-else-if="meta">
      <p class="pivot-info muted">
        <span>{{value}} {{methods[method]}} · {{meta.samples.toLocaleString()}} 行样本</span>
        <span v-if="meta.samples">{{meta.row_count.toLocaleString()}} 行 × {{meta.column_count.toLocaleString()}} 列</span>
        <span v-if="busy" role="status">正在加载…</span>
      </p>
      <TableFrame v-if="layout" v-model="tableHeight" :fill="fill" :style="{'--pivot-min':(headHeight+size.rowHeight+20)+'px'}" v-slot="{viewportStyle}">
        <div ref="pane" class="pivot-scroll" :style="viewportStyle" :aria-busy="busy" tabindex="0" @scroll.passive="sync">
          <table aria-label="字段交叉透视表" :style="layout.style">
            <colgroup>
              <col v-for="name in indexNames" :key="name" class="pivot-index">
              <col v-if="layout.before" :style="{width:layout.before+'px'}">
              <col v-for="(_,j) in grid.column_keys" :key="visible.cols.start+j">
              <col v-if="layout.after" :style="{width:layout.after+'px'}">
              <col v-if="totals" class="pivot-total">
            </colgroup>
            <thead>
              <tr v-if="nested" class="pivot-field-header">
                <th v-for="(name,k) in indexNames" :key="name" :rowspan="shownCols.length+1" scope="col" class="pinned" :style="{left:k*indexWidth+'px'}" :title="name">{{name}}</th>
                <th class="pivot-column-title" :colspan="layout.span" scope="colgroup"><span>{{shownCols.map(fieldLabel).join(' / ')}}</span></th>
                <th v-if="totals" :rowspan="shownCols.length+1" scope="col">行合计</th>
              </tr>
              <tr v-for="level in (nested?shownCols.length:1)" :key="level">
                <th v-if="!nested" scope="col" class="pinned" :title="indexNames[0]">{{indexNames[0]}}</th>
                <th v-if="layout.before" class="spacer" aria-hidden="true"/>
                <template v-for="(key,j) in grid.column_keys" :key="visible.cols.start+j">
                  <th v-if="span(grid.column_keys,j,level-1)" :colspan="span(grid.column_keys,j,level-1)" scope="col"
                    :class="{loading:!key}" :title="heading(key,level-1)"><span v-if="key">{{heading(key,level-1)}}</span></th>
                </template>
                <th v-if="layout.after" class="spacer" aria-hidden="true"/>
                <th v-if="totals&&!nested" scope="col">行合计</th>
              </tr>
            </thead>
            <tbody>
              <tr v-if="layout.above" aria-hidden="true"><td class="spacer" :colspan="layout.columns" :style="{height:layout.above+'px'}"/></tr>
              <tr v-for="(key,i) in grid.row_keys" :key="visible.rows.start+i" :class="{striped:(visible.rows.start+i)%2}">
                <template v-for="(_,k) in indexNames" :key="k">
                  <th v-if="span(grid.row_keys,i,k)" :rowspan="span(grid.row_keys,i,k)" scope="row" class="pinned"
                    :class="{loading:!key}" :style="{left:k*indexWidth+'px'}" :title="heading(key,k)"><span v-if="key">{{heading(key,k)}}</span></th>
                </template>
                <td v-if="layout.before" class="spacer" aria-hidden="true"/>
                <td v-for="(v,j) in grid.values[i]" :key="visible.cols.start+j" :class="{loading:v===undefined}" :title="display(v)">{{display(v)}}</td>
                <td v-if="layout.after" class="spacer" aria-hidden="true"/>
                <td v-if="totals" class="total" :class="{loading:!key}" :title="display(grid.row_totals[i])">{{display(grid.row_totals[i])}}</td>
              </tr>
              <tr v-if="layout.below" aria-hidden="true"><td class="spacer" :colspan="layout.columns" :style="{height:layout.below+'px'}"/></tr>
            </tbody>
            <tfoot v-if="totals"><tr>
              <th class="pinned" :colspan="indexNames.length" scope="row">列合计</th>
              <td v-if="layout.before" class="spacer" aria-hidden="true"/>
              <td v-for="(v,j) in grid.column_totals" :key="visible.cols.start+j" :class="{loading:v===undefined}" :title="display(v)">{{display(v)}}</td>
              <td v-if="layout.after" class="spacer" aria-hidden="true"/>
              <td :title="display(meta.total)">{{display(meta.total)}}</td>
            </tr></tfoot>
          </table>
        </div>
      </TableFrame>
      <p v-else class="muted">没有有效配对样本</p>
    </template>
  </div>
</template>
<style scoped>
.pivot{min-width:0;container-type:inline-size}
.pivot-fill{display:flex;flex-direction:column;flex:1 0 120px;min-height:120px}
.pivot-fill :is(.pivot-config,p){flex:none}
.pivot-config{border:1px solid var(--line-soft);background:var(--soft);padding:10px 12px;margin:6px 0}
.pivot-heading,.pivot-heading>div,.pivot-slot,.pivot-info{display:flex;align-items:center;gap:6px}
.pivot-heading{justify-content:space-between;flex-wrap:wrap;margin-bottom:9px;font-size:var(--font-body)}.pivot-heading .el-button+.el-button{margin:0}
.pivot-controls,.pivot-settings{display:grid;align-items:start;gap:10px 16px;grid-template-columns:repeat(4,minmax(0,1fr))}
.pivot-controls fieldset{min-width:0;border:0;margin:0;padding:0}
.pivot-controls legend,.pivot-controls label,.pivot-settings label{font-size:var(--font-caption);color:var(--muted)}
.pivot-controls legend{padding:0;margin-bottom:4px}.pivot-controls label,.pivot-settings label{display:grid;gap:4px;min-width:0}
.pivot-config .el-select,.pivot-config .el-input-number{width:100%;min-width:0}.pivot-slot .el-select{flex:1}.pivot-slot+.pivot-slot{margin-top:4px}
.pivot-settings{grid-template-columns:repeat(auto-fit,minmax(min(128px,100%),1fr));border-top:1px solid var(--border);margin-top:10px;padding-top:10px}
.pivot-heading .el-checkbox{height:26px}
.pivot-info{gap:4px 14px;flex-wrap:wrap;margin:6px 0 10px;font-variant-numeric:tabular-nums}
.pivot-info [role=status]{color:var(--accent-text)}
.pivot :deep(.table-frame-content),.pivot :deep(.table-frame-fill){min-height:var(--pivot-min)}
.pivot-scroll{overflow:auto;overflow-anchor:none;max-height:440px;min-height:var(--pivot-min);border-block:2px solid var(--table-rule)}
.pivot-scroll::-webkit-scrollbar:horizontal{height:16px}
.pivot :deep(.table-height-handle){width:min(100%,104px);height:22px;margin:4px auto var(--resize-space,0px)}
.pivot table{table-layout:fixed;border-collapse:separate;border-spacing:0;font-size:12px;font-variant-numeric:tabular-nums;color:var(--text)}
.pivot-index{width:var(--index-width)}.pivot-total{width:var(--cell-width)}
.pivot :is(th,td){white-space:nowrap;overflow:hidden;text-overflow:ellipsis;height:var(--row-height);line-height:16px;padding:0 8px;box-sizing:border-box;border-inline-end:1px solid var(--line-soft)}
.pivot .spacer{padding:0;border:0;height:0}
.pivot td{text-align:right}.pivot th{text-align:left;font-weight:600}
.pivot .pinned{position:sticky;left:0;z-index:1}
.pivot tbody .pinned{background:inherit}
/* 合并单元格可能跨越整个视口。标签跟随滚动，直到下一组进入。 */
.pivot tbody th[rowspan]:not([rowspan="1"]){overflow:visible;vertical-align:top}
.pivot tbody th[rowspan]:not([rowspan="1"]) span{
  display:block;position:sticky;top:var(--head-height);line-height:var(--row-height);overflow:hidden;text-overflow:ellipsis
}
.pivot thead th[scope=col][colspan]:not([colspan="1"]){overflow:visible}
.pivot thead th[scope=col][colspan]:not([colspan="1"]) span{
  display:block;position:sticky;left:calc(var(--index-left) + 8px);width:fit-content;max-width:100%;overflow:hidden;text-overflow:ellipsis
}
.pivot thead{position:sticky;top:0;z-index:2}.pivot thead th{background:var(--table-head);border-bottom:1px solid var(--table-rule)}
.pivot thead .pivot-field-header th{height:28px;background:var(--soft);color:var(--muted);font-size:11px}.pivot thead .pivot-column-title{text-align:center;color:var(--text);font-weight:600}
.pivot thead .pivot-column-title{padding:0;overflow:visible}
.pivot-column-title span{display:block;position:sticky;left:var(--index-left);width:var(--title-width);overflow:hidden;text-overflow:ellipsis}
.pivot tbody tr{background:var(--table-row)}.pivot tbody tr.striped{background:var(--table-stripe)}.pivot tbody tr:hover{background:var(--table-hover)}
.pivot tfoot :is(td,th),.pivot .total{background:var(--table-head);font-weight:600}
.pivot tfoot :is(td,th){border-top:1px solid var(--table-rule)}
.pivot .loading::before{content:'';display:inline-block;width:58%;height:7px;background:var(--line-soft)}
@container(max-width:760px){.pivot-controls{grid-template-columns:repeat(2,minmax(0,1fr))}}
@container(max-width:330px){.pivot-controls{grid-template-columns:minmax(0,1fr)}}
</style>
