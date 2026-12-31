<script setup>
import {computed,ref,shallowRef,watch} from 'vue'
import {ElMessage} from 'element-plus'
import {Download,Document,Grid} from '@element-plus/icons-vue'
import {api,download} from '../api'
import {fileKind} from '../flow-results'
import {isFeatureSummary,isKsMetric,ksColumns,metricStyles} from '../report-format'
import {hasQuantileValues,profileValue} from '../column-profile'
import {useReportDataset,useTargetLabels} from '../use-field-labels'
import WorkbookReport from './WorkbookReport.vue'
import DataTable from './DataTable.vue'

const props=defineProps({job:Object,nodeId:String,output:Object})
const dataset=useReportDataset(()=>props.job)
const {reportLabel}=useTargetLabels(()=>props.job.config,()=>dataset.value,()=>props.job)
const portKeys=computed(()=>Object.keys(props.output.ports||{}).filter(key=>!props.output.ports[key].aggregate))
const port=ref('')
const current=computed(()=>port.value?props.output.ports[port.value]:props.output)
function portName(key){
  const branch=props.output.ports[key]
  const match=/^(?:out|data)(?:_(\d+))?$/.exec(key)
  if(match)return (branch.label||'输出')+' · 数据 '+(match[1]||1)
  return branch.label||'输出 '+key+' · '+branch.step
}
const files=computed(()=>(current.value.files||[]).map(file=>({file,...fileKind(file)})))
const book=ref(''),table=ref(''),page=ref(1),result=shallowRef(null),error=ref(''),retry=ref(0)
const limit=20
// 只有手动画布用步骤编号作为表名前缀。自动画布的模型名、样本名需要保留。
const tableTitle=name=>reportLabel(props.job.kind==='flow'?name.replace(/^[^/]+ \/ /,''):name)
const quickTable=computed(()=>{
  const names=current.value.tables||[]
  return names.find(name=>/评估指标$|评估集 \/ 组合命中$/.test(name))||names[0]
})
const sample=shallowRef(null)
function fetchRows(name,offset,count,signal){
  const query=new URLSearchParams({node_id:props.nodeId,table:name,offset,limit:count})
  return api('/jobs/'+props.job.id+'/node-table?'+query,{signal})
}
watch(quickTable,async(name,_,cleanup)=>{
  sample.value=null
  if(!name)return
  const controller=new AbortController()
  cleanup(()=>controller.abort())
  try{
    const data=await fetchRows(name,0,5,controller.signal)
    if(!controller.signal.aborted&&data.rows.length){
      const columns=data.columns.slice(0,6)
      const fields=columns.map(key=>({key}))
      const keys=ksColumns(fields)
      const hasQuantiles=hasQuantileValues(data.columns)
      const style=metricStyles(fields,data.rows,{hasQuantiles,fixed:true})
      const summary=isFeatureSummary(data.columns)
      const rows=data.rows.map(row=>columns.map(key=>{
        const value=row[key],ks=keys.has(key)||isKsMetric(row.统计项)
        const text=ks||summary?profileValue(ks?'KS':key,value,hasQuantiles):display(key,value)
        return {key,text,style:style(row,key)}
      }))
      sample.value={...data,columns,rows,truncated:data.columns.length>6}
    }
  }catch{/* 保留完整结果表入口，在用户打开表格时展示错误和重试。 */}
},{immediate:true})
function display(column,value){
  if(value==null)return '—'
  if(column==='字段类型')return {numerical:'数值',numeric:'数值',categorical:'类别',datetime:'日期时间'}[value]||value
  if(typeof value==='number')return Number.isInteger(value)?value:Number(value.toPrecision(6))
  return typeof value==='object'?JSON.stringify(value):value
}
function readTable(name){
  table.value=name
  page.value=1
}
watch([table,page,retry],async([name,number],_,cleanup)=>{
  result.value=null
  error.value=''
  if(!name)return
  const controller=new AbortController()
  cleanup(()=>controller.abort())
  try{
    const data=await fetchRows(name,(number-1)*limit,limit,controller.signal)
    if(!controller.signal.aborted)result.value=data
  }catch(e){if(!controller.signal.aborted)error.value=e.message}
})
async function save(file){
  try{await download(props.job.id,file)}catch(e){ElMessage.error(e.message)}
}
</script>
<template>
  <div class="node-result">
    <el-select v-if="portKeys.length>1" v-model="port" aria-label="结果端口" placeholder="全部输出端口" clearable @clear="port=''">
      <el-option v-for="key in portKeys" :key="key" :value="key" :label="portName(key)"/>
    </el-select>
    <dl v-if="Object.keys(current.summary||{}).some(key=>key!=='结果表数'||!current.tables?.length)">
      <div v-for="(value,key) in current.summary" :key="key"><dt>{{key}}</dt><dd>{{value??'—'}}</dd></div>
    </dl>
    <section v-if="sample" class="result-preview">
      <header><h4>{{tableTitle(quickTable)}}</h4>
        <el-button link type="primary" @click="readTable(quickTable)">查看表格</el-button>
      </header>
      <div tabindex="0" role="region" aria-label="结果表摘要">
        <table>
          <thead><tr><th v-for="col in sample.columns" :key="col">{{reportLabel(col)}}</th></tr></thead>
          <tbody><tr v-for="(row,index) in sample.rows" :key="index">
            <td v-for="cell in row" :key="cell.key" :title="String(cell.text)" :style="cell.style">{{cell.text}}</td>
          </tr></tbody>
        </table>
      </div>
      <small v-if="sample.total>5||sample.truncated" class="muted">摘要仅展示前 5 行、前 6 列</small>
    </section>
    <section v-if="files.length">
      <h4>结果文件 · {{files.length}}</h4>
      <div v-for="item in files" :key="item.file" class="file-row">
        <el-icon><Document/></el-icon>
        <div class="filename"><strong>{{item.label}}</strong><span>{{item.file}}</span></div>
        <el-button v-if="item.workbook" type="primary" link @click="book=item.file">预览报告</el-button>
        <el-button v-if="item.publish" link type="primary" tag="a" :href="'#services/'+job.id+'/'+encodeURIComponent(item.file)">发布服务</el-button>
        <el-button link :icon="Download" :aria-label="'下载 '+item.file" title="下载" @click="save(item.file)">下载</el-button>
      </div>
    </section>
    <section v-if="current.tables?.length&&(!sample||current.tables.length>1)">
      <h4>结果表 · {{current.tables.length}}</h4>
      <button v-for="name in current.tables" :key="name" type="button" class="table-link" :title="name" @click="readTable(name)">
        <el-icon><Grid/></el-icon>{{tableTitle(name)}}<small v-if="!port&&portKeys.length>1">{{name.split(' / ')[0]}}</small>
      </button>
    </section>
    <p v-if="!files.length&&!current.tables?.length&&!Object.keys(current.summary||{}).length" class="muted">此步骤已完成，结果传给下游节点。</p>
    <el-dialog :model-value="!!book" :title="'节点报告 · '+book" width="min(1240px,95vw)" append-to-body destroy-on-close @close="book=''">
      <WorkbookReport v-if="book" :key="book" :job="{...job,artifacts:[book]}" :preferred-file="book" :field-source="dataset||null"/>
    </el-dialog>
    <el-dialog :model-value="!!table" :title="'结果表 · '+tableTitle(table)" width="min(1060px,94vw)" append-to-body destroy-on-close @close="readTable('')">
      <div v-if="error" role="alert">{{error}} <el-button link type="primary" @click="retry++">重试</el-button></div>
      <template v-else-if="result">
        <DataTable :rows="result.rows" :column-groups="result.columns.map(key=>({key,label:reportLabel(key)}))" :format-value="display" :show-tools="false" fixed-metric-scale continuous compact :height="420"/>
        <div class="page-row">
          <span class="muted">可预览 {{result.total}} 行</span>
          <el-pagination v-if="result.total>limit" v-model:current-page="page" :total="result.total" :page-size="limit" :pager-count="5" layout="prev,pager,next"/>
        </div>
      </template>
      <p v-else role="status">正在读取结果表…</p>
    </el-dialog>
  </div>
</template>
<style scoped>
.node-result{display:grid;min-width:0;gap:16px;overflow-wrap:anywhere;grid-template-columns:minmax(0,1fr);font-size:var(--font-caption)}
.node-result dl{margin:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,112px),1fr));gap:12px;padding:14px;background:var(--soft);border-radius:var(--radius)}
.node-result dt,.filename span{color:var(--muted);font-size:12px}
.node-result dd{font-size:var(--font-title);margin:3px 0 0;font-weight:600;font-variant-numeric:tabular-nums}
.node-result h4{font-size:inherit;margin:0 0 6px}
.result-preview header{display:flex;align-items:baseline;justify-content:space-between;gap:8px}
.result-preview>div{overflow:auto}
.result-preview table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:right;font-size:12px}
.result-preview :is(th,td){white-space:nowrap;max-width:15em;overflow:hidden;text-overflow:ellipsis;border-bottom:1px solid var(--line-soft);padding:7px 9px}
.result-preview :is(th,td):first-child{text-align:left}
.result-preview th{background:var(--soft);font-weight:500}
.file-row,.table-link,.page-row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:9px 0}
.file-row+.file-row,.table-link+.table-link{border-top:1px solid var(--line-soft)}
.file-row>.el-button{margin:0;font-size:inherit}
.filename{display:grid;min-width:0;gap:3px;flex:1 1 100px}
.filename strong{font-weight:500}
.file-row>.el-icon{color:var(--muted);font-size:16px}
.table-link{text-align:left;font:inherit;border:0;background:none;width:100%;cursor:pointer;color:var(--accent-text);overflow-wrap:anywhere}
.table-link:hover{background:var(--accent-soft)}
.table-link small{margin-left:auto;color:var(--muted)}
.page-row{justify-content:space-between}
</style>
