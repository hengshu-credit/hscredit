<script setup>
import {computed, onBeforeUnmount, onMounted, ref, watch} from 'vue'
import {ElMessage} from 'element-plus'
import {Document, Download, FullScreen, Grid, List, Loading, Search} from '@element-plus/icons-vue'
import {api, download} from '../api'
import {ROWS, useWorkbookViewport} from '../workbook-viewport'
import ReportImage from './ReportImage.vue'
import {useFieldLabels,useReportDataset,useTargetLabels} from '../use-field-labels'
import {isFieldReference,isTargetReference} from '../field-labels'
import {profileValue} from '../column-profile'
import TableFrame from './TableFrame.vue'

const props = defineProps({job:{type:Object,required:true}, foldable:Boolean, preferredFile:String, fieldSource:Object})
const ownSource=useReportDataset(()=>props.fieldSource!==undefined?null:props.job)
const source=computed(()=>props.fieldSource||ownSource.value)
const {aliases,fieldLabel}=useFieldLabels(undefined,()=>source.value)
const {reportLabel}=useTargetLabels(()=>props.job.config,()=>source.value,()=>props.job)
const reportTitle=name=>reportLabel(fieldLabel(name))
const options=computed(()=>(source.value?.columns||[]).map(c=>({value:c.name,label:fieldLabel(c.name)})))
function cellStyle(cell){
  if(cell.metricStyle)return cell.metricStyle
  const style={textAlign:cell.align}
  if(cell.fill)style.backgroundColor=`color-mix(in srgb, ${cell.fill} 48%, var(--table-row))`
  if(cell.bar){
    const {from,to,color}=cell.bar
    style.backgroundImage=`linear-gradient(to right,transparent ${from}%,${color}66 ${from}% ${to}%,transparent ${to}%)`
  }
  return style
}
function cellLabel(cell,row){
  if(!row.header&&['字段类型','趋势'].includes(cell.headerText))return profileValue(cell.headerText,cell.text)
  if((row.header||isFieldReference(cell.headerText))&&aliases.value.has(cell.text))return fieldLabel(cell.text)
  if(row.header||isTargetReference(cell.headerText)||isTargetReference(row.cells[0]?.text)){
    const title=reportLabel(cell.text)
    if(title!==cell.text)return title
  }
  return cell.display??cell.text
}
const root = ref(null), opened = ref(!props.foldable), fullscreen = ref(false)
const files = computed(() => (props.job.artifacts || []).filter(name=>name.endsWith('.xlsx')))
const file=ref(''), sheet=ref(''), pane=ref(null), saving=ref(false)
const readerHeight=ref(null)
const path=computed(()=>'/jobs/'+props.job.id+'/workbooks/'+encodeURIComponent(file.value))
// 一个窗口容纳常规订单与金额宽表，更宽的工作表仍按可见列加载。
const windowSpan=64
async function fetchWindow(name,page,col,signal){
  const query=new URLSearchParams({page,first_col:col,column_count:windowSpan,column_page:Math.ceil(col/30),include_catalog:page===1&&col===1})
  if(name)query.set('sheet',name)
  const data=await api(path.value+'?'+query,{signal})
  if(data.first_col)return {...data,windowSpan}
  // 仍在运行的旧服务以每 30 列返回窗口，页面继续使用连续滚动。
  const cells=data.cells??data.rows.flatMap((row,i)=>row.flatMap((text,j)=>text===''?[]:[{text,row:data.first_row+i,col:col+j,colspan:1,rowspan:1}]))
  const pictures=data.pictures??(page===1&&col===1?Array.from({length:data.image_count},(_,index)=>({row:1,col:1,index})):[])
  return {...data,first_col:col,windowSpan:30,cells,pictures}
}
const {meta:preview,papers,offsets,wide,columnLeft,vw,currentPage,pending,error,showSheet,clear,refresh,goTo,measure,scroll,edgeBar,scrollEdge,releaseAnchor}=useWorkbookViewport(
  pane,(page,col,signal)=>fetchWindow(activeSheet.value,page,col,signal)
)
const sheets=computed(()=>preview.value?.sheets||[])
const activeSheet=computed(()=>preview.value?.sheet)
// 图集按整张工作表编号，未滚入视口的图片也能按需打开。
const sheetImages=computed(()=>{
  const title=reportTitle(activeSheet.value), sheet=encodeURIComponent(activeSheet.value)
  return Array.from({length:preview.value.image_count},(_,index)=>({
    path:path.value+'/images/'+index+'?sheet='+sheet,title:title+' · 图 '+(index+1),
  }))
})
const sheetFilter=ref(''), sheetList=ref(null), rowInput=ref(''), selectedRow=ref(null)
const matchingSheets=computed(()=>{
  const query=sheetFilter.value.trim().toLowerCase()
  return query?sheets.value.filter(name=>reportTitle(name).toLowerCase().includes(query)):sheets.value
})
const chapters=computed(()=>(preview.value?.outline||[]).map((item,value)=>({value,label:reportTitle(item.text)})))
watch([path,opened],()=>{sheetFilter.value=''})
watch(activeSheet,name=>{if(name&&!matchingSheets.value.includes(name))sheetFilter.value=''})
watch([activeSheet,sheetFilter],()=>{
  const list=sheetList.value, button=list?.querySelector('[aria-current]')
  if(!button)return
  const parent=list.getBoundingClientRect(), item=button.getBoundingClientRect()
  if(item.top<parent.top)list.scrollTop+=item.top-parent.top
  else if(item.bottom>parent.bottom)list.scrollTop+=item.bottom-parent.bottom
},{flush:'post'})
// 阅读器连续滚动，页码按所选行数跳转，复用已加载的工作表窗口。
const rowPageSizes=[ROWS, ROWS*2, ROWS*4]
const rowsPerPage=ref(ROWS)
const readerPage=computed(()=>Math.floor((currentPage.value-1)*ROWS/rowsPerPage.value)+1)
function goToReaderPage(number){
  resetLocation()
  return goTo((number-1)*rowsPerPage.value/ROWS+1)
}
function selectFile(value){file.value=value;sheet.value=''}
watch([()=>props.job.id,()=>files.value.join('\n'),()=>props.preferredFile],()=>{
  selectFile(files.value.includes(props.preferredFile)?props.preferredFile:files.value[0])
},{immediate:true})
const opening=ref(false), openError=ref(''), retryOpen=ref(0)
let destination=null
watch([path,sheet,opened,retryOpen],async([filePath,name],previous,onCleanup)=>{
  openError.value='';opening.value=false
  if(!opened.value||!file.value||filePath!==previous[0]){
    destination=null;clear()
  }
  if(!opened.value||!file.value||name===activeSheet.value)return
  const controller=new AbortController()
  onCleanup(()=>controller.abort())
  opening.value=true
  try{
    // 新表首页就绪前，滚动和分页仍读取当前显示的工作表。
    const data=await fetchWindow(name,1,1,controller.signal)
    if(controller.signal.aborted)return
    await showSheet(data)
    if(!controller.signal.aborted&&destination?.sheet===activeSheet.value){
      const link=destination;destination=null;await jump(link)
    }
  }catch(e){if(!controller.signal.aborted)openError.value=e.message}
  finally{if(!controller.signal.aborted)opening.value=false}
},{immediate:true})
function selectSheet(value){
  destination=null
  if(openError.value && value===sheet.value)retryOpen.value++
  sheet.value=value
}
const locating=ref(false),located=ref(null)
let locationRequest
function resetLocation(){
  locationRequest?.abort()
  locating.value=false;located.value=null
  selectedRow.value=null;rowInput.value=''
  releaseAnchor()
}
watch([path,activeSheet,opened],resetLocation)
onBeforeUnmount(()=>locationRequest?.abort())
async function findField(field){
  resetLocation()
  const controller=locationRequest=new AbortController()
  locating.value=true
  try{
    const match=await api(path.value+'/locate?'+new URLSearchParams({sheet:activeSheet.value,field}),{signal:controller.signal})
    if(controller.signal.aborted)return
    if(!match.row){ElMessage.info('当前工作表未找到这个字段');return}
    const found=await jump(match)
    if(!controller.signal.aborted&&found)located.value=match
  }catch(e){if(!controller.signal.aborted)ElMessage.error(e.message)}
  finally{if(!controller.signal.aborted)locating.value=false}
}
async function jumpToRow(){
  const row=Number(rowInput.value)
  if(!Number.isInteger(row)||row<1||row>preview.value.height){
    ElMessage.warning(`请输入 1 至 ${preview.value.height} 之间的行号`)
    return
  }
  resetLocation()
  rowInput.value=String(row)
  const found=await goTo(Math.ceil(row/ROWS),null,row)
  if(found)selectedRow.value=row
  else if(found===false)ElMessage.info('已跳至该行所在页，这一行在当前区域没有内容')
}
function jump(link){
  const col=[...link.col].reduce((n,c)=>n*26+c.charCodeAt(0)-64,0)
  return goTo(Math.ceil(link.row/ROWS),col,link.row)
}
function follow(link){
  resetLocation()
  if(activeSheet.value===link.sheet){selectSheet(link.sheet);return jump(link)}
  destination=link;sheet.value=link.sheet
}
const vMeasure={
  mounted(el,{value}){
    el._paper=value
    const observer=new ResizeObserver(()=>measure(el._paper,el))
    el._sizeObserver=observer;observer.observe(el)
  },
  updated(el,{value,oldValue}){
    if(value!==oldValue){el._paper=value;measure(value,el)}
  },
  unmounted(el){el._sizeObserver?.disconnect()},
}
// 同一张工作表可能有宽窄不同的表格。短表到达右边界后留在视口内。
const vTableWidth={
  mounted(el){
    if(wide.value)return
    const observer=new ResizeObserver(([entry])=>el.style.setProperty('--block-width',entry.contentRect.width+'px'))
    el._widthObserver=observer
    observer.observe(el)
  },
  unmounted(el){el._widthObserver?.disconnect()},
}
function blockStyle(block){
  if(!wide.value)return {}
  if(block.type==='pictures'){
    const offset=columnLeft(block.left)
    return {marginLeft:offset+'px',width:`min(${vw.value}px, calc(100% - ${offset}px))`}
  }
  return {width:vw.value+'px',position:'sticky',left:'0px'}
}
function tableStyle(table,block){
  if (!wide.value) return {}
  const previous=block.tables?.[block.tables.indexOf(table)-1]
  const start=previous?previous.left+previous.columnCount:1
  return {marginLeft:columnLeft(table.left)-columnLeft(start)+'px',width:columnLeft(table.left+table.columnCount)-columnLeft(table.left)+'px'}
}
function retry(){if(openError.value)retryOpen.value++;else{error.value='';refresh()}}
async function save() {
  saving.value = true
  try { await download(props.job.id,file.value) } catch (e) { ElMessage.error(e.message) }
  finally { saving.value = false }
}
const canExpand = !!document.fullscreenEnabled
async function expand() {
  try {
    if (document.fullscreenElement===root.value) await document.exitFullscreen()
    else await root.value.requestFullscreen()
  } catch { ElMessage.error('浏览器未能打开全屏阅读') }
}
function onFullscreen(){ fullscreen.value = document.fullscreenElement===root.value }
onMounted(()=>document.addEventListener('fullscreenchange',onFullscreen))
onBeforeUnmount(()=>document.removeEventListener('fullscreenchange',onFullscreen))
</script>
<template>
  <section v-if="files.length&&job.status==='成功'" ref="root" class="workbook" aria-label="Excel 报告">
    <header class="reader-toolbar">
      <div class="file-title"><span class="file-icon"><el-icon><Document/></el-icon></span><div>
        <h2>Excel 报告</h2><span v-if="files.length===1" class="filename">{{file}}</span>
        <el-select v-else :model-value="file" aria-label="报告文件" size="small" filterable :teleported="false" @change="selectFile">
          <el-option v-for="name in files" :key="name" :value="name"/>
        </el-select>
      </div></div>
      <div class="reader-actions">
        <el-button v-if="foldable&&!fullscreen" :aria-expanded="opened" @click="opened=!opened">{{opened?'收起报告':'查看报告'}}</el-button>
        <el-button v-if="canExpand&&opened" :icon="FullScreen" :aria-label="fullscreen?'退出全屏':'全屏阅读'" :title="fullscreen?'退出全屏':'全屏阅读'" @click="expand"/>
        <el-button type="primary" :icon="Download" :loading="saving" @click="save">下载 Excel 报告</el-button>
      </div>
    </header>
    <div v-if="opened" class="reader-layout">
      <nav v-if="sheets.length>1" class="sheet-nav" aria-label="工作表目录">
        <div class="nav-heading"><el-icon><List/></el-icon>工作表<span>{{sheetFilter?matchingSheets.length+' / ':''}}{{sheets.length}}</span></div>
        <el-input v-if="sheets.length>5" v-model="sheetFilter" class="sheet-filter" size="small" :prefix-icon="Search" aria-label="搜索工作表" placeholder="搜索工作表" clearable @keydown.enter.prevent="matchingSheets.length&&selectSheet(matchingSheets[0])"/>
        <div ref="sheetList" class="sheet-list"><button v-for="name in matchingSheets" :key="name" type="button" :aria-current="activeSheet===name?'page':undefined" :aria-busy="opening&&sheet===name" :title="reportTitle(name)" @click="selectSheet(name)">
          <el-icon v-if="opening&&sheet===name" class="is-loading"><Loading/></el-icon><el-icon v-else><Grid/></el-icon><span>{{reportTitle(name)}}</span>
        </button>
          <p v-if="!matchingSheets.length" class="sheet-empty" role="status">没有匹配的工作表</p>
        </div>
        <el-select class="mobile-sheets" :model-value="openError?activeSheet:sheet||activeSheet" aria-label="选择工作表" filterable :teleported="false" @change="selectSheet"><el-option v-for="name in sheets" :key="name" :label="reportTitle(name)" :value="name"/></el-select>
      </nav>
      <div class="reader-main" :aria-busy="opening||pending>0">
        <div v-if="openError||error" class="reader-error"><el-alert :title="openError||error" type="error" :closable="false"/><el-button @click="retry">重新加载</el-button></div>
        <div v-if="!preview&&!openError" class="reader-feedback" role="status"><el-icon class="is-loading"><Loading/></el-icon>正在读取工作表…</div>
        <template v-if="preview">
          <div class="sheet-title"><h3>{{reportTitle(preview.sheet)}}</h3>
            <el-select-v2 v-if="chapters.length>1" class="chapter-picker" aria-label="跳至章节" placeholder="跳至章节" filterable
              :model-value="null" :options="chapters" :teleported="false" @change="i=>follow({...preview.outline[i],sheet:preview.sheet})"/>
            <el-select-v2 v-if="options.length" class="workbook-field-picker" filterable :teleported="false" aria-label="在工作表定位字段" placeholder="搜索字段名或中文名称" :model-value="null" :options="options" :loading="locating" @change="findField"/>
            <span v-if="located" role="status">已定位 {{located.col}}{{located.row}}</span>
            <span>{{preview.height.toLocaleString()}} 行 · {{preview.width}} 列</span>
          </div>
          <div v-if="opening" class="sheet-progress" role="status"><el-icon class="is-loading"><Loading/></el-icon>正在读取「{{reportTitle(sheet)}}」…</div>
          <TableFrame v-model="readerHeight" class="sheet-frame" v-slot="{viewportStyle}">
          <article ref="pane" class="sheet-viewport" :style="[viewportStyle,{'--content-height':offsets.at(-1)+'px','--sheet-width':vw+'px'}]" tabindex="0" :aria-label="reportTitle(preview.sheet)+'工作表内容'" @scroll.passive="scroll"
            @wheel.passive="releaseAnchor" @pointerdown="releaseAnchor" @keydown="releaseAnchor">
            <div class="sheet-canvas" :style="{height:offsets.at(-1)+'px',width:wide?columnLeft(preview.width+1)+'px':'100%'}">
            <section v-for="paper in papers" :key="preview.sheet+':'+paper.first" class="sheet-band" :style="{top:offsets[paper.first-1]+'px'}">
              <div v-measure="paper" class="report-paper" :class="{'wide-paper':wide}">
              <p v-if="!paper.blocks.length" class="muted empty-window">当前区域为空</p>
              <template v-for="block in paper.blocks" :key="block.type+block.row">
              <div v-if="block.type==='space'" :data-row="block.row" :style="{height:'calc(var(--table-row-height) * '+block.length+')'}" aria-hidden="true"/>
              <h4 v-else-if="block.type==='heading'" class="report-heading" :style="blockStyle(block)" :data-row="block.row" :data-row-match="selectedRow===block.row||undefined">
                <button v-if="block.cell.link" type="button" class="sheet-link" @click="follow(block.cell.link)">{{reportTitle(block.cell.text)}}</button>
                <template v-else>{{reportTitle(block.cell.text)}}</template>
              </h4>
              <p v-else-if="block.type==='paragraph'" class="report-paragraph" :style="blockStyle(block)" :data-row="block.row" :data-row-match="selectedRow===block.row||undefined">
                <button v-if="block.cell.link" type="button" class="sheet-link" @click="follow(block.cell.link)">{{reportTitle(block.cell.text)}}</button>
                <template v-else>{{reportTitle(block.cell.text)}}</template>
              </p>
              <div v-else-if="block.type==='pictures'" class="report-figures" :style="blockStyle(block)" :data-row="block.row" :data-row-match="selectedRow===block.row||undefined">
                <ReportImage v-for="p in block.pictures" :key="p.index+'-'+p.col+'-'+p.row" lazy :tree="file==='tree_report.xlsx'" :images="sheetImages" :index="p.index"/>
              </div>
              <div v-else v-table-width class="report-tables" :class="{parallel:block.tables}">
              <div v-for="part in (block.tables || [block])" :key="part.left" class="report-table-scroll" :style="tableStyle(part,block)" tabindex="0" role="region" :aria-label="reportTitle(preview.sheet)+'表格'">
                <table :class="{'grouped-table':part.grouped}">
                  <!-- 常规表由浏览器按最终显示的字段名和表达式排版。虚拟列窗口与滚动定位共用列宽。 -->
                  <colgroup v-if="wide">
                    <col v-for="i in part.columnCount" :key="i" :style="{width:columnLeft(part.left+i)-columnLeft(part.left+i-1)+'px'}"/>
                  </colgroup>
                  <component v-for="section in part.sections" :key="section.tag" :is="section.tag">
                    <tr v-for="r in section.rows" :key="r.row" :data-row="r.row" :data-row-match="selectedRow===r.row||undefined" :class="{'report-table-header':r.header,'grouped-header':r.groupedHeader}">
                      <component :is="r.header?'th':'td'" v-for="c in r.cells" :key="c.col" :scope="r.header?(c.colspan>1?'colgroup':'col'):undefined"
                        :rowspan="c.rowspan" :colspan="c.colspan" :data-col="c.col" :style="cellStyle(c)" :class="{'number-cell':c.numeric,emphasis:c.bold,'group-label':c.groupLabel}" :title="cellLabel(c,r)" :data-field-match="located?.row===r.row&&located.column===c.col||undefined">
                        <button v-if="c.link" type="button" class="sheet-link" @click="follow(c.link)">{{cellLabel(c,r)}}</button>
                        <template v-else>{{cellLabel(c,r)}}</template>
                      </component>
                    </tr>
                  </component>
                </table>
              </div>
              </div>
              </template>
              </div>
            </section>
            </div>
          </article>
          <div ref="edgeBar" class="sheet-edge-scroll" hidden tabindex="0" role="region" aria-label="横向滚动工作表" @scroll.passive="scrollEdge"><div/></div>
          </TableFrame>
          <footer class="reader-paging">
            <div class="page-info">
              <span>行 {{(readerPage-1)*rowsPerPage+1}}–{{Math.min(preview.height,readerPage*rowsPerPage)}} / {{preview.height}}</span>
              <div v-if="preview.height>ROWS" class="row-jump">
                <el-input v-model.trim="rowInput" aria-label="跳至工作表行号" inputmode="numeric" size="small" placeholder="行号" @keydown.enter.prevent="jumpToRow"/>
                <el-button size="small" :disabled="!rowInput" @click="jumpToRow">跳转</el-button>
              </div>
            </div>
            <span v-if="pending" role="status" class="load-state">正在读取…</span>
            <el-pagination v-if="preview.height>ROWS" :current-page="readerPage" v-model:page-size="rowsPerPage" :page-sizes="rowPageSizes"
              :total="preview.height" :pager-count="5" size="small" :teleported="false"
              layout="sizes,prev,pager,next" aria-label="工作表行分页" @update:current-page="goToReaderPage"/>
          </footer>
        </template>
      </div>
    </div>
  </section>
</template>
<style scoped src="./workbook-report.css"></style>
