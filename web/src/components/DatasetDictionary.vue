<script setup>
import {ref,computed,watch,reactive,nextTick,markRaw} from 'vue'
import {ElMessage} from 'element-plus'
import {windowMessageBox} from '../window-message-box'
import {api,apiBlob,downloadBlob} from '../api'
import DatasetImport from './DatasetImport.vue'
import CodeEditor from './CodeEditor.vue'
import {Notebook,Search,DocumentCopy,Download,UploadFilled,EditPen,Coin,Document,RefreshLeft,ArrowLeft,Tickets,ArrowRight,View,FolderOpened,Delete} from '@element-plus/icons-vue'
import TableFrame from './TableFrame.vue'
import {defined,changed,labels,dictionaryExport,samples,contentKeys,checkMapping,mappingState,dictionaryRows,dictionaryEntries} from '../data-dictionary'

const props=defineProps({dataset:{type:Object,required:true}})
const emit=defineEmits(['saved','close'])
const original=dictionaryRows(props.dataset)
const draft=ref(original.map((row,i)=>({...row,i})))
const tab=ref(original.some(defined)?'edit':'file')
const query=ref(''), filter=ref('全部字段'), page=ref(1), pageSize=ref(10)
const used=computed(()=>draft.value.filter(defined).length)
const dirty=row=>changed(row,original[row.i])
const modified=computed(()=>draft.value.filter(dirty))
const missing=row=>!defined(row)&&!!(row.unit.trim()||row.description.trim())
const errors=computed(()=>draft.value.filter(missing))
const searchMatch=(row,q)=>[row.field,...contentKeys.map(k=>row[k])].some(val=>val.toLowerCase().includes(q.toLowerCase().trim()))
const filters=computed(()=>[ ['全部字段',draft.value.length],['待补充',draft.value.length-used.value],['已填写',used.value],['已修改',modified.value.length] ])
const scope=ref(null)
function resetScope(){
  const fn={'待补充':r=>!defined(r),'已填写':defined,'已修改':dirty,'全部字段':()=>true}[filter.value]
  scope.value=filter.value==='全部字段'&&!query.value?null:new Set(draft.value.filter(r=>fn(r)&&searchMatch(r,query.value)).map(r=>r.i))
  page.value=1
}
watch([filter,query],resetScope)
watch(pageSize,()=>page.value=1)
const result=computed(()=>scope.value?draft.value.filter(r=>scope.value.has(r.i)):draft.value)
const pageOf=rows=>rows.slice((page.value-1)*pageSize.value,page.value*pageSize.value)
const status=row=>missing(row)?'缺名称':dirty(row)?defined(row)?'已修改':'待清除':defined(row)?'已填写':'待补充'
function revert(row){Object.assign(row,original[row.i])}
const fileInput=ref(),drag=ref(false),encoding=ref('utf-8-sig'),error=ref(''),file=ref(null)
const database=ref(),databaseOpened=ref(false),working=ref(false),saving=ref(false)
const exporting=ref('')
const busy=computed(()=>working.value||saving.value||!!exporting.value||!!database.value?.busy)
const maxBytes=5*1024*1024
const isPaste=ref(false),pasted=ref(''),issueOnly=ref(false)
const states=reactive({db:null,file:null,paste:null,json:null})
function prepareMapping(table,filename){
  // 导入行只读，用户的匹配与跳过操作单独保存。
  return mappingState({...table,rows:markRaw(table.rows)},filename)
}
const literal=ref(''),literalName=ref(''),literalInput=ref(),literalEditor=ref(),exampleMode=ref('JSON')
const exampleCode=computed(()=>exampleMode.value==='JSON'
  ? `{
  "province": "户籍省份",
  "MOB3": {
    "name": "前三期最大逾期天数",
    "description": "前 3 期历史最大逾期",
    "unit": "天"
  }
}`
  : `{
  '放款银行': '资金方',
  'CURRENT_DPD': {
    '中文名称': '当前逾期天数',
    '业务说明': '观察日的逾期天数',
    '单位': '天',
  },
}`)
function setLiteral(value,name=''){
  literal.value=value;literalName.value=name;error.value=''
}
async function replaceLiteral(value,name=''){
  if(literal.value.trim()&&literal.value!==value){
    try{await windowMessageBox.confirm('当前输入内容会被替换。','替换字典内容？',{confirmButtonText:'替换',cancelButtonText:'取消'})}catch{return false}
  }
  setLiteral(value,name)
  nextTick(()=>literalEditor.value?.focus())
  return true
}
async function parseText(text,format){
  error.value=''
  working.value=true
  try{
    const result=await api('/datasets/dictionary/parse',{method:'POST',body:JSON.stringify({text,format})})
    if(format==='paste')states.paste=prepareMapping(result,'粘贴的表格')
    else states.json=prepareMapping(result,literalName.value||'JSON / Dict · 直接输入')
  }catch(e){error.value=e.message}
  finally{working.value=false}
}
function parseInput(){
  if(!busy.value&&literal.value.trim())return parseText(literal.value,'literal')
}
const literalFile=name=>/\.(json|dict|txt)$/i.test(name)
async function uploadLiteral(f){
  if(!f||busy.value)return
  working.value=true;error.value=''
  try{
    if(!literalFile(f.name))throw Error('请选择 .json、.dict 或 .txt 文件。')
    if(f.size>maxBytes)throw Error('文件不能超过 5 MB。')
    const value=new TextDecoder('utf-8',{fatal:true}).decode(await f.arrayBuffer())
    if(!value.trim())throw Error('文件为空，请选择包含字段映射的文件。')
    if(await replaceLiteral(value,f.name)){
      exampleMode.value=/\.dict$/i.test(f.name)?'Python dict':'JSON'
      goTab('json')
      await nextTick()
      await parseText(value,'literal')
    }
  }catch(e){error.value=e instanceof TypeError?'请使用 UTF-8 编码保存字典文件。':e.message}
  finally{working.value=false;if(literalInput.value)literalInput.value.value='';if(fileInput.value)fileInput.value.value=''}
}
const source=computed(()=>isPaste.value?'paste':tab.value)
const state=computed(()=>states[source.value])
const checking=computed(()=>state.value?checkMapping(state.value,draft.value):{rows:[]})
const applicable=computed(()=>checking.value.rows.filter(row=>row.ready))
const issues=computed(()=>checking.value.rows.filter(row=>row.issue))
const skipped=computed(()=>checking.value.rows.length-issues.value.length-applicable.value.length)
const preview=computed(()=>issueOnly.value?issues.value:checking.value.rows)
const edit=computed(()=>source.value==='edit')
const viewport=ref(null)
const narrow=ref(false)
watch(viewport,(node,old,cleanup)=>{
  if(!node)return
  const observer=new ResizeObserver(([entry])=>{narrow.value=entry.contentRect.width<690})
  observer.observe(node)
  cleanup(()=>observer.disconnect())
})
function startTop(){page.value=1;error.value='';issueOnly.value=false;nextTick(()=>viewport.value?.closest('.el-dialog__body')?.scrollTo(0,0))}
watch([source,state],startTop)
watch(issueOnly,()=>page.value=1)
watch(()=>issues.value.length,v=>{if(!v)issueOnly.value=false})
function goTab(t){
  if(t==='db')databaseOpened.value=true
  tab.value=t
  isPaste.value=false
}
function showExample(){
  states[source.value]=mappingState({headers:labels,rows:samples},'字典格式示例')
}
async function read(f,sheet){
  if(!f||busy.value)return
  if(literalFile(f.name))return uploadLiteral(f)
  working.value=true;error.value=''
  try{
    if(f.size>maxBytes)throw Error('文件不能超过 5 MB。')
    const body=new FormData()
    body.append('file',f)
    body.append('sheet',sheet||'')
    body.append('encoding',encoding.value)
    const result=await api('/datasets/dictionary/file',{method:'POST',body})
    file.value=f
    states.file=prepareMapping(result,f.name)
  }catch(e){error.value=e.message}
  finally{working.value=false;if(fileInput.value)fileInput.value.value=''}
}
function back(){if(state.value)states[source.value]=null;else if(isPaste.value)isPaste.value=false;else goTab('edit');error.value=''}
function skip(i){
  const list=state.value.skip
  if(list.includes(i))list.splice(list.indexOf(i),1)
  else list.push(i)
}
function apply(){
  const amount=applicable.value.length
  for(const r of applicable.value)Object.assign(r.old,r.patch)
  if(isPaste.value)pasted.value=''
  if(tab.value==='json')setLiteral('')
  states[source.value]=null
  query.value='';filter.value='已修改';resetScope();goTab('edit')
  ElMessage.success('已将 '+amount+' 个字段写入映射表，请核对后保存。')
}
async function close(){
  if(busy.value)return
  if(modified.value.length||Object.values(states).some(Boolean)||pasted.value.trim()||literal.value.trim()){
    try{await windowMessageBox.confirm('关闭后会丢弃本次修改和待导入的内容。','放弃本次编辑？',{type:'warning',confirmButtonText:'放弃修改',cancelButtonText:'继续编辑'})}catch{return}
  }
  emit('close')
}
async function exportExcel(template=false){
  if(busy.value)return
  const {id,name,revision=1}=props.dataset
  exporting.value=template?'字典模板':'数据字典'
  try{
    const body=JSON.stringify(dictionaryExport(draft.value,revision,template))
    const blob=await apiBlob(`/datasets/${id}/dictionary/export`,{method:'POST',body})
    downloadBlob(blob,`${name}-${exporting.value}.xlsx`)
  }catch(e){ElMessage.error(e.message)}
  finally{exporting.value=''}
}
async function save(){
  if(busy.value||!modified.value.length||errors.value.length)return
  saving.value=true
  error.value=''
  try{
    const {id,revision=1,dictionary_revision=0}=props.dataset
    const payload={expected_revision:revision,expected_dictionary_revision:dictionary_revision,entries:dictionaryEntries(draft.value)}
    const changes=await api(`/datasets/${id}/dictionary`,{method:'PUT',body:JSON.stringify(payload)})
    emit('saved',changes)
  }catch(e){error.value=e.message}
  finally{saving.value=false}
}
function tone(s){
  return {'新增':'good','已填写':'good','已修改':'highlight','更新':'highlight','待补充':'muted','待清除':'warn','重复':'warn','内容过长':'warn','未匹配':'warn','缺名称':'warn'}[s]||'muted'
}
const columnOptions=computed(()=>draft.value.map(c=>({label:c.name.trim()&&c.field!==c.name.trim()?c.field+'（'+c.name.trim()+'）':c.field,value:c.field})))
const dialogVisible=ref(true)
const inputProps=[['name','填写中文名称',166],['description','补充业务说明',274],['unit','选填',145]]
const activeTitle=computed(()=>tab.value==='db'?'查询结果':'来源数据')
</script>
<template>
  <el-dialog v-model="dialogVisible" class="workspace-dialog dict-dialog" width="min(1056px, 96vw)" align-center :close-on-click-modal="false" :before-close="close" :show-close="!busy" :close-on-press-escape="!busy" aria-label="数据字典" destroy-on-close>
    <template #header="{titleId,titleClass}">
      <div class="dict-header">
        <h2 :id="titleId" :class="titleClass"><el-icon><Notebook/></el-icon>数据字典</h2>
        <span class="dict-context">{{dataset.name}}</span><el-tag size="small" effect="plain">版本 {{dataset.revision}}</el-tag>
      </div>
    </template>
    <div ref="viewport" class="dict-content" :inert="saving">
      <div class="dict-nav">
        <el-tabs :model-value="tab" @update:model-value="goTab" class="dict-tabs">
          <el-tab-pane v-for="[key,title,icon] in [['edit','编辑映射表',EditPen],['file','离线文件',Document],['db','数据库查询',Coin],['json','JSON / Dict',Tickets]]" :name="key" :key="key" :disabled="busy">
            <template #label><el-icon><component :is="icon"/></el-icon>{{title}}</template>
          </el-tab-pane>
        </el-tabs>
        <div class="dict-coverage"><span>已填写 <b>{{used}}</b> / {{draft.length}} 个字段</span><span class="dict-track"><i :style="{width:100*used/draft.length+'%'}"/></span></div>
      </div>
      <el-alert v-if="error&&tab!=='json'" type="error" :title="error" show-icon :closable="false"/>
      <template v-if="edit">
        <div class="dict-toolbar">
          <el-input class="dict-search" v-model="query" :placeholder="narrow?'搜索字段或说明':'搜索字段名、中文名称或说明'" :prefix-icon="Search" aria-label="搜索字段" clearable/>
          <el-select class="dict-filter" v-model="filter" aria-label="筛选填写状态" @visible-change="v=>{if(v)resetScope()}">
            <el-option v-for="[label,count] in filters" :key="label" :value="label" :label="narrow?label+' '+count:label+'（'+count+'）'"/>
          </el-select>
          <div class="dict-actions"><el-button :icon="DocumentCopy" :disabled="busy" @click="isPaste=true">批量粘贴</el-button>
          <el-button :icon="Download" title="导出全部字段及当前编辑内容为 Excel 工作簿" :loading="exporting==='数据字典'" :disabled="busy" @click="exportExcel()">导出字典</el-button></div>
        </div>
        <div v-if="narrow" class="dict-narrow" :key="page+'-'+filter+'-'+query">
          <div v-if="!result.length" class="muted">没有匹配的字段，请调整筛选条件。</div>
          <div v-for="row in pageOf(result)" :key="row.field" class="dict-stacked">
            <div class="dict-record"><b>{{row.field}}</b><span class="muted">{{row.type}}</span>
              <span :class="['dict-mark',tone(status(row))]">{{status(row)}}</span>
              <el-button v-if="dirty(row)" link type="primary" @click="revert(row)" :aria-label="'撤销 '+row.field+' 的修改'">撤销</el-button>
            </div>
            <label v-for="([key,placeholder],idx) in inputProps" :key="key"><span>{{labels[idx+1]}}</span>
              <input class="dict-cell" :class="{invalid:key==='name'&&missing(row)}" v-model="row[key]" :placeholder="placeholder" :aria-label="row.field+' 的'+labels[idx+1]" :maxlength="key==='name'?120:500"/>
            </label>
          </div>
        </div>
        <TableFrame v-else class="dict-body-table" fill v-slot="{tableSize}">
          <el-table v-bind="tableSize" :data="pageOf(result)" stripe row-key="field" empty-text="没有匹配的字段，请调整筛选条件">
            <el-table-column label="字段名" min-width="142" fixed="left" show-overflow-tooltip><template #default="{row}"><span class="dict-field">{{row.field}}</span></template></el-table-column>
            <el-table-column label="类型" width="78"><template #default="{row}"><span class="muted">{{row.type}}</span></template></el-table-column>
            <el-table-column v-for="([key,placeholder,width],idx) in inputProps" :label="labels[idx+1]" :min-width="width" :key="key">
              <template #default="{row}">
                <input class="dict-cell" :title="row[key]" :class="{invalid:key==='name'&&missing(row)}" :aria-label="row.field+' 的'+labels[idx+1]" :placeholder="placeholder" v-model="row[key]" :maxlength="key==='name'?120:500"/>
              </template>
            </el-table-column>
            <el-table-column label="状态" width="106"><template #default="{row}"><div class="dict-state"><span :class="['dict-mark',tone(status(row))]">{{status(row)}}</span><el-button v-if="dirty(row)" :icon="RefreshLeft" link type="primary" @click="revert(row)" title="撤销此行修改" :aria-label="'撤销 '+row.field+' 的修改'"/></div></template></el-table-column>
          </el-table>
        </TableFrame>
      </template>
      <template v-else-if="state">
        <div class="dict-origin">
          <el-icon><Coin v-if="tab==='db'"/><Document v-else/></el-icon><strong>{{state.file}}</strong><span class="muted">{{state.rows.length}} 行 · {{state.headers.length}} 列</span>
          <el-select v-if="state.sheets" :model-value="state.sheet" aria-label="工作表" @change="read(file,$event)" size="small" :disabled="busy"><el-option v-for="s in state.sheets" :key="s" :value="s" :label="s"/></el-select>
          <el-button link type="primary" :disabled="busy" @click="back">{{source==='db'?'修改查询':source==='json'?'修改内容':isPaste?'重新粘贴':'更换文件'}}</el-button>
        </div>
        <div v-if="!state.fixedColumns&&!state.error" class="dict-mappers">
          <label v-for="(label,i) in labels" :key="i"><span>{{label}}<em v-if="i<2"> *</em></span>
            <el-select v-model="state.columns[i]" :aria-label="label+'对应列'" :placeholder="'选择'+activeTitle+'列'" @change="()=>{state.overrides={};state.skip=[];page=1}">
              <el-option :value="-1" :label="i<2?'请选择来源列':'不导入'"/>
              <el-option v-for="(key,j) in state.headers" :key="j" :label="key" :value="j"/>
            </el-select>
          </label>
        </div>
        <el-alert v-if="checking.error" type="warning" :closable="false" :title="checking.error" show-icon/>
        <template v-else>
          <div class="dict-summary">
            <strong>匹配预览</strong>
            <span class="good">可写入 {{applicable.length}}</span><span class="muted">跳过 {{skipped}}</span>
            <button type="button" class="dict-issues" :aria-pressed="issueOnly" :disabled="!issues.length" @click="issueOnly=!issueOnly">{{issueOnly?'显示全部 '+checking.rows.length:'查看异常 '+issues.length}}</button>
            <el-radio-group v-model="state.replace" size="small" aria-label="已有字典处理方式"><el-radio-button :value="false">仅补空缺</el-radio-button><el-radio-button :value="true">更新已有</el-radio-button></el-radio-group>
          </div>
          <div v-if="narrow" class="dict-narrow" :key="page+'-'+issueOnly">
            <div v-for="row in pageOf(preview)" :key="row.i" class="dict-stacked">
              <div class="dict-record"><b>{{row.field||'（空）'}}</b>
                <span :class="['dict-mark',tone(row.status)]">{{row.status}}</span>
                <el-button link type="primary" @click="skip(row.i)">{{row.status==='已跳过'?'恢复':'跳过'}}</el-button>
              </div>
              <label><span>数据集字段</span>
                <el-select-v2 size="small" filterable :aria-label="row.field+' 对应数据集字段'" :model-value="row.target||undefined" placeholder="选择字段" :options="columnOptions" :disabled="state.skip.includes(row.i)" @change="v=>state.overrides[row.i]=v"/>
              </label>
              <p>{{row.name||'未填中文名称'}}{{row.unit?' · '+row.unit:''}}<small v-if="row.old?.name&&row.name!==row.old.name" class="muted">（原值 {{row.old.name}}）</small></p>
              <p v-if="row.description" class="muted">{{row.description}}</p>
            </div>
          </div>
          <TableFrame v-else class="dict-body-table dict-preview-grid" fill v-slot="{tableSize}">
            <el-table v-bind="tableSize" :data="pageOf(preview)" stripe row-key="i">
              <el-table-column label="来源字段" min-width="119" show-overflow-tooltip><template #default="{row}">{{row.field||'（空）'}}</template></el-table-column>
              <el-table-column label="数据集字段" min-width="166"><template #default="{row}">
                <el-select-v2 size="small" filterable :aria-label="row.field+' 对应数据集字段'" :model-value="row.target||undefined" placeholder="选择字段" :options="columnOptions" :disabled="state.skip.includes(row.i)" @change="v=>state.overrides[row.i]=v"/>
              </template></el-table-column>
              <el-table-column label="中文名称" min-width="144" show-overflow-tooltip><template #default="{row}">{{row.name||'—'}}<small class="muted original" v-if="row.old?.name&&row.old.name!==row.name">原值 {{row.old.name}}</small></template></el-table-column>
              <el-table-column prop="description" label="业务说明" min-width="180" show-overflow-tooltip/>
              <el-table-column prop="unit" label="单位 / 取值" min-width="110" show-overflow-tooltip/>
              <el-table-column label="处理结果" width="97"><template #default="{row}"><span :class="['dict-mark',tone(row.status)]">{{row.status}}</span></template></el-table-column>
              <el-table-column label="操作" width="60"><template #default="{row}"><el-button link type="primary" @click="skip(row.i)">{{row.status==='已跳过'?'恢复':'跳过'}}</el-button></template></el-table-column>
            </el-table>
          </TableFrame>
        </template>
      </template>
      <template v-else-if="tab==='json'">
        <div class="literal-layout">
          <section class="literal-main">
            <div class="dict-line">
              <el-radio-group v-model="exampleMode" size="small" aria-label="字典代码语言" :disabled="busy"><el-radio-button value="JSON">JSON</el-radio-button><el-radio-button value="Python dict">Python dict</el-radio-button></el-radio-group>
              <div class="dict-actions">
                <input ref="literalInput" hidden type="file" accept=".json,.dict,.txt" @change="uploadLiteral($event.target.files[0])"/>
                <el-button link :icon="Delete" :disabled="!literal||busy" @click="setLiteral('')">清空</el-button>
                <el-button type="primary" link :icon="FolderOpened" :loading="busy" @click="literalInput.click()">选择文件</el-button>
              </div>
            </div>
            <el-alert v-if="error" type="error" :title="error" show-icon :closable="false"/>
            <div class="literal-editor" @keydown.ctrl.enter.prevent="parseInput" @keydown.meta.enter.prevent="parseInput" :class="{'is-dragging':drag,'has-error':!!error}" @dragover.prevent="drag=true" @dragleave="drag=false" @drop.prevent="drag=false;uploadLiteral($event.dataTransfer.files[0])">
              <CodeEditor ref="literalEditor" :key="exampleMode" :model-value="literal" :language="exampleMode==='JSON'?'json':'python'" label="JSON 或 Python 字典内容" placeholder="粘贴 JSON 或 Python 字典，或拖入文件" fill resize="none" :disabled="busy" @update:model-value="setLiteral($event)"/>
              <div class="literal-info"><span>{{literalName||'支持 .json、.dict、.txt · UTF-8 · 最大 5 MB'}}</span><span>{{literal.length.toLocaleString()}} 字符</span></div>
            </div>
          </section>
          <aside class="literal-samples">
            <div class="dict-line"><strong>格式示例</strong>
              <el-button link type="primary" :icon="DocumentCopy" :disabled="busy" @click="replaceLiteral(exampleCode)">填入示例</el-button>
            </div>
            <div class="literal-box">
              <pre>{{exampleCode}}</pre>
            </div>
            <div class="literal-tips">
              <strong>字段对应规则</strong>
              <p>用数据集字段名作键，值可以直接填写中文名称，也可以写成包含以下信息的对象。</p>
              <dl><dt>中文名称</dt><dd>name 或 label</dd><dt>业务说明</dt><dd>description 或 desc</dd><dt>单位 / 取值</dt><dd>unit 或 values</dd></dl>
              <p>也可以粘贴多条记录组成的列表，在预览中选择对应列。</p>
            </div>
          </aside>
        </div>
      </template>
      <template v-else-if="tab==='file'||isPaste">
        <div class="dict-line">
          <strong>{{isPaste?'从 Excel 粘贴':'上传字典文件'}}</strong>
          <label v-if="!isPaste" class="dict-encoding">CSV 编码 <el-select size="small" v-model="encoding" aria-label="CSV 编码"><el-option label="UTF-8" value="utf-8-sig"/><el-option label="GBK / GB18030" value="gb18030"/></el-select></label>
          <el-button v-else link type="primary" :icon="ArrowLeft" :disabled="busy" @click="back">返回映射表</el-button>
        </div>
        <el-input v-if="isPaste" v-model="pasted" :disabled="busy" type="textarea" class="dict-paste" :rows="6" placeholder="从 Excel 复制表格并粘贴到这里，可包含表头。无表头时请按下方示例顺序排列。" aria-label="粘贴字段映射"/>
        <template v-else>
          <input ref="fileInput" type="file" accept=".xlsx,.csv,.json,.dict,.txt" hidden @change="read($event.target.files[0])"/>
          <button class="upload-zone dict-drop" type="button" :class="{'is-dragging':drag}" :disabled="busy" @dragover.prevent="drag=true" @dragleave="drag=false" @drop.prevent="drag=false;read($event.dataTransfer.files[0])" @click="fileInput.click()">
            <el-icon><UploadFilled/></el-icon><strong>{{working?'正在读取文件…':'点击选择文件，或将文件拖到此处'}}</strong>
            <span>支持 CSV、XLSX、JSON、Dict、TXT，单个文件不超过 5 MB</span>
          </button>
        </template>
        <div class="dict-line example-line"><strong>字典格式示例</strong>
          <div class="dict-actions">
            <el-button type="primary" link :icon="View" :disabled="busy" @click="showExample">试用示例数据</el-button>
            <el-button type="primary" link :icon="Download" title="下载预填原始字段名的 Excel 模板" :loading="exporting==='字典模板'" :disabled="busy" @click="exportExcel(true)">下载字段模板</el-button>
          </div>
        </div>
        <p class="muted dict-help">每行描述一个字段。字段名和中文名称必填，导入时可以调整列的对应关系。</p>
        <TableFrame v-slot="{tableSize}"><el-table v-bind="tableSize" :data="samples.slice(0,3)" stripe><el-table-column v-for="(label,i) in labels" :key="label" :label="label" :min-width="[128,135,230,142][i]"><template #default="{row}">{{row[i]}}</template></el-table-column></el-table></TableFrame>
      </template>
      <DatasetImport v-if="databaseOpened" ref="database" v-show="source==='db'&&!state" embedded dictionary locked-source="database" @preview="states.db=prepareMapping($event,'数据库查询结果')"/>
      <el-pagination v-if="edit||state&&!checking.error" v-model:current-page="page" v-model:page-size="pageSize" :total="edit?result.length:preview.length" :page-sizes="[10,20,50,100]" :pager-count="5" layout="total,sizes,prev,pager,next" size="small"/>
    </div>
    <template #footer>
      <div class="dict-bottom">
        <span v-if="edit" class="muted" role="status"><template v-if="errors.length">请为 {{errors.length}} 个字段补充中文名称。</template><template v-else-if="modified.length">已修改 {{modified.length}} 个字段，保存到当前数据集。</template><template v-else>点击表格直接编辑。保留原始字段名和数据。</template></span>
        <span v-else-if="state" class="muted" role="status">{{!applicable.length&&checking.rows.some(row=>row.status==='保留原值')?'已有字典的字段已保留。选择「更新已有」可比较并修改。':issues.length?'异常行不会写入。名称最多 120 字，说明和取值各 500 字。':'空白内容不会覆盖已有说明。'}}{{narrow?'':'写入后仍可编辑。'}}</span>
        <span v-else-if="tab==='json'" class="muted">仅解析字典数据，不执行代码。按 Ctrl + Enter 预览。</span>
        <span v-else class="muted">{{source==='db'?'查询结果仅用于匹配当前数据集。':'仅预览字段映射，不改变原始数据。'}}</span>
        <div class="dict-actions">
          <el-button :disabled="busy" @click="state?back():isPaste?back():close()">{{state||isPaste?'上一步':'取消'}}</el-button>
          <el-button v-if="edit" type="primary" :disabled="busy||!modified.length||!!errors.length" :loading="saving" @click="save">保存字典</el-button>
          <el-button v-else-if="state" type="primary" :disabled="busy||!applicable.length" @click="apply">写入映射表（{{applicable.length}}）</el-button>
          <el-button v-else-if="isPaste" type="primary" :disabled="!pasted.trim()" :loading="working" @click="parseText(pasted,'paste')">预览匹配</el-button>
          <el-button v-else-if="tab==='json'" type="primary" :disabled="!literal.trim()||busy" :loading="working" @click="parseInput">生成字典并预览<el-icon class="el-icon--right"><ArrowRight/></el-icon></el-button>
          <el-button v-else-if="tab==='file'" type="primary" :icon="FolderOpened" :loading="working" :disabled="busy" @click="fileInput.click()">选择文件</el-button>
          <el-button v-else type="primary" :disabled="!database?.canSubmit||busy" :loading="database?.importing" @click="database.submit()">预览查询结果<el-icon class="el-icon--right"><ArrowRight/></el-icon></el-button>
        </div>
      </div>
    </template>
    <WindowResizeHandle/>
  </el-dialog>
</template>


<style src="./dataset-dictionary.css"></style>

