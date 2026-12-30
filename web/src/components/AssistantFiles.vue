<script setup>
import {computed,ref,shallowRef} from 'vue'
import {ElMessage} from 'element-plus'
import {ArrowDown,ArrowLeft,ArrowRight,Delete,Document,DocumentAdd,Edit,Folder,FolderAdd,FolderOpened,
  Refresh,Search,Upload,Download} from '@element-plus/icons-vue'
import {api,apiBlob,downloadBlob} from '../api'
import {useWorkspaceFiles} from '../assistant-workspace-files'
import {windowMessageBox} from '../window-message-box'
import ImageThumbnail from './ImageThumbnail.vue'

const visible=ref(false),busy=ref(false),current=shallowRef(null)
const editing=ref(false),draft=ref(''),pick=shallowRef(null)
const base='/assistant/files'
const url=(path,sheet)=>'?'+new URLSearchParams(sheet?{path,sheet}:{path})
const read=(path,sheet)=>api(base+url(path,sheet))
const {folder,filter,view,items,showFolder,setView,toggle,updateEntry}=useWorkspaceFiles(read)
const modes=[
  ['list','列表','M4 5h1m4 0h11M4 12h1m4 0h11M4 19h1m4 0h11'],
  ['icons','图标','M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z'],
  ['tree','层级目录','M4 4h6v5H4zM14 8h6v4h-6zM14 16h6v4h-6zM7 9v9h7M7 10h7'],
]
const filterLabel=computed(()=>view.value==='tree'?'筛选已展开项':'筛选当前目录')
const parts=computed(()=>folder.value?.path.split('/').filter(Boolean)||[])
const join=name=>[folder.value?.path,name].filter(Boolean).join('/')
const formatSize=n=>n<1024?n+' B':n<1048576?(n/1024).toFixed(1)+' KiB':(n/1048576).toFixed(1)+' MiB'
const modified=row=>new Date(row.modified).toLocaleString()
const uploader=ref(null)
function reset(){
  draft.value=''
  editing.value=false
  current.value=null
}
async function execute(action){
  if(busy.value)return
  busy.value=true
  try{await action()}
  catch(error){if(error instanceof Error)ElMessage.error(error.message)}
  finally{busy.value=false}
}
async function discard(){
  if(editing.value&&draft.value!==current.value.text){
    await windowMessageBox.confirm('离开后将丢弃尚未保存的修改。','放弃修改？',{confirmButtonText:'放弃修改',cancelButtonText:'继续编辑'})
  }
}
async function load(path='',sheet=''){
  const row=await read(path,sheet)
  reset()
  if(row.kind==='folder'){
    showFolder(row)
  }else{
    current.value=row
    if(row.kind==='text')draft.value=row.text
  }
}
function visit(path){
  return execute(async()=>{await discard();await load(path)})
}
function open(callback){
  if(visible.value||busy.value){callback?.('');return}
  pick.value=callback
  showFolder(null)
  reset()
  visible.value=true
  visit('')
}
defineExpose({open})
function finish(directory=''){
  execute(async()=>{
    await discard()
    const respond=pick.value
    pick.value=null
    visible.value=false
    showFolder(null)
    reset()
    respond?.(directory)
  })
}
const change=body=>api(base,{method:'POST',body:JSON.stringify(body)})
function create(action){
  execute(async()=>{
    await discard()
    const {value}=await windowMessageBox.prompt('名称','新建'+(action==='mkdir'?'文件夹':'文件'),{inputPattern:/^[^/\\]+$/,inputErrorMessage:'请填写名称，不要包含路径',confirmButtonText:'创建',cancelButtonText:'取消'})
    const row=await change({action,path:join(value)})
    await load(folder.value.path)
    if(!row.folder){await load(row.path);editing.value=true}
  })
}
function move(row){
  execute(async()=>{
    await discard()
    const {value}=await windowMessageBox.prompt('输入相对工作区的路径，可移动到已有文件夹。','重命名或移动',{inputValue:row.path,confirmButtonText:'确定',cancelButtonText:'取消'})
    if(value===row.path)return
    await change({action:'move',path:row.path,version:row.version,target:value})
    await load(folder.value.path)
  })
}
function remove(row){
  execute(async()=>{
    await discard()
    await windowMessageBox.confirm('确定删除「'+row.name+'」？此操作无法撤销。','删除'+(row.folder?'文件夹':'文件'),{confirmButtonText:'删除',cancelButtonText:'取消',type:'warning'})
    await change({action:'delete',path:row.path,version:row.version})
    await load(folder.value.path)
  })
}
function save(){
  execute(async()=>{
    const row=current.value
    const saved=await change({action:'save',path:row.path,version:row.version,text:draft.value})
    current.value={...row,...saved,text:draft.value}
    updateEntry(saved)
    editing.value=false
    ElMessage.success('文件已保存')
  })
}
function upload(event){
  const files=Array.from(event.target.files)
  event.target.value=''
  if(!files.length)return
  execute(async()=>{
    await discard()
    const path=folder.value.path
    try{
      for(const file of files){
        const body=new FormData()
        body.append('path',path)
        body.append('file',file)
        await api(base+'/upload',{method:'POST',body})
      }
      ElMessage.success('已上传 '+files.length+' 个文件')
    }finally{await load(path)}
  })
}
function download(){
  execute(async()=>{
    const row=current.value
    downloadBlob(await apiBlob(base+'/download'+url(row.path)),row.name)
  })
}
</script>

<template>
  <el-dialog v-model="visible" :title="pick?'选择工作区文件夹':'工作区文件'" width="min(1120px,96vw)" class="workspace-dialog assistant-file-window"
    append-to-body align-center destroy-on-close :close-on-click-modal="false" :before-close="()=>finish()">
    <div class="file-browser" v-loading="busy">
      <header class="file-toolbar">
        <el-button :icon="ArrowLeft" text :disabled="!parts.length" aria-label="上级目录" @click="visit(parts.slice(0,-1).join('/'))"/>
        <nav aria-label="工作区路径" :title="folder?.directory">
          <button @click="visit('')">hscredit-ai-workspace</button>
          <template v-for="(part,i) in parts" :key="i"><span>/</span><button @click="visit(parts.slice(0,i+1).join('/'))">{{part}}</button></template>
        </nav>
        <el-button :icon="Refresh" text aria-label="刷新文件" @click="visit(folder?.path)"/>
        <el-button :icon="FolderAdd" :disabled="!folder" @click="create('mkdir')">新建文件夹</el-button>
        <el-button :icon="DocumentAdd" :disabled="!folder" @click="create('create')">新建文件</el-button>
        <el-button :icon="Upload" type="primary" :disabled="!folder" @click="uploader.click()">上传</el-button>
        <input type="file" hidden multiple ref="uploader" @change="upload"/>
      </header>
      <div class="file-body">
        <aside>
          <div class="file-tools">
            <el-input v-model="filter" :prefix-icon="Search" clearable :placeholder="filterLabel" :aria-label="filterLabel"/>
            <div class="file-views" role="group" aria-label="文件显示方式">
              <button v-for="[mode,label,icon] in modes" :key="mode" :aria-label="label" :title="label" :aria-pressed="view===mode" @click="setView(mode)">
                <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"
                  stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">
                  <path :d="icon"/>
                </svg>
              </button>
            </div>
          </div>
          <div class="file-list" :data-view="view">
            <p v-if="!busy&&!items.length" class="muted">{{filter?'没有匹配项':'此目录为空'}}</p>
            <template v-for="row in items" :key="row.path">
              <div class="file-row" :class="{selected:current?.path===row.path}" :style="{'--level':row.depth}">
                <div v-if="view==='tree'" class="file-branch">
                  <button v-if="row.folder" :aria-expanded="row.expanded" :aria-label="(row.expanded?'折叠':'展开')+row.name"
                    @click="execute(()=>toggle(row.path))">
                    <el-icon><component :is="row.expanded?ArrowDown:ArrowRight"/></el-icon>
                  </button>
                </div>
                <button class="file-name" :aria-label="row.name" :title="row.path+' · '+modified(row)" @click="visit(row.path)">
                  <el-icon :class="{'file-icon':!row.folder}"><component :is="row.expanded?FolderOpened:row.folder?Folder:Document"/></el-icon>
                  <span>{{row.name}}</span><small v-if="!row.folder">{{formatSize(row.size)}}</small>
                </button>
                <el-button link :icon="Edit" :aria-label="'重命名或移动 '+row.name" title="重命名或移动" @click="move(row)"/>
                <el-button link :icon="Delete" :aria-label="'删除 '+row.name" title="删除" @click="remove(row)"/>
              </div>
              <small v-if="row.empty" class="file-empty" :style="{'--level':row.depth}">空目录</small>
            </template>
          </div>
          <small class="muted">{{items.length}} 项</small>
        </aside>
        <section aria-label="文件预览">
          <template v-if="current">
            <div class="preview-head">
              <div><strong>{{current.name}}</strong><small>{{formatSize(current.size)}} · {{modified(current)}}</small></div>
              <template v-if="editing">
                <el-button @click="editing=false;draft=current.text">取消编辑</el-button>
                <el-button type="primary" @click="save">保存</el-button>
              </template>
              <template v-else>
                <el-button v-if="current.kind==='text'&&!current.partial" :icon="Edit" @click="editing=true">编辑</el-button>
                <el-button :icon="Download" @click="download">下载</el-button>
              </template>
            </div>
            <small v-if="current.partial">仅预览前 1 MiB，下载后可查看完整文件。</small>
            <textarea v-if="current.kind==='text'" v-model="draft" :readonly="!editing" aria-label="文件内容" spellcheck="false"/>
            <ImageThumbnail v-else-if="current.kind==='image'" :images="[{title:current.name,file:current.name,path:base+'/download'+url(current.path)}]"/>
            <template v-else-if="current.kind==='sheet'">
              <div class="sheet-toolbar">
                <el-select v-if="current.sheets?.length>1" :model-value="current.sheet" aria-label="预览工作表"
                  size="small" :filterable="current.sheets.length>8" :disabled="busy" @change="name=>execute(()=>load(current.path,name))">
                  <el-option v-for="name in current.sheets" :key="name" :value="name" :label="name"/>
                </el-select>
                <small v-else>{{current.sheet}}</small>
                <small>最多预览前 100 行、30 列</small>
              </div>
              <div class="sheet" :key="current.path+':'+current.sheet"><table><tbody><tr v-for="(row,i) in current.rows" :key="i"><td v-for="(cell,j) in row" :key="j">{{cell}}</td></tr></tbody></table></div>
            </template>
            <div v-else class="placeholder">此文件暂不支持预览，请下载后查看。</div>
          </template>
          <div v-else class="placeholder"><el-icon><Folder/></el-icon><strong>选择文件查看内容</strong><span>单击文件夹进入下一级目录</span></div>
        </section>
      </div>
      <footer><small :title="folder?.directory">{{folder?.directory}}</small>
        <el-button @click="finish()">{{pick?'取消':'关闭'}}</el-button>
        <el-button v-if="pick" type="primary" :disabled="!folder" @click="finish(folder.directory)">选择此目录</el-button>
      </footer>
    </div>
    <WindowResizeHandle/>
  </el-dialog>
</template>

<style scoped>
.file-browser,.file-body,aside,section,.placeholder{display:flex;min-width:0;min-height:0;flex:1}
.file-browser,aside,section,.placeholder{flex-direction:column;gap:10px}
.file-browser{height:100%;container-type:inline-size;color:var(--text)}
.file-toolbar,nav,.file-row,.file-name,.preview-head,footer{display:flex;align-items:center;gap:8px;min-width:0}
.file-browser .el-button{margin:0}
.file-toolbar,.preview-head{flex-wrap:wrap}
nav,footer small,.preview-head>div,.file-name,.file-name span{flex:1;min-width:0}
nav{overflow:auto;background:var(--soft);border:1px solid var(--line-soft);padding:0 8px;min-height:34px}
nav button,.file-name{border:0;background:none;color:inherit;padding:0;white-space:nowrap}
nav button{color:var(--accent-text)}
.file-body{border:1px solid var(--border)}
aside{flex:none;width:34%;padding:10px;border-right:1px solid var(--border);background:var(--soft)}
.file-tools,.file-views{display:flex;align-items:center}
.file-tools{gap:6px}
.file-tools .el-input{min-width:0;flex:1}
.file-views{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius)}
.file-views button,.file-branch button{display:grid;place-items:center;background:none;border:0;padding:0;color:var(--muted)}
.file-views button{width:30px;height:30px;font-size:16px}
.file-views button:hover,.file-branch button:hover{background:var(--hover);color:var(--text)}
.file-views button:focus-visible,.file-branch button:focus-visible{outline:2px solid var(--accent-text);outline-offset:-2px}
.file-views button[aria-pressed=true]{background:var(--accent-soft);color:var(--accent-text)}
.file-list,.sheet{min-height:0;overflow:auto;flex:1}
.sheet-toolbar{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.sheet-toolbar .el-select{width:min(100%,240px)}
.file-row{padding:0 6px;height:36px}
.file-row:hover,.file-row:focus-within{background:var(--hover)}
.file-row.selected{color:var(--accent-text);background:var(--accent-soft)}
.file-name{text-align:left;height:100%}
.file-name span,footer small{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.file-name .el-icon,.placeholder .el-icon{color:var(--accent-text);font-size:16px}
.file-list[data-view=tree] .file-row{padding-left:min(35%,calc(var(--level) * 16px));gap:4px}
.file-branch,.file-branch button{width:20px;flex:none}
.file-branch button{height:26px}
.file-empty{display:block;margin:0 0 6px calc(min(35%,var(--level) * 16px) + 48px)}
.file-list[data-view=icons]{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,100px),1fr));align-content:start;gap:6px}
.file-list[data-view=icons] p{grid-column:1/-1}
.file-list[data-view=icons] .file-row{height:auto;padding:6px;flex-wrap:wrap;justify-content:center;gap:4px 12px}
.file-list[data-view=icons] .file-name{flex:0 0 100%;flex-direction:column;gap:4px;height:74px}
.file-list[data-view=icons] .file-name .el-icon{font-size:30px}
.file-list[data-view=icons] .file-name .file-icon{color:var(--muted)}
@media (hover:hover){
  .file-list[data-view=icons] .file-row:not(:hover,:focus-within) .el-button{opacity:0}
}
.file-list[data-view=icons] .file-name span{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;
  white-space:normal;overflow-wrap:anywhere;line-height:1.4;text-align:center;max-width:100%;flex:none}
.file-list[data-view=icons] .file-name small{display:none}
small,.placeholder{color:var(--muted);font-size:var(--font-caption)}
section{padding:12px;overflow:auto}
.preview-head strong,.preview-head small{display:block;overflow-wrap:anywhere}
textarea{min-height:100px;flex:1;resize:none;background:var(--soft);color:var(--text);font:var(--font-body)/1.6 var(--code-font);border:1px solid var(--line-soft);padding:10px}
textarea:not([readonly]){background:var(--surface);border-color:var(--accent-text)}
.image-thumbnail{flex:1;min-height:0}
.placeholder{justify-content:center;align-items:center}
.placeholder .el-icon{font-size:40px}
table{border-collapse:collapse;white-space:nowrap}
td{padding:6px 10px;border:1px solid var(--border)}
tr:first-child{background:var(--table-head)}
@container(max-width:720px){
  .file-body{flex-direction:column}
  aside{width:auto;height:42%;border-right:0;border-bottom:1px solid var(--border)}
  nav{flex-basis:75%}
  .file-name small{display:none}
}
</style>
