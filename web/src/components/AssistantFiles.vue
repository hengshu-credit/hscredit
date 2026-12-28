<script setup>
import {computed,onBeforeUnmount,ref,shallowRef} from 'vue'
import {ElMessage} from 'element-plus'
import {ArrowLeft,Delete,Document,DocumentAdd,Edit,Folder,FolderAdd,Refresh,Search,Upload,Download} from '@element-plus/icons-vue'
import {api,apiBlob,downloadBlob} from '../api'
import {windowMessageBox} from '../window-message-box'

const visible=ref(false),busy=ref(false),folder=shallowRef(null),current=shallowRef(null)
const filter=ref(''),editing=ref(false),draft=ref(''),image=ref(''),pick=shallowRef(null)
const base='/assistant/files'
const parts=computed(()=>folder.value?.path.split('/').filter(Boolean)||[])
const items=computed(()=>folder.value?.items.filter(row=>row.name.toLowerCase().includes(filter.value.trim().toLowerCase()))||[])
const join=name=>[folder.value?.path,name].filter(Boolean).join('/')
const url=path=>'?'+new URLSearchParams({path})
const formatSize=n=>n<1024?n+' B':n<1048576?(n/1024).toFixed(1)+' KiB':(n/1048576).toFixed(1)+' MiB'
const modified=row=>new Date(row.modified).toLocaleString()
const uploader=ref(null)
function reset(){
  if(image.value)URL.revokeObjectURL(image.value)
  image.value=''
  draft.value=''
  editing.value=false
  current.value=null
}
onBeforeUnmount(reset)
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
async function load(path=''){
  const row=await api(base+url(path))
  reset()
  if(row.kind==='folder'){
    folder.value=row
    filter.value=''
  }else{
    current.value=row
    if(row.kind==='text')draft.value=row.text
    if(row.kind==='image')image.value=URL.createObjectURL(await apiBlob(base+'/download'+url(path)))
  }
}
function visit(path){
  return execute(async()=>{await discard();await load(path)})
}
function open(callback){
  if(visible.value||busy.value){callback?.('');return}
  pick.value=callback
  folder.value=null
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
    folder.value={...folder.value,items:folder.value.items.map(item=>item.path===saved.path?saved:item)}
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
          <el-input v-model="filter" :prefix-icon="Search" clearable placeholder="筛选当前目录" aria-label="筛选当前目录"/>
          <div class="file-list">
            <p v-if="!busy&&!items.length" class="muted">{{filter?'没有匹配项':'此目录为空'}}</p>
            <div v-for="row in items" :key="row.path" class="file-row" :class="{selected:current?.path===row.path}">
              <button class="file-name" :aria-label="row.name" :title="row.name+' · '+modified(row)" @click="visit(row.path)">
                <el-icon><component :is="row.folder?Folder:Document"/></el-icon>
                <span>{{row.name}}</span><small v-if="!row.folder">{{formatSize(row.size)}}</small>
              </button>
              <el-button link :icon="Edit" :aria-label="'重命名或移动 '+row.name" title="重命名或移动" @click="move(row)"/>
              <el-button link :icon="Delete" :aria-label="'删除 '+row.name" title="删除" @click="remove(row)"/>
            </div>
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
            <img v-else-if="current.kind==='image'&&image" :src="image" :alt="current.name"/>
            <template v-else-if="current.kind==='sheet'">
              <small>{{current.sheet}} · 最多预览前 100 行、30 列</small>
              <div class="sheet"><table><tbody><tr v-for="(row,i) in current.rows" :key="i"><td v-for="(cell,j) in row" :key="j">{{cell}}</td></tr></tbody></table></div>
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
.file-list,.sheet{min-height:0;overflow:auto;flex:1}
.file-row{padding:0 6px;height:36px}
.file-row:hover,.file-row:focus-within{background:var(--hover)}
.file-row.selected{color:var(--accent-text);background:var(--accent-soft)}
.file-name{text-align:left;height:100%}
.file-name span,footer small{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.file-name .el-icon,.placeholder .el-icon{color:var(--accent-text);font-size:16px}
small,.placeholder{color:var(--muted);font-size:var(--font-caption)}
section{padding:12px;overflow:auto}
.preview-head strong,.preview-head small{display:block;overflow-wrap:anywhere}
textarea{min-height:100px;flex:1;resize:none;background:var(--soft);color:var(--text);font:var(--font-body)/1.6 var(--code-font);border:1px solid var(--line-soft);padding:10px}
textarea:not([readonly]){background:var(--surface);border-color:var(--accent-text)}
img{flex:1;min-height:0;object-fit:contain}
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
