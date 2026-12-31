<script setup>
import {computed,onBeforeUnmount,ref,shallowRef} from 'vue'
import {connectNotebook} from '../assistant-notebook'

const props=defineProps({session:String,operate:Function})
const labels={list:'查看目录',read:'读取',open:'打开',create:'新建',insert:'插入',replace:'替换',delete:'删除',save:'保存',run:'执行'}
const preview=shallowRef(null)
const label=computed(()=>labels[preview.value?.action])
const target=computed(()=>{
  const {action,index,count,path}=preview.value||{}
  let name=path||(action==='list'?'笔记本根目录':'当前笔记本')
  if(action==='read')name+=' · 从第 '+(index||1)+' 格起，最多 '+(count||5)+' 格'
  else if(index)name+=' · 第 '+index+(count>1?' 至 '+(index+count-1):'')+' 格'
  else if(action==='insert')name+=' · 末尾'
  return name
})
const notes={
  run:'代码将以本机用户权限在当前内核运行，可访问本机文件和网络。请核对完整代码。',
  replace:'新内容将替换原单元格并清除旧输出。',
  delete:'将删除此单元格及其输出。',
  save:'会同时保存你在这份笔记本中尚未保存的修改。',
  create:'将在平台的笔记本目录新建文件，不会覆盖同名文件。',
  insert:'内容将写入笔记本。代码不会自动运行。',
}
const remember=ref(false)
let finish
const disconnect=connectNotebook(props.session,props.operate,(request,signal)=>new Promise(resolve=>{
  if(signal.aborted)return resolve(false)
  remember.value=false
  preview.value=request
  const cancel=()=>finish(false)
  finish=allowed=>{
    signal.removeEventListener('abort',cancel)
    preview.value=null
    resolve(allowed&&(remember.value?'turn':'once'))
  }
  signal.addEventListener('abort',cancel,{once:true})
}))
onBeforeUnmount(disconnect)
</script>

<template>
  <el-dialog v-if="preview" :model-value="true" :title="'JupyterLab · '+label" width="min(620px,94vw)" align-center
    append-to-body :close-on-click-modal="false" @update:model-value="finish(false)">
    <div class="notebook-review">
      <strong>{{target}}</strong>
      <p v-if="notes[preview.action]">{{notes[preview.action]}}</p>
      <pre v-if="preview.code!=null||preview.source!=null">{{preview.code??preview.source}}</pre>
      <p class="muted">本次返回的笔记本信息、所读源码和输出会发送给当前模型服务。</p>
      <el-checkbox v-if="preview.path&&['create','open','read','insert'].includes(preview.action)" v-model="remember">
        {{preview.action==='create'?'本轮允许读写和保存这份新笔记本':'本轮允许读取和插入这份笔记本的单元格'}}
      </el-checkbox>
    </div>
    <WindowResizeHandle/>
    <template #footer>
      <el-button @click="finish(false)">取消</el-button>
      <el-button :type="preview.action==='delete'?'danger':'primary'" @click="finish(true)">确认{{label}}</el-button>
    </template>
  </el-dialog>
</template>

<style scoped>
.notebook-review{display:grid;gap:12px;overflow-wrap:anywhere;color:var(--text)}
.notebook-review p{margin:0;line-height:1.65}
.notebook-review pre{max-height:42vh;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.6;margin:0;padding:12px;border:1px solid var(--border);border-radius:6px;background:var(--surface);tab-size:4}
</style>
