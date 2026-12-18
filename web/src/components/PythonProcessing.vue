<script setup>
import {computed, nextTick, ref, watch} from 'vue'
import {ElMessage} from 'element-plus'
import {api} from '../api'
import {datasetDraftKey, readDraft, writeDraft} from '../form-drafts'
import {annotatedColumns} from '../field-labels'
import CodeEditor from './CodeEditor.vue'
import DataTable from './DataTable.vue'

const props=defineProps({dataset:{type:Object,required:true},disabled:Boolean})
const defaultCode=`import pandas as pd

def process(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    # 在这里加工数据，例如 result = result.drop_duplicates()
    return result
`
const key=datasetDraftKey(props.dataset,'python-processing')
const draft=readDraft(key)
const code=ref(draft?.code??defaultCode),method=ref(draft?.method??'process')
const trusted=ref(false),fileInput=ref(null),preview=ref(null),previewing=ref(false),results=ref(null),error=ref('')
const revision=props.dataset.revision||1
const url=`/datasets/${props.dataset.id}/processing/python`
const locked=computed(()=>props.disabled||previewing.value)
const canRun=computed(()=>trusted.value&&method.value.trim()&&code.value.trim()&&code.value.length<=200000)
const canApply=computed(()=>!!preview.value&&trusted.value&&!locked.value)
const fields=computed(()=>({fields:annotatedColumns(props.dataset),entryName:method.value.trim()}))

watch([code,method],()=>{
  preview.value=null
  trusted.value=false
  error.value=''
  writeDraft(key,{code:code.value,method:method.value})
})

async function importFile(event){
  const file=event.target.files?.[0]
  event.target.value=''
  if(!file)return
  try{
    if(!/\.py$/i.test(file.name)||file.size>800000)throw new Error('请选择不超过 20 万字符的 Python 脚本（.py）')
    const text=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer())
    if(!text.trim()||text.length>200000)throw new Error('脚本不能为空，且最多 20 万字符')
    if(locked.value)return
    const names=Array.from(text.matchAll(/^def\s+([^\s(]+)\s*\(/gm),m=>m[1])
    code.value=text
    if(!names.includes(method.value))method.value=names.length===1?names[0]:''
    ElMessage.success('脚本已载入，请核对入口方法和代码')
  }catch(e){ElMessage.error(e instanceof TypeError?'请使用 UTF-8 编码的 .py 文件':e.message)}
}

async function run(){
  if(!canRun.value||locked.value)return
  const body=JSON.stringify({expected_revision:revision,code:code.value,function_name:method.value.trim(),trusted:trusted.value})
  previewing.value=true;preview.value=null;error.value=''
  try{
    preview.value=await api(url+'/preview',{method:'POST',body})
    await nextTick()
    results.value?.scrollIntoView({block:'start'})
  }catch(e){error.value=e.message}
  finally{previewing.value=false}
}

async function apply(saveAs,name){
  const body=JSON.stringify({expected_revision:revision,preview_id:preview.value.preview_id,save_as:saveAs,name:saveAs?name.trim():null})
  try{
    const saved=await api(url+'/apply',{method:'POST',body})
    writeDraft(datasetDraftKey(saved,'python-processing'),{method:method.value,code:code.value})
    return saved
  }catch(e){preview.value=null;throw e}
}
defineExpose({canApply,apply,previewing})
</script>

<template>
  <div class="python-tools">
    <label for="processing-method">入口方法名</label>
    <el-input id="processing-method" v-model="method" maxlength="150" :disabled="locked" aria-label="入口方法名" placeholder="例如 process"/>
    <span class="muted">传入所选数据集的完整 DataFrame，返回一个 DataFrame。</span>
    <input ref="fileInput" hidden type="file" accept=".py" @change="importFile"/>
    <el-button :disabled="locked" @click="fileInput.click()">导入 .py 文件</el-button>
  </div>
  <CodeEditor v-model="code" language="python" label="Python 加工脚本" :rows="9" :disabled="locked" :python-context="fields" fixed-suggestions/>
  <div class="python-run">
    <el-checkbox v-model="trusted" :disabled="locked">我已确认脚本可信</el-checkbox>
    <span class="muted">脚本以本机用户权限运行，限时 60 秒。代码草稿保存在此浏览器，请勿填写密钥。</span>
    <el-button type="primary" :disabled="!canRun||disabled" :loading="previewing" @click="run">运行并预览</el-button>
  </div>
  <el-alert v-if="error||code.length>200000" :title="error||'脚本最多 20 万字符'" type="error" show-icon :closable="false"/>
  <section v-if="preview" ref="results" class="processing-preview">
    <div class="panel-heading">
      <h3>加工结果预览</h3>
      <strong>{{dataset.rows.toLocaleString()}} → {{preview.rows.toLocaleString()}} 行 · {{dataset.columns.length}} → {{preview.columns}} 个字段</strong>
    </div>
    <p class="muted">保存使用本次运行结果，脚本不会再次执行。预览最多保留 15 分钟。前后分别展示前 20 行、最多 50 列。</p>
    <p v-if="preview.added.length">新增 {{preview.added.length}} 个字段　{{preview.added.slice(0,12).join('、')}}{{preview.added.length>12?'…':''}}</p>
    <p v-if="preview.removed.length">移除 {{preview.removed.length}} 个字段　{{preview.removed.slice(0,12).join('、')}}{{preview.removed.length>12?'…':''}}</p>
    <div class="processing-compare">
      <section><h3>处理前</h3><DataTable field-headers :rows="preview.before" height="300"/></section>
      <section><h3>处理后</h3><DataTable field-headers :rows="preview.after" height="300"/></section>
    </div>
    <el-collapse><el-collapse-item title="查看全部输出字段和类型"><DataTable :rows="preview.statistics" height="320"/></el-collapse-item></el-collapse>
  </section>
</template>

<style scoped>
.python-tools,.python-run{display:flex;align-items:center;flex-wrap:wrap;gap:8px 14px;margin:12px 0}
.python-tools .el-input{width:220px}
.python-tools .el-button,.python-run .el-button{margin-left:auto}
.python-run .el-checkbox{margin-right:0}
.processing-preview{overflow-wrap:anywhere}
</style>
