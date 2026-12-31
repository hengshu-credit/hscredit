<script setup>
import {onBeforeUnmount,onMounted,ref,shallowRef,watch} from 'vue'
import {Loading,Refresh} from '@element-plus/icons-vue'
import {api} from '../api'
import {datasetCatalog,useJupyterSession} from '../jupyter'
import {useDatasetLabels} from '../dataset-labels'

const props=defineProps({dataset:Object})
const emit=defineEmits(['select','refresh'])
const frame=ref(null),notebook=shallowRef(null)
const {assetTree}=useDatasetLabels()
// 目录只提供字段元数据。笔记本对象与内核连接留在 Lab 内，由原生扩展执行具体操作。
const bridge={
  registerNotebook(operate){
    notebook.value=operate
    return ()=>{if(notebook.value===operate)notebook.value=null}
  },
  catalog(){return datasetCatalog(assetTree.value,props.dataset)},
  select(id){emit('select',id)},
  refresh(){emit('refresh')},
}
watch([assetTree,()=>props.dataset],()=>frame.value?.dispatchEvent(new Event('hscredit-datasets-change')),{flush:'post'})
const {url,error,loaded,connect,frameLoaded,reset}=useJupyterSession(api)
async function operate(request){
  const {signal}=request
  signal.throwIfAborted()
  if(!notebook.value&&!error.value){
    await new Promise(resolve=>{
      const stop=watch([notebook,error],finish)
      const timer=setTimeout(finish,55000)
      signal.addEventListener('abort',finish,{once:true})
      function finish(){
        clearTimeout(timer)
        signal.removeEventListener('abort',finish)
        stop()
        resolve()
      }
    })
  }
  signal.throwIfAborted()
  if(!notebook.value)throw new Error(error.value||'请打开 JupyterLab，检查内置扩展是否已加载')
  return notebook.value(request)
}
defineExpose({operate})
onMounted(connect)
onBeforeUnmount(reset)
</script>

<template>
  <main class="lab" aria-label="JupyterLab">
    <div v-if="error" class="lab-state" role="alert">
      <strong>暂时无法打开 JupyterLab</strong>
      <span>{{error}}</span>
      <el-button type="primary" :icon="Refresh" @click="connect">重试</el-button>
    </div>
    <div v-else-if="!loaded" class="lab-state" role="status">
      <el-icon class="is-loading"><Loading/></el-icon>正在连接 JupyterLab…
    </div>
    <iframe v-if="url" ref="frame" v-show="loaded" :src="url" :hscredit.prop="bridge" title="JupyterLab" referrerpolicy="no-referrer" @load="frameLoaded"/>
  </main>
</template>

<style scoped>
.lab{background:var(--surface);padding:0;min-height:260px}
.lab-state{flex:1;min-width:0;display:flex;align-items:center;justify-content:center;flex-direction:column;gap:12px;text-align:center;padding:16px;overflow:auto;overflow-wrap:anywhere}
.lab-state>.el-icon{font-size:22px;color:var(--accent-text)}
iframe{flex:1;min-width:0;width:100%;border:0}
</style>
