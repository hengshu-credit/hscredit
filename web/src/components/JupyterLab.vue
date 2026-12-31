<script setup>
import {onBeforeUnmount,onMounted,ref,watch} from 'vue'
import {Loading,Refresh} from '@element-plus/icons-vue'
import {api} from '../api'
import {useJupyterSession} from '../jupyter'
import {useDatasetLabels} from '../dataset-labels'

const props=defineProps({dataset:Object})
const emit=defineEmits(['select','refresh'])
const frame=ref(null)
const {assetTree,datasetLabel}=useDatasetLabels()
// 原生扩展只接收选项和字段元数据，不传递样本明细、授权令牌或 Vue 对象。
const bridge={
  catalog(){
    const options=[]
    function visit(row){
      if(!row.isGroup)options.push({id:row.id,name:datasetLabel(row),rows:row.rows,revision:row.revision||1})
      row.children?.forEach(visit)
    }
    assetTree.value.forEach(visit)
    const item=props.dataset
    const selected=item&&{id:item.id,revision:item.revision||1,rows:item.rows,kind:item.kind,columns:item.columns.map(({name,kind})=>({name,kind}))}
    return {options,selected}
  },
  select(id){emit('select',id)},
  refresh(){emit('refresh')},
}
watch([assetTree,()=>props.dataset],()=>frame.value?.dispatchEvent(new Event('hscredit-datasets-change')),{flush:'post'})
const {url,error,loaded,connect,frameLoaded,reset}=useJupyterSession(api)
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
