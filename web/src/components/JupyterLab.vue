<script setup>
import {onBeforeUnmount,onMounted,ref,shallowRef,watch} from 'vue'
import {Refresh} from '@element-plus/icons-vue'
import loadingLogo from '../../../docs/assets/brand/hscredit-loading.svg?url'
import {api} from '../api'
import {datasetCatalog,useJupyterSession,useSnippetProfile} from '../jupyter'
import {useDatasetLabels} from '../dataset-labels'
import FieldProfileFloat from './FieldProfileFloat.vue'
import {profileTypes} from '../column-profile'

const props=defineProps({dataset:Object,active:Boolean,themeKey:String})
const emit=defineEmits(['select','refresh'])
const frame=ref(null),notebook=shallowRef(null)
const {assetTree}=useDatasetLabels()
const {preview,pinned,hover,enter,leave,hide,close}=useSnippetProfile(()=>props.active?props.dataset:null)
// 目录只提供字段元数据。笔记本对象与内核连接留在 Lab 内，由原生扩展执行具体操作。
const bridge={
  registerNotebook(operate){
    notebook.value=operate
    return ()=>{if(notebook.value===operate)notebook.value=null}
  },
  catalog(){return datasetCatalog(assetTree.value,props.dataset)},
  select(id){emit('select',id)},
  refresh(){emit('refresh')},
  profile:{
    hover(id,revision,name,rect){
      if(!props.active||!frame.value)return
      const box=frame.value.getBoundingClientRect()
      const y=box.top+rect.top+rect.height/2
      hover(id,revision,name,{left:box.left+rect.left,y,above:y>window.innerHeight/2})
    },
    leave,hide,close,
  },
}
watch([assetTree,()=>props.dataset],()=>frame.value?.dispatchEvent(new Event('hscredit-datasets-change')),{flush:'post'})
const {url,error,loaded,loading,connect,frameLoaded,reset}=useJupyterSession(api)
watch([()=>props.active,()=>props.dataset?.id,()=>props.dataset?.revision,loading],close)
onBeforeUnmount(close)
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
    <div v-else :hidden="!loading" class="lab-splash" role="status" aria-label="正在加载 JupyterLab">
      <div class="lab-mesh" aria-hidden="true"></div>
      <img :src="loadingLogo" alt="" draggable="false"/>
    </div>
    <iframe v-if="url" ref="frame" v-show="loaded" :inert="loading" :src="url" :hscredit.prop="bridge" title="JupyterLab" referrerpolicy="no-referrer" @load="frameLoaded"/>
    <FieldProfileFloat v-if="preview && dataset" v-model:pinned="pinned" class="lab-profile" left
      :class="{'stacked':preview.anchor.left<350}" :above="preview.anchor.above"
      :style="{'--field-left':preview.anchor.left+'px','--field-y':preview.anchor.y+'px'}"
      :field="preview.field" :field-label="preview.field.name" :dataset="dataset" :theme-key="themeKey"
      @enter="enter" @leave="leave" @close="close">
      <el-tag v-if="profileTypes[preview.field.kind]" size="small" effect="plain">{{profileTypes[preview.field.kind]}}</el-tag>
    </FieldProfileFloat>
  </main>
</template>

<style scoped>
.lab{position:relative;background:var(--surface);padding:0;min-height:260px}
.lab-state{flex:1;min-width:0;display:flex;align-items:center;justify-content:center;flex-direction:column;gap:12px;text-align:center;padding:16px;overflow:auto;overflow-wrap:anywhere}
iframe{flex:1;min-width:0;width:100%;border:0}
/* 浮窗跨出 iframe 的右侧栏，优先放在字段左侧，鼠标可直接移入操作。 */
.lab .lab-profile{
  --float-width:min(720px,max(320px,calc(var(--field-left) - 16px)),calc(100vw - 24px));
  --profile-height:min(82dvh,1180px);
  position:fixed;z-index:10;width:var(--float-width);height:var(--profile-height);max-height:calc(100dvh - 16px);
}
.lab-profile :deep(.picker-float-head strong){flex:0 1 auto;font-size:var(--font-section)}
.lab .lab-profile:not(.is-moved){
  left:auto;bottom:auto;
  right:min(calc(100vw - var(--field-left) + 8px),calc(100vw - var(--float-width) - 8px));
  top:clamp(8px,calc(var(--field-y) - var(--profile-height) / 2),calc(100dvh - var(--profile-height) - 8px));
}
.lab .lab-profile.stacked:not(.is-moved){
  --float-width:min(560px,calc(100vw - 24px));
  --profile-height:calc(50dvh - 32px);
  top:auto;right:12px;bottom:8px;
}
.lab .lab-profile.stacked.above-row:not(.is-moved){top:8px;bottom:auto}
/* 天枢登录后进入工作台的品牌动画，背景仅覆盖 Lab，跟随平台的明暗模式和主题色。 */
.lab-splash{
  position:absolute;inset:0;z-index:1;display:grid;place-items:center;overflow:hidden;
  background:
    radial-gradient(circle at 8% 12%,color-mix(in srgb,var(--accent) 14%,transparent),transparent 38%),
    radial-gradient(circle at 92% 88%,color-mix(in srgb,var(--chart-secondary) 10%,transparent),transparent 42%),
    linear-gradient(145deg,var(--page),var(--soft));
}
.lab-splash img{position:relative;width:clamp(96px,10vw,160px);aspect-ratio:1;user-select:none}
.lab-mesh{
  position:absolute;inset:0;opacity:.3;
  --grid-line:color-mix(in srgb,var(--accent) 4%,transparent);
  background:
    radial-gradient(circle at 20% 30%,color-mix(in srgb,var(--accent) 16%,transparent),transparent 45%),
    radial-gradient(circle at 80% 70%,color-mix(in srgb,var(--accent) 9%,transparent),transparent 40%),
    linear-gradient(var(--grid-line) 1px,transparent 1px) 0 0/48px 48px,
    linear-gradient(90deg,var(--grid-line) 1px,transparent 1px) 0 0/48px 48px;
}
.lab-splash::before,.lab-splash::after{
  content:"";position:absolute;aspect-ratio:1;border-radius:50%;filter:blur(64px);opacity:.55;
}
.lab-splash::before{top:-8%;left:-5%;width:min(42vw,360px);background:color-mix(in srgb,var(--accent) 24%,transparent)}
.lab-splash::after{bottom:-12%;right:-8%;width:min(50vw,420px);background:color-mix(in srgb,var(--accent) 14%,transparent)}
.lab-splash[hidden]{display:none;opacity:0;pointer-events:none}
@media (prefers-reduced-motion:no-preference){
  .lab-mesh{animation:lab-drift 28s ease-in-out infinite alternate}
  .lab-splash::before,.lab-splash::after{animation:lab-float 18s ease-in-out infinite}
  .lab-splash::after{animation-delay:-6s}
  /* Lab 的启动遮罩淡出后可能紧接着同步深色主题，复用同一动画直到切换结束。 */
  .lab-splash[hidden]{transition:opacity .16s .2s,display .36s allow-discrete}
}
@keyframes lab-drift{to{transform:scale(1.04) translate(-1%,1%)}}
@keyframes lab-float{50%{transform:translate(2%,3%) scale(1.05)}}
</style>
