<script setup>
import {onBeforeUnmount,onMounted} from 'vue'
import {Loading,Refresh} from '@element-plus/icons-vue'
import {api} from '../api'
import {useJupyterSession} from '../jupyter'
import JupyterSnippets from './JupyterSnippets.vue'

defineProps({dataset:Object,snippets:Boolean})
const emit=defineEmits(['select','refresh','update:snippets'])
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
    <iframe v-if="url" v-show="loaded" :src="url" :data-snippets="snippets" title="JupyterLab" referrerpolicy="no-referrer" @load="frameLoaded"/>
    <JupyterSnippets :open="snippets" :dataset="dataset" @close="emit('update:snippets',false)"
      @select="emit('select',$event)" @refresh="emit('refresh')"/>
  </main>
</template>

<style scoped>
.lab{position:relative;container-type:inline-size;flex-direction:row;background:var(--surface);padding:0;min-height:260px}
.lab-state{flex:1;min-width:0;display:flex;align-items:center;justify-content:center;flex-direction:column;gap:12px;text-align:center;padding:16px;overflow:auto;overflow-wrap:anywhere}
.lab-state>.el-icon{font-size:22px;color:var(--accent-text)}
iframe{flex:1;min-width:0;height:100%;border:0}
</style>
