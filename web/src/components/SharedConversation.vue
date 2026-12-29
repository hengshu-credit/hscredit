<script setup>
import {computed,onBeforeUnmount,onMounted,ref} from 'vue'
import {ElMessage} from 'element-plus'
import {CopyDocument,Lock,Moon,Sunny} from '@element-plus/icons-vue'
import PlatformSidebar from './PlatformSidebar.vue'
import PlatformFooter from './PlatformFooter.vue'
import TianshuAiLogo from './TianshuAiLogo.vue'
import {assistantTheme,assistantFont} from '../assistant-theme'
import {nativeShareEvents} from '../../../hscredit/resources/assistant/shared-events.mjs'
import {applyTheme,normalizeTheme,THEME_KEY} from '../theme'
import {SIDEBAR_MIN_WIDTH,SIDEBAR_COMPACT_THRESHOLD} from '../layout'

const token=location.hash.match(/^#share\/([A-Za-z0-9_-]{43})$/)?.[1]
const menus=[{id:'ai',name:'AI 工作台',icon:TianshuAiLogo}]
const narrow=matchMedia('(max-width: 800px)')
const compact=ref(narrow.matches),expanded=ref(false)
let saved
try{saved=JSON.parse(localStorage.getItem(THEME_KEY)||'{}')}catch{saved={}}
const theme=normalizeTheme(saved)
const top=theme.layout==='top'
const width=ref(theme.sidebarWidth)
const sidebar=computed(()=>compact.value?(expanded.value?theme.sidebarExpandedWidth:SIDEBAR_MIN_WIDTH):width.value)
const collapsed=computed(()=>!top&&sidebar.value<SIDEBAR_COMPACT_THRESHOLD)
const dark=ref(applyTheme(theme).dark)
function toggleTheme(){
  dark.value=applyTheme({...theme,scheme:dark.value?'light':'dark'}).dark
  port?.postMessage({theme:assistantTheme()})
}
function resize(){compact.value=narrow.matches;expanded.value=false}
function toggle(){
  if(compact.value)expanded.value=!expanded.value
  else width.value=collapsed.value?theme.sidebarExpandedWidth:SIDEBAR_MIN_WIDTH
}

const state=ref('loading'),frame=ref(null),expires=ref('')
const stamp=value=>new Date(value).toLocaleString('zh-CN',{hour12:false})
let snapshot,port,bootTimer
function reset(value){
  clearTimeout(bootTimer)
  clearTimeout(timer)
  port?.close()
  port=snapshot=undefined
  state.value=value
}
function receive(event){
  if(!frame.value||event.source!==frame.value.contentWindow||event.origin!=='null')return
  if(event.data==='hscredit:share-mounted'&&port){
    clearTimeout(bootTimer)
    state.value='ready'
    return
  }
  if(event.data!=='hscredit:share-viewer'||!event.ports[0]||!snapshot)return
  port?.close()
  const channel=port=event.ports[0]
  const title=snapshot.find(row=>row.kind==='question')?.text.slice(0,140)||'分享会话'
  channel.postMessage({title,events:nativeShareEvents(snapshot,'shared-session'),theme:assistantTheme()})
  snapshot=undefined
  assistantFont().then(font=>{
    if(port===channel)channel.postMessage({font},[font])
  }).catch(()=>{})
}
async function copy(){
  try{await navigator.clipboard.writeText(location.href);ElMessage.success('已复制链接')}
  catch{ElMessage.warning('请复制浏览器地址栏中的链接')}
}

let pending,timer
async function load(){
  if(!token)return reset('expired')
  reset('loading')
  pending?.abort()
  const controller=pending=new AbortController()
  try{
    const response=await fetch('/share/'+token,{credentials:'omit',cache:'no-store',referrerPolicy:'no-referrer',
      headers:{Accept:'application/json'},signal:controller.signal})
    if(controller.signal.aborted)return
    if(response.status===404)return reset('expired')
    if(!response.ok)throw Error()
    const data=await response.json()
    if(controller.signal.aborted)return
    snapshot=data.events
    expires.value=data.expires_at
    state.value='opening'
    bootTimer=setTimeout(()=>reset('failed'),30000)
    if(expires.value)timer=setTimeout(load,Math.max(1000,Math.min(2147483647,Date.parse(expires.value)-Date.now()+100)))
  }catch{
    if(!controller.signal.aborted)reset('failed')
  }
}
function resume(event){if(event.persisted)load()}
onMounted(()=>{
  document.title='分享会话 · 衡枢真信 AI 工作台'
  narrow.addEventListener('change',resize)
  window.addEventListener('message',receive)
  window.addEventListener('pageshow',resume)
  load()
})
onBeforeUnmount(()=>{
  pending?.abort()
  reset('loading')
  window.removeEventListener('message',receive)
  narrow.removeEventListener('change',resize)
  window.removeEventListener('pageshow',resume)
})
</script>

<template>
  <div class="shell ai-layout guest" :class="{collapsed,'top-layout':top,'mobile-sidebar-open':expanded}"
    :style="{'--sidebar-width':sidebar+'px','--sidebar-space':(compact?SIDEBAR_MIN_WIDTH:sidebar)+'px'}"
    @keydown.esc="expanded=false">
    <PlatformSidebar active="ai" :menus="menus" :width="sidebar" :collapsed="collapsed" :top="top"
      :resizable="!compact&&!top" workspace-label="只读分享" @toggle="toggle" @navigate="expanded=false;frame?.focus()"
      @resize="width=$event" @resize-end="width=$event"/>
    <button v-if="compact&&expanded&&!top" class="sidebar-backdrop" aria-label="关闭导航" @click="expanded=false"/>
    <div class="workspace">
      <header class="topbar">
        <nav class="header-breadcrumb" aria-label="页面路径">
          <ol><li><el-icon><TianshuAiLogo animated/></el-icon><h1>AI 工作台</h1></li><li>分享会话</li></ol>
        </nav>
        <div class="header-right">
          <span v-if="state==='ready'" class="validity" :title="expires?stamp(expires)+' 到期':'永不过期'">
            <el-icon><Lock/></el-icon>只读<span>{{expires?stamp(expires)+' 到期':'永不过期'}}</span>
          </span>
          <el-button v-if="state==='ready'" :icon="CopyDocument" text aria-label="复制链接" @click="copy"><span>复制链接</span></el-button>
          <el-button :icon="dark?Sunny:Moon" text :aria-label="dark?'切换浅色':'切换深色'" @click="toggleTheme"><span>{{dark?'浅色':'深色'}}</span></el-button>
        </div>
      </header>
      <main v-if="state==='ready'||state==='opening'" class="conversation" :aria-busy="state==='opening'">
        <iframe ref="frame" sandbox="allow-scripts" referrerpolicy="no-referrer" src="/share/viewer/index.html"
          title="DeepSeek Harness Web 只读会话" :class="{opening:state==='opening'}"/>
        <span v-if="state==='opening'" role="status">正在打开会话…</span>
      </main>
      <main v-else class="notice" role="status">
        <strong v-if="state==='loading'">正在读取分享…</strong>
        <template v-else-if="state==='expired'">
          <strong>分享链接已失效</strong><p>链接可能已过期或被取消，请联系分享者重新生成。</p>
        </template>
        <template v-else><strong>暂时无法读取会话</strong><el-button @click="load">重试</el-button></template>
      </main>
      <PlatformFooter/>
    </div>
  </div>
</template>

<style scoped>
.guest{height:100dvh;min-height:430px}
.workspace,.conversation{min-height:0}
.page-footer{flex:none;margin:0;padding:8px 12px;background:var(--surface)}
.conversation{position:relative;padding:0}
.conversation iframe{flex:1;width:100%;min-height:0;border:none}
.conversation iframe.opening{visibility:hidden}
.conversation [role="status"]{position:absolute;inset:0;display:grid;place-items:center;color:var(--muted)}
.validity{display:inline-flex;align-items:center;gap:6px;font-size:var(--font-caption);color:var(--muted);white-space:nowrap}
.notice{justify-content:center;align-items:center;gap:14px;text-align:center}
.notice strong{font-size:var(--font-title)}
.notice p{margin:0;color:var(--muted)}
@media(max-width:800px){
  .header-right :is(.el-button,.validity) span{display:none}
}
</style>
