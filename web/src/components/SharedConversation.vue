<script setup>
import {computed,nextTick,onBeforeUnmount,onMounted,ref,shallowRef} from 'vue'
import {ElMessage} from 'element-plus'
import {ArrowDown,ArrowRight,CopyDocument,Lock,Moon,Sunny,Operation} from '@element-plus/icons-vue'
import PlatformSidebar from './PlatformSidebar.vue'
import PlatformFooter from './PlatformFooter.vue'
import TianshuAiLogo from './TianshuAiLogo.vue'
import AssistantShareText from './AssistantShareText.vue'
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
}
function resize(){compact.value=narrow.matches;expanded.value=false}
function toggle(){
  if(compact.value)expanded.value=!expanded.value
  else width.value=collapsed.value?theme.sidebarExpandedWidth:SIDEBAR_MIN_WIDTH
}

const state=ref('loading'),events=shallowRef([]),expires=ref(''),trace=ref(false),body=ref(null)
const questions=computed(()=>events.value.filter(item=>item.kind==='question'))
const title=computed(()=>questions.value[0]?.text.slice(0,140)||'分享会话')
const stamp=value=>new Date(value).toLocaleString('zh-CN',{hour12:false})
const messages=new Set(['question','message','answer'])
const visible=computed(()=>trace.value?events.value:events.value.filter(item=>item.kind!=='step'))
function go(index){
  expanded.value=false
  if(index==null)body.value?.scrollTo({top:0})
  else document.getElementById('event-'+index)?.scrollIntoView({block:'start'})
}
async function selectView(value){
  trace.value=value
  await nextTick()
  go()
}
async function copy(){
  try{await navigator.clipboard.writeText(location.href);ElMessage.success('已复制链接')}
  catch{ElMessage.warning('请复制浏览器地址栏中的链接')}
}

let pending,timer
async function load(){
  if(!token){state.value='expired';return}
  clearTimeout(timer)
  pending?.abort()
  const controller=pending=new AbortController()
  try{
    const response=await fetch('/share/'+token,{credentials:'omit',cache:'no-store',referrerPolicy:'no-referrer',
      headers:{Accept:'application/json'},signal:controller.signal})
    if(response.status===404){state.value='expired';events.value=[];return}
    if(!response.ok)throw Error()
    const data=await response.json()
    if(controller.signal.aborted)return
    events.value=data.events.map((item,index)=>({...item,index}))
    expires.value=data.expires_at
    state.value='ready'
    if(expires.value)timer=setTimeout(load,Math.max(1000,Math.min(2147483647,Date.parse(expires.value)-Date.now()+100)))
  }catch{
    if(!controller.signal.aborted){state.value='failed';events.value=[]}
  }
}
function resume(event){if(event.persisted)load()}
onMounted(()=>{
  document.title='分享会话 · 衡枢真信 AI 工作台'
  narrow.addEventListener('change',resize)
  window.addEventListener('pageshow',resume)
  load()
})
onBeforeUnmount(()=>{
  pending?.abort()
  clearTimeout(timer)
  narrow.removeEventListener('change',resize)
  window.removeEventListener('pageshow',resume)
})
</script>

<template>
  <div class="shell ai-layout guest" :class="{collapsed,'top-layout':top,'mobile-sidebar-open':expanded}"
    :style="{'--sidebar-width':sidebar+'px','--sidebar-space':(compact?SIDEBAR_MIN_WIDTH:sidebar)+'px'}"
    @keydown.esc="expanded=false">
    <PlatformSidebar active="ai" :menus="menus" :width="sidebar" :collapsed="collapsed" :top="top"
      :resizable="!compact&&!top" workspace-label="只读分享" @toggle="toggle" @navigate="go()"
      @resize="width=$event" @resize-end="width=$event">
      <template v-if="!collapsed&&!top&&questions.length">
        <div class="directory">会话目录</div>
        <button v-for="(item,i) in questions" :key="item.index" class="jump" :title="item.text.slice(0,160)" @click="go(item.index)">
          <small>{{i+1}}</small><span>{{item.text}}</span>
        </button>
      </template>
    </PlatformSidebar>
    <button v-if="compact&&expanded&&!top" class="sidebar-backdrop" aria-label="关闭导航" @click="expanded=false"/>
    <div class="workspace">
      <header class="topbar">
        <nav class="header-breadcrumb" aria-label="页面路径">
          <ol><li><el-icon><TianshuAiLogo animated/></el-icon><h1>AI 工作台</h1></li><li>分享会话</li></ol>
        </nav>
        <div class="header-right">
          <el-button v-if="state==='ready'" :icon="CopyDocument" text aria-label="复制链接" @click="copy"><span>复制链接</span></el-button>
          <el-button :icon="dark?Sunny:Moon" text :aria-label="dark?'切换浅色':'切换深色'" @click="toggleTheme"><span>{{dark?'浅色':'深色'}}</span></el-button>
        </div>
      </header>
      <main v-if="state==='ready'" class="conversation">
        <header class="session-head">
          <div class="session-name">
            <strong :title="title">{{title}}</strong>
            <span><el-icon><Lock/></el-icon>只读</span>
          </div>
          <div class="switcher">
            <el-radio-group :model-value="trace" aria-label="会话视图" @change="selectView">
              <el-radio-button :value="false">对话</el-radio-button>
              <el-radio-button :value="true">轨迹</el-radio-button>
            </el-radio-group>
            <small>{{expires?stamp(expires)+' 到期':'永不过期'}}</small>
          </div>
        </header>
        <div class="conversation-scroll" ref="body" tabindex="0">
          <article :class="{trace}" :aria-label="trace?'执行轨迹':'会话内容'">
            <section v-for="item in visible" :key="item.index" :id="'event-'+item.index" :class="item.kind">
              <template v-if="messages.has(item.kind)">
                <div class="byline">
                  <TianshuAiLogo v-if="item.kind!=='question'"/>
                  <b>{{item.title}}</b>
                  <time v-if="item.time!=null">{{stamp(item.time)}}</time>
                </div>
                <AssistantShareText :text="item.text"/>
              </template>
              <details v-else-if="item.text" :open="item.kind==='error'">
                <summary>
                  <el-icon class="fold"><ArrowRight/></el-icon><el-icon class="unfold"><ArrowDown/></el-icon>
                  <span>{{item.title}}</span><time v-if="item.time!=null">{{stamp(item.time)}}</time>
                </summary>
                <AssistantShareText :text="item.text"/>
              </details>
              <div v-else class="step-line"><el-icon><Operation/></el-icon><span>{{item.title}}</span><time v-if="item.time!=null">{{stamp(item.time)}}</time></div>
            </section>
          </article>
        </div>
      </main>
      <main v-else class="notice" role="status">
        <strong v-if="state==='loading'">正在打开会话…</strong>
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
.directory{margin:20px 16px 8px;color:var(--nav-muted);font-size:var(--font-caption)}
.sidebar nav .jump{height:34px;gap:8px;padding-inline:16px}
.jump small{color:var(--nav-muted);font-variant-numeric:tabular-nums}
.conversation{padding:0}
.session-head{padding:14px 24px 10px;border-bottom:1px solid var(--border)}
.session-name,.switcher,.byline,.step-line,summary,.session-name span{display:flex;align-items:center;gap:8px}
.session-name strong,.jump span{overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.session-name span,.switcher small,time{font-size:var(--font-caption);color:var(--muted)}
.session-name span{gap:4px;white-space:nowrap}
.switcher{margin-top:12px;justify-content:space-between;flex-wrap:wrap}
.conversation-scroll{flex:1;min-height:0;overflow:auto;overscroll-behavior:contain}
article{max-width:1140px;margin:auto;padding:26px clamp(16px,4vw,60px) 48px}
section{min-width:0;overflow-wrap:anywhere;scroll-margin-top:20px}
.question{display:flex;flex-direction:column;align-items:flex-end;margin:12px 0 24px}
.question .share-text{max-width:min(86%,760px);background:var(--accent-soft);padding:10px 14px;border-radius:var(--radius)}
.answer,.message{margin:20px 0}
.byline{margin-bottom:8px;flex-wrap:wrap;font-size:var(--font-caption)}
.byline .tianshu-ai-logo{color:var(--accent-text)}
summary,.step-line{padding:8px 0;line-height:1.5;font-size:var(--font-caption);color:var(--muted)}
summary{list-style:none;cursor:pointer}
summary::-webkit-details-marker{display:none}
summary:hover,summary:focus-visible{color:var(--accent-text)}
summary .el-icon,.step-line .el-icon{flex:none}
details[open] .fold,details:not([open]) .unfold{display:none}
details .share-text{padding:8px 0 12px 20px;font-size:var(--font-caption)}
.error summary,.retry summary{color:var(--danger)}
.finish{border-top:1px solid var(--line-soft);margin-bottom:28px}
.finish .step-line{color:var(--success)}
time{font-weight:400;white-space:nowrap;font-variant-numeric:tabular-nums}
summary time,.step-line time{margin-left:auto}
article:not(.trace) :is(summary,.step-line) time{display:none}
.trace section{margin:0;padding:6px 12px;border-bottom:1px solid var(--line-soft);background:var(--surface)}
.trace .question{display:block}
.trace .question .share-text{max-width:100%;padding:0;background:transparent}
.trace .byline{margin-top:8px;color:var(--accent-text)}
.trace .byline time{margin-left:auto}
.trace .share-text{margin-bottom:8px}
.notice{justify-content:center;align-items:center;gap:14px;text-align:center}
.notice strong{font-size:var(--font-title)}
.notice p{margin:0;color:var(--muted)}
@media(max-width:680px){
  .header-right span{display:none}
  .session-head{padding:10px 12px}
  .question .share-text{max-width:100%}
  .trace summary,.trace .step-line{flex-wrap:wrap}
  .trace time{font-size:11px}
  article{padding:14px 12px 24px}
}
</style>
