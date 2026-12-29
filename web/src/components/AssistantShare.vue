<script setup>
import {computed,onBeforeUnmount,ref} from 'vue'
import {ElMessage} from 'element-plus'
import {CopyDocument,Link,Refresh} from '@element-plus/icons-vue'
import {api} from '../api'
import {windowMessageBox} from '../window-message-box'
import {lifetimes,liveHistory,shareUrl} from '../assistant-shares'
import AssistantShareTimeline from './AssistantShareTimeline.vue'

const props=defineProps({preview:{type:Object,required:true}})
const emit=defineEmits(['close'])
const endpoint='/assistant/shares'
const path=id=>endpoint+'/'+encodeURIComponent(id)
const native=props.preview.livePort?liveHistory(props.preview.livePort):null
const local=['127.0.0.1','localhost','[::1]'].includes(location.hostname)
const visible=ref(true),manage=ref(false),busy=ref(false),error=ref('')
const records=ref(props.preview.events.map(event=>({event:{...event},included:true})))
const selected=computed(()=>records.value.filter(row=>row.included).map(row=>row.event))
const links=ref([]),published=ref(null),editing=ref(null)
const snapshot=computed(()=>published.value?.events.map(event=>({event,included:true})))
const validity=ref('7d'),custom=ref(null),liveError=ref(''),loadingLive=ref(false)
const choices=computed(()=>lifetimes.filter(item=>!editing.value?.live||item.minutes!==undefined))
const canCreate=computed(()=>selected.value.length>0&&selected.value.every(event=>event.title.trim()))
const date=value=>new Date(value).toLocaleString('zh-CN',{hour12:false})
const expiry=item=>item.expires_at?date(item.expires_at)+' 到期':'永不过期'
const same=(a,b)=>a&&b&&a.live===b.live&&a.id===b.id
const expired=item=>item?.expires_at&&Date.parse(item.expires_at)<=Date.now()
const controller=new AbortController()
const request=(url,options)=>api(url,{...options,signal:controller.signal})
let generation=0
const timer=setInterval(()=>{
  if(busy.value)return
  if(expired(published.value)){
    published.value=null
    ElMessage.info('此链接已到期，可重新生成')
  }
  if(expired(editing.value))changeTarget(null)
  if(manage.value&&links.value.some(expired))links.value=links.value.filter(item=>!expired(item))
},1000)
onBeforeUnmount(()=>{
  clearInterval(timer)
  controller.abort()
  native?.close()
})
async function execute(action){
  if(busy.value)return
  busy.value=true
  error.value=''
  try{await action()}
  catch(failure){
    if(!controller.signal.aborted&&failure instanceof Error)error.value=failure.message
  }finally{busy.value=false}
}
function changeTarget(item){
  editing.value=item
  validity.value='7d'
  custom.value=null
}
function showList(show){
  const current=++generation
  manage.value=show
  changeTarget(null)
  error.value=liveError.value=''
  if(!show)return
  links.value=[]
  // LiveShare 离线时仍可管理平台生成的链接。
  const sort=()=>links.value.sort((a,b)=>Date.parse(b.created_at)-Date.parse(a.created_at))
  execute(async()=>{
    const saved=await request(endpoint)
    if(current!==generation)return
    links.value.push(...saved)
    sort()
    if(published.value&&!saved.some(item=>same(item,published.value)))published.value=null
  })
  if(native){
    loadingLive.value=true
    native.call('list').then(items=>{
      if(current!==generation)return
      links.value.push(...items.filter(item=>!expired(item)))
      sort()
    }).catch(e=>{if(current===generation)liveError.value=e.message})
      .finally(()=>{if(current===generation)loadingLive.value=false})
  }
}
function save(){
  execute(async()=>{
    const item=editing.value
    const body={validity:validity.value}
    if(body.validity==='custom'){
      if(!custom.value||custom.value.getTime()<=Date.now())throw Error('请选择将来的到期时间')
      body.expires_at=custom.value.toISOString()
    }
    if(!item){
      body.events=selected.value
      published.value=await request(path(props.preview.id),{method:'POST',body:JSON.stringify(body)})
      return
    }
    const saved=item.live
      ?await native.call('expiry',item.id,choices.value.find(option=>option.value===validity.value).minutes)
      :await request(path(item.session_id),{method:'PATCH',body:JSON.stringify({...body,id:item.id})})
    item.expires_at=saved.expires_at
    if(same(published.value,item))published.value.expires_at=saved.expires_at
    changeTarget(null)
    ElMessage.success('已更新有效期，链接保持不变')
  })
}
function revoke(item){
  execute(async()=>{
    await windowMessageBox.confirm('原链接将失效。已打开的页面和已保存的副本无法收回。','取消分享？',
      {confirmButtonText:'确认取消分享',cancelButtonText:'保留分享',type:'warning'})
    const result=item.live?await native.call('stop',item.id):await request(path(item.session_id)+'?id='+item.id,{method:'DELETE'})
    links.value=links.value.filter(row=>!same(row,item))
    if(same(published.value,item))published.value=null
    changeTarget(null)
    if(result.pending)ElMessage.warning('本机已停止分享，LiveShare 服务恢复连接后将同步撤销')
    else ElMessage.success('已取消分享')
  })
}
async function copy(item){
  if(expired(item))return ElMessage.warning('此链接已到期')
  try{await navigator.clipboard.writeText(shareUrl(item));ElMessage.success('已复制链接')}
  catch{ElMessage.warning('请选中链接手动复制')}
}
function openNative(){
  native.open()
  visible.value=false
}
</script>

<template>
  <el-dialog v-model="visible" append-to-body align-center width="min(840px,95vw)" title="分享给外部"
    class="workspace-dialog assistant-share-window" :close-on-click-modal="false" @closed="emit('close')">
    <div class="share-pane">
      <div class="share-bar">
        <strong :title="preview.title">{{manage?'历史分享':preview.title||'会话分享'}}</strong>
        <el-button v-if="manage" :icon="Refresh" link :disabled="busy||loadingLive" @click="showList(true)">刷新</el-button>
        <el-button link type="primary" :disabled="busy" @click="showList(!manage)">{{manage?'返回会话':'管理分享'}}</el-button>
      </div>
      <div v-if="error" class="problem" role="alert">{{error}}</div>
      <template v-if="manage">
        <p v-if="liveError" class="problem">{{liveError}}</p>
        <div class="share-list">
          <p v-if="!links.length&&!error" class="empty">{{busy||loadingLive?'正在读取分享…':'暂无有效的分享链接'}}</p>
          <div v-for="item in links" :key="(item.live?'live-':'local-')+item.id" class="share-row" :class="{current:same(editing,item)}">
            <div class="excerpt">
              <strong>{{item.excerpt||'会话分享'}}</strong>
              <small>{{item.live?(item.online?'LiveShare · 在线':'LiveShare · 离线'):'只读快照'}} · {{date(item.created_at)}} 创建 · {{expiry(item)}}</small>
              <a :href="shareUrl(item)" target="_blank" rel="noreferrer noopener">{{shareUrl(item)}}</a>
            </div>
            <div class="actions">
              <el-button link type="primary" @click="copy(item)">复制链接</el-button>
              <el-button link :disabled="busy" @click="changeTarget(item)">修改有效期</el-button>
              <el-button link type="danger" :disabled="busy" @click="revoke(item)">取消分享</el-button>
            </div>
          </div>
        </div>
        <div v-if="native&&!editing" class="share-bar">
          <small>原生协作链接仍使用原 LiveShare 服务地址和访问权限。</small>
          <el-button link @click="openNative">打开原生 LiveShare</el-button>
        </div>
      </template>
      <template v-else>
        <p v-if="preview.error" class="problem">{{preview.error}}</p>
        <p v-else-if="published">链接在 HSCredit 工作台中打开，仅展示本次选中的内容。后续对话不会同步。</p>
        <p v-else>持有链接的人无需登录即可查看选中的会话过程。请核对工具参数和结果，取消勾选或编辑敏感内容。</p>
        <AssistantShareTimeline :key="published?.id??'draft'" :rows="snapshot??records" :readonly="!!published||busy"/>
        <p v-if="local" class="notice">当前地址仅本机可访问，可在本机其他浏览器中打开链接。</p>
        <div v-if="published" class="share-url">
          <el-input :model-value="shareUrl(published)" readonly aria-label="分享链接" @focus="$event.target.select()"/>
          <a :href="shareUrl(published)" target="_blank" rel="noopener noreferrer">查看会话</a>
          <el-button type="primary" :icon="CopyDocument" @click="copy(published)">复制链接</el-button>
        </div>
        <div v-if="published&&!editing" class="actions summary">
          <span>{{expiry(published)}}</span>
          <el-button link :disabled="busy" @click="published=null">新建分享</el-button>
          <el-button link type="primary" :disabled="busy" @click="changeTarget(published)">修改有效期</el-button>
          <el-button link type="danger" :disabled="busy" @click="revoke(published)">取消分享</el-button>
        </div>
      </template>
      <div v-if="editing||(!manage&&!published)" class="settings">
        <label for="share-validity">有效期</label>
        <el-select id="share-validity" v-model="validity" aria-label="有效期" :disabled="busy">
          <el-option v-for="option in choices" :key="option.value" :label="option.label" :value="option.value"/>
        </el-select>
        <el-date-picker v-if="validity==='custom'" v-model="custom" type="datetime" placeholder="选择到期时间"
          aria-label="到期时间" :disabled="busy"/>
        <div class="actions">
          <el-button v-if="editing" :disabled="busy" @click="changeTarget(null)">返回</el-button>
          <el-button type="primary" :icon="editing?undefined:Link" :loading="busy" :disabled="!editing&&!canCreate" @click="save">
            {{editing?'保存有效期':'生成分享链接'}}
          </el-button>
        </div>
      </div>
    </div>
    <WindowResizeHandle/>
  </el-dialog>
</template>

<style scoped>
.share-pane{display:flex;flex-direction:column;gap:12px;color:var(--text);height:100%;min-height:0;container-type:inline-size}
.share-bar,.share-url,.actions,.settings,.share-row{display:flex;align-items:center;gap:12px}
.share-bar strong,.excerpt{min-width:0;flex:1}
.share-bar strong,.excerpt strong,.excerpt a{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.share-pane p,.share-pane small,.summary span{margin:0;line-height:1.65;color:var(--muted);font-size:var(--font-caption)}
.share-pane .notice{color:var(--warning)}
.share-pane .problem{color:var(--danger)}
.share-pane .el-button+.el-button{margin-left:0}
.actions,.settings,.share-row{flex-wrap:wrap}
.summary span{margin-right:auto}
.settings{border-top:1px solid var(--border);padding-top:14px}
.settings .el-select{width:135px}
.settings .actions{margin-left:auto}
.share-url .el-input{flex:1;min-width:0}
.share-url a{color:var(--accent-text);white-space:nowrap}
.share-list{overflow:auto;flex:1;min-height:140px;border-block:1px solid var(--border)}
.share-row{border-bottom:1px solid var(--line-soft);padding:15px 10px}
.share-row.current{background:var(--accent-soft)}
.excerpt{display:grid;gap:5px}
.excerpt a{color:var(--accent-text);font:var(--font-caption)/1.6 var(--code-font)}
.empty{text-align:center;padding:72px 0}
@container(max-width:610px){
  .share-bar,.share-row,.actions,.settings{gap:8px}
  .excerpt,.summary span{flex-basis:100%}
  .settings .el-select{width:118px}
  .share-bar:has(small){flex-wrap:wrap}
}
</style>
