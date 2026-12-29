<script setup>
import {computed,onBeforeUnmount,ref} from 'vue'
import {referencePages,referenceTabs} from '../assistant-navigation'

const props=defineProps({menus:Array,source:String,recent:Array})
const mode=ref('pages')
const groups=computed(()=>mode.value==='pages'?referencePages(props.menus,props.source,props.recent):referenceTabs(props.menus,props.source))
const visible=ref(false),picking=ref(false)
let resolvePage,selected
function choose({hash,tab}){
  selected={hash,tab}
  visible.value=false
}
function closed(){
  resolvePage?.(selected)
  resolvePage=null
}
function open(method){
  picking.value=method==='pick'
  mode.value='pages'
  selected=''
  visible.value=true
  // 对话框完全关闭后再切换业务页，避免采集到弹窗或被遮罩遮住的内容。
  return new Promise(resolve=>{resolvePage=resolve})
}
defineExpose({open})
onBeforeUnmount(()=>resolvePage?.(null))
</script>

<template>
  <el-dialog v-model="visible" :title="picking?'选择点选页面':'引用页面'" width="680px" class="assistant-pages-dialog" align-center append-to-body @closed="closed">
    <div class="reference-pages" :class="{'is-tabs':mode==='tabs'}">
      <el-radio-group v-model="mode" aria-label="选择来源">
        <el-radio-button value="pages">页面</el-radio-button>
        <el-radio-button value="tabs">页签</el-radio-button>
      </el-radio-group>
      <p class="muted">{{picking?'指向要引用的元素，按 ↑ 或 ↓ 切换父子层级。单击或按 Enter 引用，拖框可多选，按 Esc 取消。':'选择要加入草稿的页面或页签。点击引用标签可预览，确认后再发送。'}}</p>
      <section v-for="group in groups" :key="group.name" role="group" :aria-label="group.name">
        <h3>{{group.name}}</h3>
        <div class="pages">
          <button v-for="item in group.items" :key="item.hash+':'+(item.tab||'')" type="button" :aria-label="item.name"
            :aria-current="item.current?'page':undefined" @click="choose(item)">
            <el-icon><component :is="item.icon"/></el-icon>
            <span>{{item.name}}<small v-if="item.detail">{{item.detail}}</small></span>
            <small v-if="item.current">当前</small>
          </button>
        </div>
      </section>
    </div>
    <template #footer>
      <el-button @click="visible=false">取消</el-button>
      <WindowResizeHandle/>
    </template>
  </el-dialog>
</template>

<style scoped>
:global(.assistant-pages-dialog.el-dialog){height:min(660px,85dvh)}
.reference-pages p{margin:12px 0 0}
h3{margin:18px 0 8px;font-size:var(--font-body)}
.pages{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(180px,100%),1fr));gap:8px}
.is-tabs h3{margin:10px 0 6px}
.is-tabs .pages{grid-template-columns:repeat(auto-fit,minmax(min(146px,100%),1fr));gap:6px}
.is-tabs button{padding:6px 8px;gap:6px}
button{display:flex;align-items:center;gap:10px;padding:12px;background:var(--surface);color:var(--text);border:1px solid var(--border);border-radius:var(--radius);text-align:left;font:inherit}
button:hover,button:focus-visible,button[aria-current]{background:var(--accent-soft);border-color:var(--accent);color:var(--accent-text)}
.el-icon{font-size:17px;color:var(--accent-text)}
small{font-size:var(--font-caption);margin-left:auto}
span small{display:block;color:var(--muted);margin-top:3px}
</style>
