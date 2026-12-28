<script setup>
import {computed,ref} from 'vue'
import {referencePages} from '../assistant-navigation'

const props=defineProps({menus:Array,source:String,recent:Array})
const groups=computed(()=>referencePages(props.menus,props.source,props.recent))
const visible=ref(false),picking=ref(false)
let resolvePage,selected
function choose(hash){
  selected=hash
  visible.value=false
}
function closed(){
  resolvePage?.(selected)
  resolvePage=null
}
function open(method){
  picking.value=method==='pick'
  selected=''
  visible.value=true
  // 对话框完全关闭后再切换业务页，避免采集到弹窗或被遮罩遮住的内容。
  return new Promise(resolve=>{resolvePage=resolve})
}
defineExpose({open})
</script>

<template>
  <el-dialog v-model="visible" :title="picking?'选择点选页面':'引用页面'" width="680px" align-center append-to-body @closed="closed">
    <div class="reference-pages">
      <p class="muted">{{picking?'选择页面后，单击控件或拖框选择多个控件。按 Esc 取消。':'选择要加入草稿的页面。点击引用标签可预览，确认后再发送。'}}</p>
      <section v-for="group in groups" :key="group.name" role="group" :aria-label="group.name">
        <h3>{{group.name}}</h3>
        <div class="pages">
          <button v-for="item in group.items" :key="item.hash" type="button" :aria-label="item.name"
            :aria-current="item.current?'page':undefined" @click="choose(item.hash)">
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
.reference-pages p{margin:0}
h3{margin:18px 0 8px;font-size:var(--font-body)}
.pages{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(180px,100%),1fr));gap:8px}
button{display:flex;align-items:center;gap:10px;padding:12px;background:var(--surface);color:var(--text);border:1px solid var(--border);border-radius:var(--radius);text-align:left;font:inherit}
button:hover,button:focus-visible,button[aria-current]{background:var(--accent-soft);border-color:var(--accent);color:var(--accent-text)}
.el-icon{font-size:17px;color:var(--accent-text)}
small{font-size:var(--font-caption);margin-left:auto}
span small{display:block;color:var(--muted);margin-top:3px}
</style>
