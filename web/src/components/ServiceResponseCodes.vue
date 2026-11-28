<script setup>
import {computed, onMounted, onScopeDispose, ref} from 'vue'
import {api} from '../api'

const props=defineProps({rows:Array})
const catalog=ref([]), error=ref('')
const codes=computed(()=>props.rows||catalog.value)
const controller=new AbortController()
async function load(){
  error.value=''
  try{catalog.value=await api('/services/response-codes',{signal:controller.signal})}
  catch(e){if(!controller.signal.aborted)error.value=e.message}
}
onMounted(()=>{if(!props.rows)load()})
onScopeDispose(()=>controller.abort())
</script>
<template>
  <p v-if="error" role="alert">{{error}} <el-button link @click="load">重新读取</el-button></p>
  <p v-else-if="!codes.length" class="muted" role="status">正在读取响应码表…</p>
  <div v-else class="response-codes">
    <table aria-label="响应码表">
      <thead><tr><th scope="col">code</th><th scope="col">message</th><th scope="col">HTTP 状态</th><th scope="col">说明</th></tr></thead>
      <tbody><tr v-for="row in codes" :key="row.code">
        <td><code>{{row.code}}</code></td><td>{{row.message}}</td><td>{{row.http_status}}</td><td>{{row.description}}</td>
      </tr></tbody>
    </table>
  </div>
</template>
<style scoped>
.response-codes{overflow-x:auto}
.response-codes table{width:100%;min-width:490px;border-collapse:collapse;font-size:var(--font-body);text-align:left}
.response-codes :is(th,td){padding:6px 10px;border-bottom:1px solid var(--line-soft);vertical-align:top}
.response-codes th{background:var(--soft)}
.response-codes :is(th,td):nth-child(-n+3){white-space:nowrap}
.response-codes code{font-family:var(--code-font);color:var(--accent-text)}
</style>
