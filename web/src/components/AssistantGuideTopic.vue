<script setup>
import {ElMessage} from 'element-plus'
import {CopyDocument} from '@element-plus/icons-vue'

defineProps({topic:Object,page:String})
async function copy(text){
  try{await navigator.clipboard.writeText(text);ElMessage.success('已复制')}
  catch{ElMessage.error('请选中示例内容后手动复制')}
}
</script>

<template>
  <article class="guide-topic">
    <h3>{{topic.title}}<small>{{page}}</small></h3>
    <dl>
      <dt>是什么</dt><dd>{{topic.what}}</dd>
      <dt>为什么</dt><dd>{{topic.why}}</dd>
      <dt>怎么做</dt>
      <dd><ol><li v-for="(step,i) in topic.steps" :key="i">{{step}}</li></ol></dd>
    </dl>
    <div class="demo">
      <strong>示例</strong>
      <p>{{topic.demo}}</p>
      <div class="actions">
        <el-button link :icon="CopyDocument" @click="copy(topic.demo)">复制示例</el-button>
        <slot/>
      </div>
    </div>
    <div v-if="topic.api?.length" class="apis">
      <span class="muted">Python 接口</span>
      <code v-for="name in topic.api" :key="name">{{name}}</code>
    </div>
    <details v-if="topic.python">
      <summary>Python 示例</summary>
      <pre><code>{{topic.python}}</code></pre>
      <el-button link :icon="CopyDocument" @click="copy(topic.python)">复制代码</el-button>
    </details>
  </article>
</template>

<style scoped>
.guide-topic{max-width:48em;overflow-wrap:anywhere;line-height:1.75}
h3,.actions,.apis{display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px}
h3{margin:0}
small{font-weight:400;font-size:var(--font-caption);color:var(--muted)}
dl{display:grid;grid-template-columns:auto minmax(0,1fr);gap:12px;margin:16px 0}
dt{font-weight:600}
dd,ol{margin:0}
ol{padding-left:1.4em}
li+li{margin-top:4px}
li::marker,.demo strong,summary{color:var(--accent-text)}
.demo{padding:10px 14px;background:var(--soft);border-left:3px solid var(--accent)}
.demo p{margin:2px 0 8px;white-space:pre-wrap}
.actions :deep(.el-button){margin:0;font-size:var(--font-caption)}
.apis,details{margin-top:12px}
summary{cursor:pointer}
pre{white-space:pre;overflow:auto;background:var(--soft);padding:12px;margin:6px 0}
code{font-family:var(--code-font);font-size:var(--font-caption)}
</style>
