<script setup>
import {computed} from 'vue'
import notebookUrl from '../../../examples/flow_canvas_operators.ipynb?url'
import {inputPorts,outputPorts,graphLabels} from '../flow-graph'
const props=defineProps({node:Object,catalog:Object,graph:Object})
const spec=computed(()=>props.catalog[props.node.op])
const inputs=computed(()=>inputPorts(props.node,props.catalog,props.graph))
const outputs=computed(()=>outputPorts(props.node,props.catalog,props.graph))
</script>
<template>
  <details v-if="spec.guide" class="operator-guide">
    <summary class="flow-section-title">使用说明与示例</summary>
    <p>{{spec.guide.purpose}}</p>
    <dl>
      <dt>接入</dt><dd>{{inputs.map(p=>p.label||p.id).join('、')||'无上游端口'}}</dd>
      <dt>输出</dt><dd>{{outputs.map(p=>p.label+' · '+(graphLabels[p.type]||p.type)).join('、')}}</dd>
      <template v-if="spec.implementation_api?.length">
        <dt>底层 API</dt><dd><code v-for="api in spec.implementation_api" :key="api" class="operator-api">{{api}}</code></dd>
      </template>
    </dl>
    <p>{{spec.guide.usage}}</p>
    <pre aria-label="算子使用示例"><code>{{spec.guide.example}}</code></pre>
    <a :href="notebookUrl" download="flow_canvas_operators.ipynb">下载示例 Notebook（含输入数据准备）</a>
  </details>
</template>
<style scoped>
.operator-guide{margin-block:10px;padding-top:8px;border-top:1px solid var(--line-soft);font-size:var(--font-body)}
.operator-guide summary{cursor:pointer}
.operator-guide dl{display:grid;grid-template-columns:auto 1fr;gap:4px 10px}.operator-guide dt{color:var(--muted)}.operator-guide dd{margin:0}.operator-api{display:block;overflow-wrap:anywhere}.operator-guide p{margin:8px 0;line-height:1.6}.operator-guide pre{margin:8px 0;overflow:auto;padding:8px;background:var(--soft);font:var(--font-caption)/1.55 var(--code-font);text-align:left}
</style>
