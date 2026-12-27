<script setup>
import {computed} from 'vue'
import {Plus,Right} from '@element-plus/icons-vue'
import {expectedOutput,nodeName,outputPaths} from '../flow-results'

const props=defineProps({node:Object,catalog:Object,graph:Object,preview:Boolean,outputs:Object})
const emit=defineEmits(['next','locate'])
const paths=computed(()=>outputPaths(props.node,props.graph,props.catalog))
</script>
<template>
  <section class="flow-paths">
    <h4>输出去向</h4>
    <p>{{expectedOutput(node,catalog[node.op])}}</p>
    <div v-for="path in paths" :key="path.id" class="flow-path">
      <strong>{{path.label==='输出'||path.label===path.kind?path.kind:path.label+' · '+path.kind}}</strong>
      <template v-if="!preview">
        <button v-for="target in path.linked" :key="target.id" type="button" @click="emit('locate',target.id)">
          <el-icon><Right/></el-icon>{{nodeName(target,catalog)}}{{outputs?.[target.id]?' · 查看结果':''}}
        </button>
        <div v-if="path.suggestions.length" class="suggestions">
          <el-button v-for="item in path.suggestions" :key="item.op" size="small" :icon="Plus" plain @click="emit('next',node.id,item.op,path.id,item.slot)">{{item.label}}</el-button>
        </div>
      </template>
    </div>
    <p v-if="!preview&&paths.some(p=>p.suggestions.some(s=>s.op==='comparison_report'))" class="muted">跨样本对比还需连接带标签的评估样本。</p>
  </section>
</template>
<style scoped>
.flow-paths{line-height:1.6;overflow-wrap:anywhere}
.flow-paths h4{margin:0}
.flow-paths p{color:var(--muted);margin:4px 0 10px}
.flow-path{display:grid;gap:6px;padding:10px 0;border-top:1px solid var(--line-soft)}
.flow-path strong{font-weight:500}
.flow-path button:not(.el-button){display:flex;align-items:center;gap:6px;text-align:left;border:0;background:none;cursor:pointer;padding:0;color:var(--accent-text);font:inherit}
.suggestions{display:flex;flex-wrap:wrap;gap:6px}
.suggestions .el-button{margin:0}
</style>
