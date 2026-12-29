<script setup>
import {computed} from 'vue'
import {parseShareText,ShareInline} from '../assistant-share-text'

const props=defineProps({text:{type:String,default:''}})
const blocks=computed(()=>parseShareText(props.text))
</script>

<template>
  <div class="share-text">
    <template v-for="(block,i) in blocks" :key="i">
      <pre v-if="block.type==='code'"><code>{{block.text}}</code></pre>
      <div v-else-if="block.type==='table'" class="share-grid" role="region" aria-label="会话表格" tabindex="0">
        <table>
          <thead><tr>
            <th v-for="(cell,j) in block.header" :key="j" scope="col" :style="{textAlign:block.align[j]}"><ShareInline :text="cell"/></th>
          </tr></thead>
          <tbody>
            <tr v-for="(row,k) in block.rows" :key="k">
              <td v-for="(cell,j) in row" :key="j" :style="{textAlign:block.align[j]}"><ShareInline :text="cell"/></td>
            </tr>
          </tbody>
        </table>
      </div>
      <p v-else><ShareInline :text="block.text"/></p>
    </template>
  </div>
</template>

<style scoped>
.share-text{min-width:0;max-width:100%;line-height:1.7;white-space:normal;overflow-wrap:anywhere;user-select:text}
.share-text>*{margin:0}
.share-text>*+*{margin-top:12px}
p,pre{white-space:pre-wrap;tab-size:4;unicode-bidi:plaintext}
pre,.share-grid{box-sizing:border-box;max-width:100%;overflow:auto;border:1px solid var(--border);border-radius:var(--radius)}
pre{padding:12px;background:var(--soft);color:var(--text)}
.share-text :deep(code){font:0.94em/1.65 var(--code-font,monospace);overflow-wrap:anywhere}
.share-text :deep(:is(p,th,td) code){padding:1px 4px;background:var(--soft);border-radius:var(--radius)}
.share-grid{background:var(--surface);color:var(--text)}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:6px 10px;white-space:nowrap}
th{background:var(--table-head,var(--soft))}
td{border-top:1px solid var(--line-soft)}
@media print{.share-grid{overflow:visible}td,th{white-space:normal;padding:4px}}
</style>
