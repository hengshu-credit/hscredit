<script setup>
import {computed,ref} from 'vue'
import CodeEditor from './CodeEditor.vue'
import {useFieldLabels} from '../use-field-labels'
const {fieldLabel}=useFieldLabels()
const search=ref('')

const props=defineProps({media:{type:Object,required:true},example:Object,caption:String,method:String})
const fields=computed(()=>{
  const rows=[]
  function visit(schema,path='',depth=0){
    for(const [name,field] of Object.entries(schema?.properties||{})){
      const method=field['x-method']
      if(method && props.method!=='all' && props.method!==method)continue
      const full=path+name
      const type=Array.isArray(field.type)?field.type.join(' | '):field.type||'任意'
      const bounds=field.minItems!=null ? `（${field.minItems}–${field.maxItems} 条）` : ''
      const label=path==='records[].'?fieldLabel(name):name
      rows.push({name,label,path:full,depth,type,required:method||schema.required?.includes(name)?'是':'否',
        description:(field.description||field.title||'')+bounds})
      if(field.items)visit(field.items,full+'[].',depth+1)
      else visit(field,full+'.',depth+1)
    }
  }
  visit(props.media.schema)
  const query=search.value.trim().toLowerCase()
  return query?rows.filter(row=>row.label.toLowerCase().includes(query)):rows
})
</script>
<template>
  <div class="payload">
    <div class="fields"><el-input v-model="search" placeholder="搜索字段名或中文名称" aria-label="搜索接口字段" clearable/><table><thead><tr><th>字段</th><th>类型</th><th>必填</th><th>说明</th></tr></thead>
      <tbody><tr v-for="field in fields" :key="field.depth+'-'+field.path">
        <td :title="field.path" :style="{paddingInlineStart:(10+field.depth*14)+'px'}"><code>{{field.label}}</code></td>
        <td>{{field.type}}</td><td>{{field.required}}</td><td>{{field.description}}</td>
      </tr></tbody>
    </table><el-empty v-if="!fields.length" description="没有匹配的字段" :image-size="42"/></div>
    <div v-if="example" class="example">
      <strong>{{caption}}</strong>
      <CodeEditor :key="caption" :model-value="JSON.stringify(example,null,2)" :label="caption" read-only fill resize="none"/>
    </div>
  </div>
</template>
<style scoped>
.payload{display:grid;grid-template-columns:minmax(0,3fr) minmax(240px,2fr);border:1px solid var(--border)}
.fields,.example{min-width:0;max-height:440px;overflow:auto}.example{display:flex;flex-direction:column;min-height:260px;background:var(--soft);border-inline-start:1px solid var(--border)}
.example strong{display:block;padding:7px 12px;font-size:var(--font-caption);color:var(--muted)}
.example .code-editor{flex:1;min-height:0;border:0;border-top:1px solid var(--line-soft)}
table{width:100%;border-collapse:separate;border-spacing:0;text-align:left}
th,td{padding:7px 10px;border-bottom:1px solid var(--line-soft);vertical-align:top;overflow-wrap:anywhere}
th{position:sticky;top:0;color:var(--muted);background:var(--soft);font-size:var(--font-caption)}
td:nth-child(3){white-space:nowrap}td:first-child code{color:var(--accent-text)}
tr:last-child td{border-bottom:0}
code{font:var(--font-body)/1.6 var(--code-font);font-variation-settings:normal}
@container(max-width:760px){.payload{grid-template-columns:minmax(0,1fr)}.example{border-inline-start:0;border-top:1px solid var(--border)}}
</style>
