<script setup>
import {computed,ref} from 'vue'
import {ArrowDown,ArrowRight,EditPen} from '@element-plus/icons-vue'
import AssistantShareText from './AssistantShareText.vue'

const props=defineProps({rows:{type:Array,required:true},readonly:Boolean})
const selected=computed(()=>props.rows.filter(row=>row.included).length)
const detail=event=>event.text&&!['question','answer','message','error'].includes(event.kind)
const open=ref(new Set()),editing=ref(-1)
const allOpen=computed(()=>props.rows.every(({event},i)=>!detail(event)||open.value.has(i)))
const hasDetails=computed(()=>props.rows.some(({event})=>detail(event)))
function toggleAll(){
  open.value=allOpen.value?new Set():new Set(props.rows.map((_,i)=>i))
}
function toggle(i){
  if(open.value.has(i))open.value.delete(i)
  else open.value.add(i)
}
function selectAll(value){
  for(const row of props.rows)row.included=value
}
function edit(i){
  editing.value=editing.value===i?-1:i
  open.value.add(i)
}
const stamp=time=>new Date(time).toLocaleTimeString('zh-CN',{hour12:false})
</script>

<template>
  <section class="process" aria-label="会话过程">
    <div class="tools">
      <el-checkbox v-if="!readonly" :model-value="selected===rows.length" :indeterminate="selected>0&&selected<rows.length"
        @change="selectAll">全选</el-checkbox>
      <strong>{{readonly?'会话过程':'已选择'}} {{selected}}{{readonly?'':' / '+rows.length}} 项</strong>
      <el-button v-if="hasDetails" link type="primary" @click="toggleAll">{{allOpen?'收起详情':'展开全部详情'}}</el-button>
    </div>
    <ol>
      <li v-for="(row,i) in rows" :key="i" :class="[row.event.kind,{excluded:!row.included}]">
        <div class="caption">
          <el-checkbox v-if="!readonly" v-model="row.included" :aria-label="'分享第 '+(i+1)+' 项 '+row.event.title"/>
          <button v-if="detail(row.event)&&editing!==i" type="button" class="expand" :aria-expanded="open.has(i)" @click="toggle(i)">
            <el-icon><ArrowDown v-if="open.has(i)"/><ArrowRight v-else/></el-icon>{{row.event.title}}
          </button>
          <strong v-else>{{row.event.title}}</strong>
          <time v-if="row.event.time!=null">{{stamp(row.event.time)}}</time>
          <el-button v-if="!readonly" link :icon="editing===i?undefined:EditPen" :disabled="!row.included"
            :aria-label="(editing===i?'完成':'编辑')+'第 '+(i+1)+' 项'" @click="edit(i)">{{editing===i?'完成':''}}</el-button>
        </div>
        <div v-if="editing===i&&!readonly" class="editor">
          <el-input v-model="row.event.title" aria-label="步骤标题" maxlength="160" :disabled="!row.included"/>
          <el-input v-model="row.event.text" type="textarea" :autosize="{minRows:2,maxRows:10}" aria-label="步骤内容" :disabled="!row.included"/>
        </div>
        <AssistantShareText v-else-if="row.event.text&&row.event.kind==='answer'" class="body" :text="row.event.text"/>
        <div v-else-if="row.event.text&&(!detail(row.event)||open.has(i))" class="body">{{row.event.text}}</div>
      </li>
      <li v-if="!rows.length">当前会话暂无可分享的记录</li>
    </ol>
  </section>
</template>

<style scoped>
.process{display:flex;flex-direction:column;flex:1;min-height:145px;border:1px solid var(--border);container-type:inline-size}
.tools,.caption,.expand{display:flex;align-items:center;gap:8px}
.tools{padding:4px 12px;background:var(--soft);border-bottom:1px solid var(--border);min-height:36px}
.tools strong,.caption time{color:var(--muted);font-weight:400;font-size:var(--font-caption)}
.tools .el-button,.caption time{margin-left:auto;white-space:nowrap}
ol{min-height:0;overflow:auto;padding:0 12px;margin:0;list-style:none;overscroll-behavior:contain}
li{padding:7px 0;border-bottom:1px solid var(--line-soft);overflow-wrap:anywhere}
li:last-child{border:none}
.caption{min-height:26px}
.caption strong,.expand{min-width:0;flex:1;text-align:left;font-size:var(--font-body);font-weight:500}
.caption .el-checkbox{height:auto}
.expand{padding:0;border:0;background:none;color:inherit;font-family:inherit;overflow-wrap:anywhere;cursor:pointer}
.expand:hover,.question strong,.answer strong{color:var(--accent-text)}
.body,.editor{margin:4px 0 6px 22px;line-height:1.65;white-space:pre-wrap;user-select:text}
.editor{display:grid;gap:6px}
.tool .body,.result .body{padding:10px;background:var(--soft);font:var(--font-caption)/1.6 var(--code-font)}
.step,.finish{color:var(--muted)}
.retry,.error{color:var(--danger)}
.excluded :is(.body,strong,.expand,time){opacity:.5;text-decoration:line-through}
@container(max-width:470px){.caption time{display:none}.tools{gap:6px}.body,.editor{margin-left:0}}
</style>
