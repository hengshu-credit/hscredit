<script setup>
import {computed} from 'vue'
import {categoryGroupsSchema} from '../editor-context'
import {splitModeGroup,usesCategoryGroups} from '../tree-edits'
import {useFieldLabels} from '../use-field-labels'
import CodeEditor from './CodeEditor.vue'
import FieldSelect from './FieldSelect.vue'

const props=defineProps({row:Object,mode:String,fields:Array,node:Object,inline:Boolean,appendTo:Object,disabled:Boolean})
const {fieldLabel}=useFieldLabels(()=>props.fields)
const choice=computed(()=>props.row.splitMode||'manual')
const group=computed(()=>splitModeGroup(choice.value))
const manualLabel=computed(()=>props.mode==='binary'?'指定字段和阈值':'指定切点或类别组')
const canAdjustCuts=computed(()=>{
  if(!props.node||props.node.is_leaf)return false
  const original=props.fields.find(item=>item.name===props.node.split_feature||fieldLabel(item.name)===props.node.split_feature)
  return !usesCategoryGroups(props.mode,original)
})
const field=computed(()=>props.fields.find(item=>item.name===props.row.feature))
const categorical=computed(()=>usesCategoryGroups(props.mode,field.value))
const schema=computed(()=>categoryGroupsSchema(field.value))
// 树图全屏时，浮层必须挂在该全屏元素内。上方编辑列表继续使用平台默认浮层。
const dropdown=computed(()=>props.inline?{appendTo:props.appendTo,popperClass:'tree-split-options',fitInputWidth:true}:{})
</script>

<template>
  <div class="split-fields" :class="{inline}">
    <div class="mode">
      <span>分裂方式</span>
      <el-radio-group v-if="inline" :model-value="group" :disabled="disabled" aria-label="分裂方式"
                      @update:model-value="row.splitMode=$event">
        <el-radio-button value="manual">{{manualLabel}}</el-radio-button>
        <el-radio-button value="feature">指定字段自动分裂</el-radio-button>
        <el-radio-button value="auto">全字段自动择优</el-radio-button>
      </el-radio-group>
      <el-select v-else :model-value="choice" :disabled="disabled" aria-label="分裂方式" @update:model-value="row.splitMode=$event">
        <el-option value="manual" :label="manualLabel"/>
        <el-option value="feature" label="指定字段自动分裂"/>
        <el-option value="auto" label="全字段自动择优"/>
        <el-option v-if="mode==='multiway'" value="thresholds" label="调整原节点切点"/>
        <el-option v-if="mode==='multiway'" value="grow" label="继续自动生长"/>
      </el-select>
    </div>
    <el-checkbox v-if="inline&&mode==='multiway'&&group==='manual'&&(canAdjustCuts||choice==='thresholds')"
                 :model-value="choice==='thresholds'" :disabled="disabled" @update:model-value="row.splitMode=$event?'thresholds':'manual'">
      调整原节点切点
    </el-checkbox>
    <el-checkbox v-if="inline&&mode==='multiway'&&group==='auto'" :model-value="choice==='grow'" :disabled="disabled"
                 @update:model-value="row.splitMode=$event?'grow':'auto'">继续自动生长</el-checkbox>
    <div v-if="['manual','feature'].includes(choice)" class="field">
      <span>分裂字段</span>
      <el-select v-if="inline" v-bind="dropdown" v-model="row.feature" :disabled="disabled" filterable default-first-option
                 aria-label="分裂字段" placeholder="选择或搜索字段" :title="fieldLabel(row.feature)">
        <el-option v-for="item in fields" :key="item.name" :value="item.name" :label="fieldLabel(item.name)" :title="fieldLabel(item.name)"/>
      </el-select>
      <FieldSelect v-else v-model="row.feature" :fields="fields" label="分裂字段"/>
    </div>
    <div v-if="choice==='manual'&&categorical" class="condition">
      <span>类别组</span>
      <el-input v-if="inline" v-model="row.categories" type="textarea" :rows="3" resize="none" :disabled="disabled"
                aria-label="类别组" placeholder='[["A"],["B","C"]]'/>
      <CodeEditor v-else v-model="row.categories" :schema="schema" label="类别组" :rows="1" placeholder='[["A"],["B","C"]]'/>
    </div>
    <label v-else-if="['manual','thresholds'].includes(choice)" class="condition">
      <span>分裂阈值</span>
      <el-input v-model="row.values" :disabled="disabled" aria-label="分裂阈值"
                :placeholder="mode==='binary'?'例如 35':row.missing==='separate'?'逗号分隔，留空仅区分缺失与非缺失':'按递增顺序填写，例如 28, 36'"/>
    </label>
    <p v-if="inline&&choice==='feature'" class="mode-note muted">自动确定所选字段的分裂条件。</p>
    <p v-if="inline&&choice==='auto'" class="mode-note muted">在 {{fields.length}} 个分析字段中自动选择字段和分裂条件。</p>
    <p v-if="inline&&choice==='grow'" class="mode-note muted">保留已有分支，按当前训练参数继续分裂下方的叶节点。</p>
    <template v-if="mode==='multiway'&&choice!=='grow'">
      <div class="missing">
        <span>缺失处理</span>
        <el-select v-bind="dropdown" :model-value="row.missing||'default'" :disabled="disabled" aria-label="缺失处理" @update:model-value="row.missing=$event">
          <el-option value="default" label="沿用默认"/>
          <el-option value="separate" label="独立分支"/>
          <el-option value="learn" label="自动合并"/>
          <el-option value="branch" label="指定分支"/>
        </el-select>
      </div>
      <label v-if="row.missing==='branch'" class="branch-index">
        <span>分支序号</span>
        <el-input-number v-model="row.missingBranch" :disabled="disabled" :min="0" :precision="0" :controls="false" placeholder="从 0 起" aria-label="缺失分支序号"/>
      </label>
      <el-checkbox v-model="row.grow" :disabled="disabled">分裂后继续生长</el-checkbox>
    </template>
  </div>
</template>

<style scoped>
.split-fields{display:contents}
.mode,.field,.condition,.missing,.branch-index{display:flex;align-items:center;gap:8px;min-width:0;white-space:nowrap}
.split-fields>*>span{flex:none}
.field,.condition{flex:1 1 260px}
.field :deep(.field-trigger),.condition :deep(.code-editor),.condition .el-input{flex:1;min-width:0}
.mode .el-select{width:180px}
.missing .el-select{width:140px}
.branch-index .el-input-number{width:78px}
.split-fields.inline{display:grid;gap:10px;font-size:var(--font-body)}
.inline>div,.inline>label:not(.el-checkbox){display:grid;grid-template-columns:4em minmax(0,1fr)}
.inline .el-select,.inline .el-input-number{width:100%}
.inline .el-checkbox{margin:0 0 0 calc(4em + 8px);height:auto}
.inline .mode-note{margin:0 0 0 calc(4 * var(--font-body) + 8px)}
.inline .el-radio-group{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));width:100%}
.inline .el-radio-button :deep(.el-radio-button__inner){width:100%;height:100%;padding:4px 2px;white-space:normal;line-height:1.35;font-size:var(--font-caption)}
</style>
