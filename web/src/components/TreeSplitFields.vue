<script setup>
import {computed} from 'vue'
import {MoreFilled} from '@element-plus/icons-vue'
import {categoryGroupsSchema} from '../editor-context'
import {splitModeGroup,usesCategoryGroups} from '../tree-edits'
import {useFieldLabels} from '../use-field-labels'
import CodeEditor from './CodeEditor.vue'
import FieldSelect from './FieldSelect.vue'

const props=defineProps({row:Object,mode:String,fields:Array,inline:Boolean,appendTo:Object,disabled:Boolean})
const editorHeight=defineModel('editorHeight',{type:Number,default:null})
const {fieldLabel}=useFieldLabels(()=>props.fields)
const choice=computed(()=>props.row.splitMode||'manual')
const group=computed(()=>splitModeGroup(choice.value))
const manualLabel=computed(()=>props.mode==='binary'?'指定字段和阈值':'指定切点或类别组')
const missingLabel='仅按缺失与非缺失分裂'
const field=computed(()=>props.fields.find(item=>item.name===props.row.feature))
const categorical=computed(()=>usesCategoryGroups(props.mode,field.value))
const schema=computed(()=>categoryGroupsSchema(field.value))
const cutsSchema={type:'array',description:'递增的数值切点，可用一个 null 指定缺失值所在分支',uniqueItems:true,items:{type:['number','null']}}
</script>

<template>
  <div class="split-fields" :class="{inline}">
    <div class="mode">
      <span>分裂方式</span>
      <el-radio-group v-if="inline" :model-value="group" :disabled="disabled" aria-label="分裂方式"
                      @update:model-value="row.splitMode=$event">
        <el-radio-button value="manual" :title="manualLabel">{{mode==='binary'?'手填阈值':'手动分裂'}}</el-radio-button>
        <el-radio-button value="missing" :title="missingLabel">区分缺失</el-radio-button>
        <el-radio-button value="feature" title="指定字段自动分裂">指定字段</el-radio-button>
        <el-radio-button value="auto" title="全字段自动择优">自动择优</el-radio-button>
      </el-radio-group>
      <el-select v-else :model-value="choice" :disabled="disabled" aria-label="分裂方式" @update:model-value="row.splitMode=$event">
        <el-option value="manual" :label="manualLabel"/>
        <el-option value="missing" :label="missingLabel"/>
        <el-option value="feature" label="指定字段自动分裂"/>
        <el-option value="auto" label="全字段自动择优"/>
        <el-option v-if="mode==='multiway'" value="thresholds" label="调整原节点切点"/>
        <el-option v-if="mode==='multiway'" value="grow" label="继续自动生长"/>
      </el-select>
    </div>
    <div v-if="['manual','feature','missing'].includes(choice)" class="field">
      <span>分裂字段</span>
      <FieldSelect v-model="row.feature" :fields="fields" label="分裂字段" :disabled="disabled"
                   :append-to="appendTo" :title="fieldLabel(row.feature)||'打开内容选择器'">
        <template #suffix><el-icon aria-hidden="true"><MoreFilled/></el-icon></template>
      </FieldSelect>
    </div>
    <div v-if="choice==='manual'&&categorical" class="condition">
      <span>类别组</span>
      <CodeEditor v-model="row.categories" v-model:resize-height="editorHeight" :schema="schema" label="类别组"
                  :rows="inline?4:2" compact :disabled="disabled" placeholder='[["A"],["B","C"]]'/>
    </div>
    <div v-else-if="['manual','thresholds'].includes(choice)" class="condition">
      <span>分裂阈值</span>
      <CodeEditor v-if="mode==='multiway'" v-model="row.values" v-model:resize-height="editorHeight"
                  label="分裂阈值" language="json" :schema="cutsSchema" :disabled="disabled" :rows="inline?4:2" compact
                  placeholder="例如 [28, 36]。可用 [28, null, 36] 将缺失值并入中间分支。"/>
      <el-input v-else v-model="row.values" :disabled="disabled" aria-label="分裂阈值" placeholder="例如 35"/>
    </div>
    <p v-if="inline&&choice==='missing'" class="mode-note muted">左支为非缺失，右支为缺失。点击子节点可继续分裂。</p>
    <p v-if="inline&&choice==='feature'" class="mode-note muted">自动确定所选字段的分裂条件。</p>
    <p v-if="inline&&choice==='auto'" class="mode-note muted">在 {{fields.length}} 个分析字段中自动选择字段和分裂条件。</p>
    <p v-if="inline&&choice==='grow'" class="mode-note muted">保留已有分支，按当前训练参数继续分裂下方的叶节点。</p>
    <template v-if="!inline&&mode==='multiway'&&!['grow','missing'].includes(choice)">
      <div class="missing-row">
        <div class="missing">
          <span>缺失处理</span>
          <el-select :model-value="row.missing||'default'" :disabled="disabled" aria-label="缺失处理" @update:model-value="row.missing=$event">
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
      </div>
    </template>
    <div v-if="mode==='multiway'&&choice!=='grow'" class="continue-split" title="按当前训练参数，从新产生的子节点继续自动分裂">
      <span>继续分裂</span>
      <el-switch v-model="row.grow" :disabled="disabled" aria-label="继续分裂"/>
    </div>
  </div>
</template>

<style scoped>
.split-fields,.missing-row{display:contents}
.mode,.field,.condition,.missing,.branch-index,.continue-split{display:flex;align-items:center;gap:8px;min-width:0;white-space:nowrap}
.split-fields>*>span{flex:none}
.field,.condition{flex:1 1 260px}
.field :deep(.field-trigger),.condition :deep(.code-editor),.condition .el-input{flex:1;min-width:0}
.mode .el-select{width:180px}
.missing .el-select{width:140px}
.branch-index .el-input-number{width:78px}
.split-fields.inline{display:grid;gap:10px;font-size:var(--font-body)}
.inline>div{display:grid;grid-template-columns:4em minmax(0,1fr)}
.field :deep(.field-trigger.has-fields){padding-right:10px}
.inline .field :deep(.selected-names){white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.inline .el-switch{justify-self:start;height:20px}
.inline .condition :deep(.code-editor){white-space:normal}
.inline .mode-note{margin:0 0 0 calc(4 * var(--font-body) + 8px)}
.inline .el-radio-group{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(0,1fr);width:100%}
.inline .el-radio-button :deep(.el-radio-button__inner){width:100%;height:100%;padding:4px 2px;white-space:nowrap;line-height:1.35;font-size:var(--font-body)}
@media(max-width:395px){
  .inline>.mode{grid-template-columns:minmax(0,1fr)}
  .inline>.mode>span{display:none}
}
</style>
