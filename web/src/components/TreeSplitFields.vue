<script setup>
import {computed} from 'vue'
import {MoreFilled} from '@element-plus/icons-vue'
import {categoryGroupsSchema} from '../editor-context'
import {setTreeSeparation,setTreeSplitInput,splitModeGroup,treeSeparation,treeSplitChoice,usesCategoryGroups} from '../tree-edits'
import {useFieldLabels} from '../use-field-labels'
import CodeEditor from './CodeEditor.vue'
import FieldSelect from './FieldSelect.vue'

const props=defineProps({row:Object,mode:String,fields:Array,inline:Boolean,part:String,appendTo:Object,disabled:Boolean})
const editorHeight=defineModel('editorHeight',{type:Number,default:null})
const {fieldLabel}=useFieldLabels(()=>props.fields)
const choice=computed(()=>treeSplitChoice(props.row,props.mode))
const group=computed(()=>splitModeGroup(choice.value))
const manualLabel=computed(()=>props.mode==='binary'?'指定字段和阈值':'指定切点或类别组')
const missingLabel='仅按缺失与非缺失分裂'
const field=computed(()=>props.fields.find(item=>item.name===props.row.feature))
const categorical=computed(()=>choice.value==='manual'&&usesCategoryGroups(props.mode,field.value))
const schema=computed(()=>categoryGroupsSchema(field.value))
const cutsSchema={type:'array',description:'末尾 null 单独成箱，前置或中间 null 指定合并箱。无标记时由开关决定。',uniqueItems:true,items:{type:['number','null']}}
const separation=computed(()=>treeSeparation(props.row,!!categorical.value))
// 不把上一字段的缺失位置或切点带到另一个字段，切回来时保留已输入的内容。
const fieldInputs=new Map()
function chooseField(feature){
  const row=props.row
  if(props.mode==='multiway'&&row.feature!==feature){
    fieldInputs.set(row.feature,{values:row.values,categories:row.categories,missing:row.missing,missingBranch:row.missingBranch})
    Object.assign(row,fieldInputs.get(feature)??{values:'',categories:'',missing:row.missing==='learn'?'learn':'bins',missingBranch:null})
  }
  row.feature=feature
}
function input(key){
  if(props.row.splitMode==='missing')return '[null]'
  if(key==='values'&&props.row.values==='[]'&&props.row.missing==='separate')return '[null]'
  return props.row[key]
}
</script>

<template>
  <div class="split-fields" :class="{inline}">
    <div v-if="inline||part==='mode'" class="mode">
      <span v-if="inline">分裂方式</span>
      <el-radio-group v-if="inline" :model-value="group" :disabled="disabled" aria-label="分裂方式"
                      @update:model-value="row.splitMode=$event">
        <el-radio-button value="manual" :title="manualLabel">{{mode==='binary'?'手填阈值':'手动分裂'}}</el-radio-button>
        <el-radio-button v-if="mode==='binary'" value="missing" :title="missingLabel">区分缺失</el-radio-button>
        <el-radio-button value="feature" title="指定字段自动分裂">指定字段</el-radio-button>
        <el-radio-button value="auto" title="全字段自动择优">自动择优</el-radio-button>
      </el-radio-group>
      <el-select v-else :model-value="choice" :disabled="disabled" aria-label="分裂方式" @update:model-value="row.splitMode=$event">
        <el-option value="manual" :label="manualLabel"/>
        <el-option v-if="mode==='binary'" value="missing" :label="missingLabel"/>
        <el-option value="feature" label="指定字段自动分裂"/>
        <el-option value="auto" label="全字段自动择优"/>
        <el-option v-if="mode==='multiway'" value="thresholds" label="调整原节点切点"/>
        <el-option v-if="mode==='multiway'" value="grow" label="继续自动生长"/>
      </el-select>
    </div>
    <div v-if="(inline||part==='field')&&['manual','feature','missing'].includes(choice)" class="field">
      <span v-if="inline">分裂字段</span>
      <FieldSelect :model-value="row.feature" @update:model-value="chooseField" :fields="fields" label="分裂字段" :disabled="disabled"
                   :append-to="appendTo" :title="fieldLabel(row.feature)||'打开内容选择器'">
        <template #suffix><el-icon aria-hidden="true"><MoreFilled/></el-icon></template>
      </FieldSelect>
    </div>
    <div v-if="(inline||part==='condition')&&categorical" class="condition">
      <span v-if="inline">类别组</span>
      <CodeEditor :model-value="input('categories')" @update:model-value="setTreeSplitInput(row,'categories',$event)"
                  v-model:resize-height="editorHeight" :schema="schema" label="类别组"
                  :rows="inline?4:1" :auto-height="!inline" compact :disabled="disabled" placeholder='[["A"],["B","C"]]'/>
    </div>
    <div v-else-if="(inline||part==='condition')&&['manual','thresholds'].includes(choice)" class="condition">
      <span v-if="inline">分裂阈值</span>
      <CodeEditor v-if="mode==='multiway'" :model-value="input('values')" @update:model-value="setTreeSplitInput(row,'values',$event)" v-model:resize-height="editorHeight"
                  label="分裂阈值" language="json" :schema="cutsSchema" :disabled="disabled" :rows="inline?4:1" :auto-height="!inline" compact
                  placeholder="[null] 只区分缺失，末尾 null 单独成箱，前置或中间 null 指定合并箱。"/>
      <el-input v-else v-model="row.values" :disabled="disabled" aria-label="分裂阈值" placeholder="例如 35"/>
    </div>
    <p v-if="inline&&choice==='missing'" class="mode-note muted">左支为非缺失，右支为缺失。点击子节点可继续分裂。</p>
    <p v-if="inline&&choice==='feature'" class="mode-note muted">自动确定所选字段的分裂条件。</p>
    <p v-if="inline&&choice==='auto'" class="mode-note muted">在 {{fields.length}} 个分析字段中自动选择字段和分裂条件。</p>
    <p v-if="inline&&choice==='grow'" class="mode-note muted">保留已有分支，按当前训练参数继续分裂下方的叶节点。</p>
    <div v-if="mode==='multiway'&&choice!=='grow'" class="split-switches">
      <div v-if="inline||part==='grow'" class="continue-split" title="按当前训练参数，从新产生的子节点继续自动分裂">
        <span v-if="inline">继续分裂</span>
        <el-switch v-model="row.grow" :disabled="disabled" aria-label="继续分裂"/>
      </div>
      <div v-if="inline||part==='separate'" class="separate-missing" title="关闭后自动合并，当前节点没有缺失样本时走最左分支">
        <span v-if="inline">缺失值单独一箱</span>
        <el-switch :model-value="separation.enabled" :disabled="disabled||separation.fixed" aria-label="缺失值单独一箱"
                   @update:model-value="setTreeSeparation(row,!!categorical,$event)"/>
      </div>
    </div>
  </div>
</template>

<style scoped>
.split-fields,.split-switches{display:contents}
.mode,.field,.condition,.continue-split,.separate-missing{display:flex;align-items:center;gap:8px;min-width:0;white-space:nowrap}
.split-fields>*>span{flex:none}
.field,.condition{flex:1 1 260px}
.field :deep(.field-trigger),.condition :deep(.code-editor),.condition .el-input{flex:1;min-width:0}
.mode .el-select{width:100%}
.split-fields:not(.inline) .field :deep(.selected-names){max-height:none}
.split-fields:not(.inline) :is(.continue-split,.separate-missing){justify-content:center}
.split-fields:not(.inline) .condition{white-space:normal}
.split-fields.inline{display:grid;gap:10px;font-size:var(--font-body)}
.inline>div{display:grid;grid-template-columns:4em minmax(0,1fr)}
.inline>.split-switches{display:flex;flex-wrap:wrap;gap:8px 28px;align-items:center}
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
