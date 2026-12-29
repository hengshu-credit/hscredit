<script setup>
import {computed, nextTick, ref} from 'vue'
import {Rank, Plus} from '@element-plus/icons-vue'
import {categoryGroupsSchema} from '../editor-context'
import {appendTreeEdit,usesCategoryGroups} from '../tree-edits'
import CodeEditor from './CodeEditor.vue'
import FieldSelect from './FieldSelect.vue'

const props = defineProps({mode: String, fields: Array, errors: Array, pending: Boolean})
const emit = defineEmits(['apply','discard'])
const rows = defineModel({type: Array, required: true})
const expanded=ref([]),list=ref(null)
const dragged = ref(null), over = ref(null)
const groupSchemas = computed(() => new Map(props.fields
  .filter(field => usesCategoryGroups(props.mode, field))
  .map(field => [field.name, categoryGroupsSchema(field)])))

async function reveal(id) {
  expanded.value=['edits']
  await nextTick()
  const row=list.value?.querySelector('[data-edit-id="'+id+'"]')||list.value?.nextElementSibling
  row?.focus({preventScroll:true})
  row?.scrollIntoView({block:'center'})
}
defineExpose({reveal})
function move(from, to) {
  if (from < 0 || to < 0 || to >= rows.value.length || from === to) return
  const [row] = rows.value.splice(from, 1)
  rows.value.splice(to, 0, row)
}
function startDrag(event, row) {
  dragged.value = row.id
  event.dataTransfer.effectAllowed = 'move'
  event.dataTransfer.setData('text/plain', String(row.id))
}
function endDrag() {
  dragged.value = null
  over.value = null
}
function dragOver(event, id) {
  if (dragged.value === null) return
  event.preventDefault()
  over.value = id
}
function drop(index) {
  move(rows.value.findIndex(row => row.id === dragged.value), index)
  endDrag()
}
</script>

<template>
  <el-collapse v-model="expanded"><el-collapse-item name="edits" title="手工调整节点分裂与剪枝">
    <p class="muted">留空时使用自动训练的树。调整从上到下执行，节点 0 为根节点。修改前一行后，请核对后续节点编号。</p>
    <ol ref="list" class="tree-edits">
      <li v-for="(row, index) in rows" :key="row.id" :class="{target: over === row.id && dragged !== row.id}"
          :data-edit-id="row.id" tabindex="-1"
          @dragover="dragOver($event, row.id)"
          @drop.prevent="drop(index)">
        <button type="button" class="handle" draggable="true" :aria-label="`调整第 ${index + 1} 行顺序`"
                title="拖拽排序，或按上下方向键移动" @dragstart="startDrag($event, row)" @dragend="endDrag"
                @keydown.up.prevent="move(index, index - 1)" @keydown.down.prevent="move(index, index + 1)">
          <el-icon><Rank/></el-icon>{{ index + 1 }}
        </button>
        <span class="action">{{ row.action === 'split' ? '分裂' : '剪枝' }}</span>
        <label>节点编号<el-input-number v-model="row.node" aria-label="节点编号" placeholder="必填" :min="0" :precision="0" :controls="false"/></label>
        <template v-if="row.action === 'split'">
          <div class="mode">
            <span>分裂方式</span>
            <el-select :model-value="row.splitMode||'manual'" aria-label="分裂方式" @update:model-value="row.splitMode=$event">
              <el-option value="manual" :label="mode==='binary'?'指定字段和阈值':'指定切点或类别组'"/>
              <el-option value="feature" label="指定字段自动分裂"/>
              <el-option value="auto" label="全字段自动择优"/>
              <el-option v-if="mode==='multiway'" value="thresholds" label="调整原节点切点"/>
              <el-option v-if="mode==='multiway'" value="grow" label="继续自动生长"/>
            </el-select>
          </div>
          <div v-if="!row.splitMode||['manual','feature'].includes(row.splitMode)" class="field"><span>分裂字段</span><FieldSelect v-model="row.feature" :fields="fields" label="分裂字段"/></div>
          <div v-if="(!row.splitMode||row.splitMode==='manual')&&groupSchemas.has(row.feature)" class="condition">
            <span>类别组</span><CodeEditor v-model="row.categories" :schema="groupSchemas.get(row.feature)"
                label="类别组" :rows="1" placeholder='[["A"],["B","C"]]'/>
          </div>
          <label v-else-if="!row.splitMode||['manual','thresholds'].includes(row.splitMode)" class="condition">分裂阈值
            <el-input v-model="row.values" aria-label="分裂阈值" :placeholder="mode==='binary'?'例如 35':row.missing==='separate'?'逗号分隔，留空仅区分缺失与非缺失':'按递增顺序填写，例如 28, 36'"/>
          </label>
          <template v-if="mode==='multiway'&&row.splitMode!=='grow'">
            <div class="missing"><span>缺失处理</span>
              <el-select :model-value="row.missing||'default'" aria-label="缺失处理" @update:model-value="row.missing=$event">
                <el-option value="default" label="沿用默认"/>
                <el-option value="separate" label="独立分支"/>
                <el-option value="learn" label="自动合并"/>
                <el-option value="branch" label="指定分支"/>
              </el-select>
            </div>
            <label v-if="row.missing==='branch'">分支序号<el-input-number v-model="row.missingBranch" :min="0" :precision="0" :controls="false" placeholder="从 0 起" aria-label="缺失分支序号"/></label>
            <el-checkbox v-model="row.grow">分裂后继续生长</el-checkbox>
          </template>
        </template>
        <el-button class="remove" link type="danger" :aria-label="`删除第 ${index + 1} 行`" @click="rows.splice(index, 1)">删除</el-button>
        <span v-if="errors[index]&&row.node!=null" class="row-error">{{ errors[index] }}</span>
      </li>
    </ol>
    <div class="edit-actions">
      <el-button :icon="Plus" @click="appendTreeEdit(rows,'split')">添加分裂</el-button>
      <el-button :icon="Plus" @click="appendTreeEdit(rows,'prune')">添加剪枝</el-button>
      <template v-if="pending">
        <span class="muted" role="status">调整尚未应用，保留当前结果。</span>
        <el-button @click="emit('discard')">放弃调整</el-button>
        <el-button type="primary" :disabled="errors.some(Boolean)" @click="emit('apply')">应用调整</el-button>
      </template>
    </div>
  </el-collapse-item></el-collapse>
</template>

<style scoped>
.tree-edits{list-style:none;padding:0;margin:0}
.tree-edits li{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:10px 12px;margin-bottom:8px;border:1px solid var(--border);border-radius:4px}
.tree-edits li.target,.tree-edits li:focus{outline:2px solid var(--accent-text);outline-offset:-2px}
.handle{display:inline-flex;align-items:center;gap:4px;cursor:grab;color:var(--muted);background:transparent;border:0;padding:5px}
.handle:active{cursor:grabbing}
.action{font-weight:600}
.tree-edits li>label:not(.el-checkbox),.field,.condition,.mode,.missing{display:flex;align-items:center;gap:8px;min-width:0;white-space:nowrap}
.field>span,.condition>span,.mode>span,.missing>span{flex:none}
.field :deep(.field-trigger),.condition :deep(.code-editor),.condition .el-input{flex:1;min-width:0}
.tree-edits .el-input-number{width:78px}
.mode .el-select{width:180px}
.missing .el-select{width:140px}
.field,.condition{flex:1 1 260px}
.edit-actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.edit-actions .el-button{margin:0}
.edit-actions .muted{margin-left:auto}
.remove{margin-left:auto}
.row-error{flex-basis:100%;color:var(--el-color-danger);font-size:12px}
</style>
