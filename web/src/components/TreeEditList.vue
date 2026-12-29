<script setup>
import {ref} from 'vue'
import {Rank, Plus} from '@element-plus/icons-vue'
import {appendTreeEdit} from '../tree-edits'
import TreeSplitFields from './TreeSplitFields.vue'

defineProps({mode: String, fields: Array, errors: Array, pending: Boolean})
const emit = defineEmits(['apply','discard'])
const rows = defineModel({type: Array, required: true})
const dragged = ref(null), over = ref(null)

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
  <el-collapse><el-collapse-item name="edits" title="手工调整节点分裂与剪枝">
    <p class="muted">留空时使用自动训练的树。调整从上到下执行，节点 0 为根节点。修改前一行后，请核对后续节点编号。</p>
    <ol class="tree-edits">
      <li v-for="(row, index) in rows" :key="row.id" :class="{target: over === row.id && dragged !== row.id}"
          @dragover="dragOver($event, row.id)"
          @drop.prevent="drop(index)">
        <button type="button" class="handle" draggable="true" :aria-label="`调整第 ${index + 1} 行顺序`"
                title="拖拽排序，或按上下方向键移动" @dragstart="startDrag($event, row)" @dragend="endDrag"
                @keydown.up.prevent="move(index, index - 1)" @keydown.down.prevent="move(index, index + 1)">
          <el-icon><Rank/></el-icon>{{ index + 1 }}
        </button>
        <span class="action">{{ row.action === 'split' ? '分裂' : '剪枝' }}</span>
        <label>节点编号<el-input-number v-model="row.node" aria-label="节点编号" placeholder="必填" :min="0" :precision="0" :controls="false"/></label>
        <TreeSplitFields v-if="row.action==='split'" :row="row" :mode="mode" :fields="fields"/>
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
.tree-edits li.target{outline:2px solid var(--accent-text);outline-offset:-2px}
.handle{display:inline-flex;align-items:center;gap:4px;cursor:grab;color:var(--muted);background:transparent;border:0;padding:5px}
.handle:active{cursor:grabbing}
.action{font-weight:600}
.tree-edits li>label{display:flex;align-items:center;gap:8px;min-width:0;white-space:nowrap}
.tree-edits .el-input-number{width:78px}
.edit-actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.edit-actions .el-button{margin:0}
.edit-actions .muted{margin-left:auto}
.remove{margin-left:auto}
.row-error{flex-basis:100%;color:var(--el-color-danger);font-size:12px}
</style>
