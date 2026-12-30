<script setup>
import {computed,nextTick,ref} from 'vue'
import {Rank,Plus} from '@element-plus/icons-vue'
import {appendTreeEdit,treeEditNotices,treeSplitChoice} from '../tree-edits'
import TableFrame from './TableFrame.vue'
import TreeSplitFields from './TreeSplitFields.vue'

const props=defineProps({mode:String,fields:Array,errors:Array,pending:{type:Boolean,default:null},checking:Boolean,numbers:{type:Array,default:()=>[]}})
const emit=defineEmits(['apply','discard'])
const rows=defineModel({type:Array,required:true})
const table=ref(null),dragged=ref(null),over=ref(null)
const notices=computed(()=>treeEditNotices(rows.value,props.errors,props.numbers))
function changeNode(row,value){
  row.node=value
  delete row.nativeNode
}
const invalidCount=computed(()=>props.errors.filter(Boolean).length)
const status=computed(()=>props.pending===null?'已填写':!props.pending?'已应用':props.checking?'校验中':'待应用')
const columns=computed(()=>[
  {part:'mode',label:'分裂方式',width:180},
  {part:'field',label:'分裂字段',minWidth:184,choices:['manual','feature','missing']},
  {part:'condition',label:props.mode==='multiway'?'分裂阈值 / 类别组':'分裂阈值',minWidth:164,choices:['manual','thresholds']},
  ...(props.mode==='multiway'?[
    {part:'grow',label:'继续分裂',width:80,align:'center'},
    {part:'separate',label:'缺失值单独一箱',width:112,align:'center'},
  ]:[]),
])
function applicable(row,column){
  if(row.action!=='split')return false
  const choice=treeSplitChoice(row,props.mode)
  if(column.choices)return column.choices.includes(choice)
  return column.part==='mode'||choice!=='grow'
}
function rowClass({row,rowIndex}){
  const state=props.errors[rowIndex]?'invalid':notices.value[rowIndex]?'overridden':''
  if(dragged.value===null)return state
  if(row.id===dragged.value)return state+' dragging'
  if(rowIndex!==over.value)return state
  return state+(rowIndex<rows.value.findIndex(r=>r.id===dragged.value)?' insert-before':' insert-after')
}
function move(from,to){
  if(from<0||to<0||to>=rows.value.length||from===to)return
  const [row]=rows.value.splice(from,1)
  rows.value.splice(to,0,row)
  nextTick(()=>table.value?.querySelectorAll('.handle')[to]?.focus({preventScroll:true}))
}
function startDrag(event,row){
  dragged.value=row.id
  event.dataTransfer.effectAllowed='move'
  event.dataTransfer.setData('application/x-hscredit-tree-row',String(row.id))
}
function endDrag(){
  dragged.value=null
  over.value=null
}
// 在整行内接收拖放，避免把行号当成文本插入阈值编辑器。
function dragRow(event){
  if(dragged.value===null)return
  event.preventDefault()
  event.stopPropagation()
  const handle=event.target.closest('tr.el-table__row')?.querySelector('.handle')
  over.value=handle?Number(handle.dataset.index):null
  if(event.type==='drop'){
    if(over.value!==null)move(rows.value.findIndex(row=>row.id===dragged.value),over.value)
    endDrag()
  }
}
</script>

<template>
  <section ref="table" class="tree-edits" aria-label="手工调整节点分裂与剪枝"
           @dragover.capture="dragRow" @drop.capture="dragRow">
    <header class="edit-actions">
      <h3>手工调整节点分裂与剪枝</h3>
      <span class="muted">从上到下执行，节点 0 为根节点。拖动行首调整顺序。</span>
      <div class="buttons">
        <el-button :icon="Plus" @click="appendTreeEdit(rows,'split')">添加分裂</el-button>
        <el-button :icon="Plus" @click="appendTreeEdit(rows,'prune')">添加剪枝</el-button>
      </div>
    </header>
    <TableFrame v-slot="{tableSize}">
      <el-table v-bind="tableSize" :key="mode" :data="rows" row-key="id" stripe scrollbar-always-on :row-class-name="rowClass"
                empty-text="暂无手工调整，使用自动训练的决策树。">
        <el-table-column label="顺序" width="68" align="center">
          <template #default="{row,$index}">
            <button type="button" class="handle" draggable="true" :data-index="$index" :aria-label="`调整第 ${$index+1} 行顺序`"
                    title="拖拽排序，或按上下方向键移动" @dragstart="startDrag($event,row)" @dragend="endDrag"
                    @keydown.up.prevent="move($index,$index-1)" @keydown.down.prevent="move($index,$index+1)">
              <el-icon><Rank/></el-icon>{{$index+1}}
            </button>
          </template>
        </el-table-column>
        <el-table-column label="操作类型" width="72" align="center">
          <template #default="{row}">{{ row.action==='split'?'分裂':'剪枝' }}</template>
        </el-table-column>
        <el-table-column label="节点编号" width="94" align="center">
          <template #default="{row,$index}">
            <el-input-number :model-value="numbers[$index]?.current??numbers[$index]?.step??row.node" @update:model-value="changeNode(row,$event)"
                             aria-label="节点编号" placeholder="必填" :min="0" :precision="0" :controls="false"/>
            <span v-if="numbers[$index]?.current===null" class="muted">原节点已移除</span>
            <span v-else-if="numbers[$index]?.step!==numbers[$index]?.current" class="muted">执行时为 {{numbers[$index].step}}</span>
          </template>
        </el-table-column>
        <el-table-column v-for="column in columns" :key="column.part" :label="column.label"
                         :width="column.width" :min-width="column.minWidth" :align="column.align">
          <template #default="{row}">
            <TreeSplitFields v-if="applicable(row,column)" :part="column.part" :row="row" :mode="mode" :fields="fields"/>
            <span v-else class="muted">—</span>
          </template>
        </el-table-column>
        <el-table-column label="调整状态" width="162">
          <template #default="{$index}">
            <span v-if="notices[$index]" class="row-error">{{notices[$index]}}</span>
            <span v-else class="muted">{{status}}</span>
          </template>
        </el-table-column>
        <el-table-column label="操作" width="66" align="center">
          <template #default="{$index}">
            <el-button link type="danger" :aria-label="`删除第 ${$index+1} 行`" @click="rows.splice($index,1)">删除</el-button>
          </template>
        </el-table-column>
      </el-table>
    </TableFrame>
    <div v-if="pending" class="edit-actions pending">
      <span role="status" :class="invalidCount?'row-error':'muted'">{{invalidCount?`有 ${invalidCount} 行需要修改`:checking?'正在校验调整顺序…':'调整尚未应用，保留当前结果。'}}</span>
      <el-button @click="emit('discard')">放弃调整</el-button>
      <el-button type="primary" :disabled="invalidCount>0" @click="emit('apply')">应用调整</el-button>
    </div>
  </section>
</template>

<style scoped>
.tree-edits{margin-top:14px;padding-top:12px;border-top:1px solid var(--line-soft);min-width:0}
.edit-actions,.buttons{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.edit-actions h3{margin:0;font-size:var(--font-body)}
.edit-actions .el-button{margin:0}
.buttons{margin-left:auto}
header.edit-actions{margin-bottom:10px}
.pending{justify-content:flex-end;margin-top:8px}
.pending [role=status]{margin-right:auto}
.tree-edits .el-input-number{width:100%}
.handle{display:inline-flex;align-items:center;gap:6px;cursor:grab;font:inherit;color:inherit;background:transparent;border:0;padding:6px}
.handle:hover,.handle:focus-visible{color:var(--accent-text);background:var(--accent-soft)}
.handle:active{cursor:grabbing}
.handle .el-icon{font-size:14px}
.row-error{color:var(--danger);overflow-wrap:anywhere}
.tree-edits :deep(.el-table .el-table__body tr:is(.invalid,.overridden)>td.el-table__cell){background:var(--danger-bg);color:var(--danger)}
.tree-edits :deep(tr:is(.invalid,.overridden)>td:first-child){border-left:3px solid var(--danger)}
.tree-edits :deep(tr.dragging){opacity:.55}
.tree-edits :deep(tr.insert-before>td){box-shadow:inset 0 2px var(--accent-text)}
.tree-edits :deep(tr.insert-after>td){box-shadow:inset 0 -2px var(--accent-text)}
</style>
