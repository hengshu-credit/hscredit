<script setup>
import {computed,inject} from 'vue'
import {ArrowDown} from '@element-plus/icons-vue'
import {binTablePanes,binTableValue} from '../strategy-bin-tables'
import PairDataTable from './PairDataTable.vue'

const props=defineProps({
  tables:{type:Array,required:true},label:{type:String,required:true},part:{type:[String,Number],default:'rows'},
  amountLabel:String,height:{type:Number,default:380},
})
const sizes=defineModel({type:Object,default:()=>({})})
const {targetLabel}=inject('targetLabels',{targetLabel:name=>name})
const panes=computed(()=>binTablePanes(props.tables,props.part,targetLabel))
const refs=new Map()
const basisLabel=basis=>basis==='amount'?'金额口径':'订单口径'
function resize(basis,size){sizes.value={...sizes.value,[basis]:size}}
function locate(index){for(const table of refs.values())table.scrollToGroup(index)}
</script>

<template>
  <div class="strategy-bin-tables">
    <section v-for="pane in panes" :key="pane.basis" class="bin-basis" :data-basis="pane.basis" :style="{'--fixed-column-width':pane.fixedWidth+'px'}">
      <div v-if="panes.length>1||tables.length>1" class="bin-basis-heading">
        <strong>{{basisLabel(pane.basis)}}</strong>
        <span v-if="pane.basis==='amount'" class="muted" :title="amountLabel">{{amountLabel}}</span>
        <el-dropdown v-if="tables.length>1" trigger="click" @command="locate">
          <el-button link type="primary" :aria-label="'定位'+label+'标签'">定位标签<el-icon><ArrowDown/></el-icon></el-button>
          <template #dropdown>
            <el-dropdown-menu>
              <el-dropdown-item v-for="(group,i) in pane.groups" :key="i" :command="i">{{group.label}}</el-dropdown-item>
            </el-dropdown-menu>
          </template>
        </el-dropdown>
      </div>
      <PairDataTable :ref="el=>el?refs.set(pane.basis,el):refs.delete(pane.basis)"
        :model-value="sizes[pane.basis]" @update:model-value="resize(pane.basis,$event)"
        :label="label+' · '+basisLabel(pane.basis)" continuous :rows="pane.rows" :column-groups="pane.columns"
        :format-value="binTableValue" :height="height" :show-tools="pane.rows.length>10" total-key="分箱标签"/>
    </section>
  </div>
</template>

<style scoped>
.strategy-bin-tables,.bin-basis{min-width:0}
.bin-basis+.bin-basis{margin-top:12px}
.bin-basis-heading{display:flex;align-items:center;gap:10px;min-height:34px;padding:0 10px;font-size:var(--font-caption);background:var(--table-head);border:1px solid var(--line-soft)}
.bin-basis-heading strong,.bin-basis-heading .el-dropdown{flex:none}
.bin-basis-heading .muted{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bin-basis-heading .el-dropdown{margin-left:auto}
.bin-basis-heading .el-icon{margin-left:4px}
.bin-basis :deep(.el-table--fluid-height){box-sizing:content-box}
.bin-basis :deep(.el-scrollbar){padding-bottom:0}
.bin-basis :deep(.el-scrollbar__view){padding-bottom:var(--scroll-height)}
/* 面板或表格缩窄后只固定编号，保留可读的指标区。 */
.bin-basis :deep(.chart-frame){container-type:inline-size}
@container (max-width:620px){
  .bin-basis :deep(.data-table){--fixed-column-width:94px}
  .bin-basis :deep(.el-table-fixed-column--left:not(:first-child)){position:relative!important;left:auto!important}
}
@container (max-width:320px){
  .bin-basis :deep(.data-table){--fixed-column-width:0px}
  .bin-basis :deep(.el-table-fixed-column--left){position:relative!important;left:auto!important}
}
</style>
