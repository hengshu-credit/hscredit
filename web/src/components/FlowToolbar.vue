<script setup>
import {Delete,RefreshLeft,RefreshRight,Crop,FolderAdd,MagicStick,MapLocation,ZoomIn,ZoomOut,Rank,Setting,Operation} from '@element-plus/icons-vue'
defineProps({tools:Object,fixedTopology:Boolean})
const emit=defineEmits(['action','focus-canvas'])
const send=(key,value)=>emit('action',key,value)
const arrangement=[
  {command:'left',label:'左对齐'},{command:'centerX',label:'水平居中'},{command:'right',label:'右对齐'},
  {command:'top',label:'顶端对齐',divider:true},{command:'centerY',label:'垂直居中'},{command:'bottom',label:'底端对齐'},
  {command:'distributeX',label:'横向分布',divider:true},{command:'distributeY',label:'纵向分布'}
]
</script>
<template>
  <div class="canvas-controls" role="toolbar" aria-label="流程画布工具栏" @click="e=>{if(e.detail && e.target.closest('.el-button-group button'))emit('focus-canvas')}">
    <el-button-group><el-button v-if="!fixedTopology" :icon="Delete" aria-label="删除" title="删除" :disabled="!tools.selected" @click="send('delete')">删除</el-button>
      <el-button :icon="RefreshLeft" aria-label="撤销" title="撤销" :disabled="!tools.undo" @click="send('undo')">撤销</el-button><el-button :icon="RefreshRight" aria-label="重做" title="重做" :disabled="!tools.redo" @click="send('redo')">重做</el-button></el-button-group>
    <el-button-group><el-button :icon="Crop" aria-label="选区" title="选区" :aria-pressed="tools.area" @click="send('area')">选区</el-button>
      <el-button v-if="!fixedTopology" :icon="FolderAdd" aria-label="分组" title="分组" :disabled="tools.groupable<2" @click="send('group')">分组</el-button>
      <el-button :icon="MagicStick" aria-label="一键美化" title="一键美化" @click="send('layout')">一键美化</el-button>
      <el-button :icon="MapLocation" aria-label="小地图" title="小地图" :aria-pressed="tools.map" @click="send('map')">小地图</el-button></el-button-group>
    <el-dropdown trigger="click" :disabled="tools.selectedOperators<2" @command="v=>send('arrange',v)">
      <el-button :icon="Operation" aria-label="对齐与分布" title="对齐与分布" :disabled="tools.selectedOperators<2">对齐与分布</el-button>
      <template #dropdown><el-dropdown-menu aria-label="对齐与分布">
        <el-dropdown-item v-for="item in arrangement" :key="item.command" :command="item.command" :divided="item.divider"
          :disabled="item.command.startsWith('distribute')&&tools.selectedOperators<3">
          <span class="arrangement-icon" :class="item.command" aria-hidden="true"></span>{{item.label}}
        </el-dropdown-item>
      </el-dropdown-menu></template>
    </el-dropdown>
    <el-button-group><el-button :icon="ZoomIn" aria-label="放大画布" title="放大画布" @click="send('zoom',true)"/><el-button :icon="ZoomOut" aria-label="缩小画布" title="缩小画布" @click="send('zoom',false)"/>
      <el-button :icon="Rank" title="适应画布" aria-label="适应画布" @click="send('fit')"/></el-button-group>
    <el-select :model-value="tools.zoom+'%'" filterable allow-create default-first-option aria-label="画布缩放比例" @change="v=>send('percent',v)">
      <el-option v-for="n in [25,50,75,100,125,150,200,300,400]" :key="n" :value="n+'%'"/></el-select>
    <el-popover trigger="click" placement="bottom-end" :width="270"><template #reference><el-button :icon="Setting" aria-label="画布设置" title="画布设置">画布设置</el-button></template>
      <div class="canvas-settings">
        <div class="settings-row"><span>布局方向</span><el-radio-group :model-value="tools.direction" aria-label="画布布局方向" size="small" @change="v=>send('direction',v)">
          <el-radio-button value="LR">从左往右</el-radio-button><el-radio-button value="TB">从上往下</el-radio-button>
        </el-radio-group></div>
        <div class="settings-row"><span>连线样式</span><el-radio-group :model-value="tools.line" aria-label="连线样式" size="small" @change="v=>send('line',v)">
          <el-radio-button v-for="(label,k) in {polyline:'折线',line:'直线',bezier:'曲线'}" :key="k" :value="k">{{label}}</el-radio-button>
        </el-radio-group></div>
        <label title="选中节点时，其直接上游和下游连线沿数据方向流动">上下游一级连线动画 <el-switch aria-label="上下游一级连线动画" :model-value="tools.grid.animateEdges" @change="v=>send('grid',{animateEdges:v})"/></label>
        <label>网格可见 <el-switch :model-value="tools.grid.visible" @change="v=>send('grid',{visible:v})"/></label>
        <label>网格吸附 <el-switch :model-value="tools.grid.snap" @change="v=>send('grid',{snap:v})"/></label>
        <label>网格类型 <el-select :model-value="tools.grid.type" @change="v=>send('grid',{type:v})"><el-option label="点状" value="dot"/><el-option label="网格线" value="mesh"/></el-select></label>
        <label>网格大小 <el-input-number :model-value="tools.grid.size" :min="5" :max="100" controls-position="right" @change="v=>send('grid',{size:v||14})"/></label>
        <label>网格颜色 <el-color-picker :model-value="tools.grid.color" @change="v=>send('grid',{color:v})"/></label>
        <label>背景颜色 <el-color-picker :model-value="tools.grid.background" @change="v=>send('grid',{background:v})"/></label>
        <el-button link @click="send('resetGrid')">恢复网格与背景默认值</el-button></div>
    </el-popover>
  </div>
</template>
<style scoped>
.canvas-controls{display:flex;align-items:center;justify-content:center;flex-wrap:wrap;flex:0 0 auto;max-width:100%;width:max-content;gap:5px 6px;padding:6px;background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);box-shadow:0 3px 14px var(--shadow)}
.canvas-controls .el-button,.canvas-controls :deep(.el-select__wrapper){height:var(--control-height-small);min-height:var(--control-height-small);font-size:12px;padding:0 8px}
.canvas-controls .el-button[aria-pressed=true]{color:var(--accent-text);background:var(--accent-soft);box-shadow:inset 0 -2px var(--accent-text)}
.canvas-controls>.el-select{width:88px}
.canvas-settings{display:grid;gap:8px;font-size:13px}.canvas-settings>label,.settings-row{display:flex;align-items:center;justify-content:space-between}.canvas-settings .el-select,.canvas-settings .el-input-number{width:112px}
.arrangement-icon{width:16px;height:16px;margin-right:9px;display:inline-flex;flex-direction:column;justify-content:center;gap:2px;align-items:flex-start}
.arrangement-icon::before,.arrangement-icon::after{content:'';display:block;height:4px;width:13px;background:currentColor}
.arrangement-icon::after{width:8px}
.arrangement-icon.centerX,.arrangement-icon.centerY{align-items:center}
.arrangement-icon.right,.arrangement-icon.bottom{align-items:flex-end}
.arrangement-icon.top,.arrangement-icon.centerY,.arrangement-icon.bottom,.arrangement-icon.distributeX{transform:rotate(90deg)}
.arrangement-icon.distributeX,.arrangement-icon.distributeY{justify-content:space-between;padding-block:1px}
.arrangement-icon.distributeX::after,.arrangement-icon.distributeY::after{width:13px}
@container(max-width:1100px){
  .canvas-controls :deep(.el-button > span){display:none}
  .canvas-controls .el-button{padding:0;width:30px}
  .canvas-controls>.el-select{width:72px}
}
@container(max-width:660px){
  .canvas-controls{gap:4px;padding:5px}
  .canvas-controls .el-button{width:27px}
}
</style>
