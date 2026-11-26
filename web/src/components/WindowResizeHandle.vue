<script setup>
import {onMounted, ref, shallowRef} from 'vue'

const anchor = ref(null), panel = shallowRef(null)
const emit = defineEmits(['resize-start'])
let drag = null
onMounted(() => { panel.value = anchor.value.closest('.el-dialog, .el-drawer, .el-message-box, .el-image-viewer__wrapper, .el-popover, .picker-float') })

function geometry(handle) {
  const box = panel.value
  const rect = box.getBoundingClientRect()
  const floating = box.matches('.el-popover, .picker-float')
  const drawer = box.matches('.el-drawer.rtl')
  const viewer = box.matches('.el-image-viewer__wrapper')
  const centered = viewer || box.matches('.is-align-center, .el-message-box')
  const sideGap = drawer || viewer ? 0 : 12
  const bottomGap = drawer ? 0 : 8
  const body = box.querySelector(':scope > .el-dialog__body, :scope > .el-drawer__body')
  const minHeight = body ? Math.max(160, rect.height - body.offsetHeight + 64) : 160
  if (floating) {
    const left = handle.offsetLeft < rect.width/2, top = handle.offsetTop < rect.height/2
    return {width:rect.width, height:rect.height, minWidth:180, minHeight:48,
      horizontal:left ? -1 : 1, vertical:top ? -1 : 1,
      maxWidth:(left ? rect.right : document.documentElement.clientWidth-rect.left)-4,
      maxHeight:(top ? rect.bottom : document.documentElement.clientHeight-rect.top)-4}
  }
  return {
    width:rect.width, height:rect.height,
    // 居中窗口的两侧同时伸缩；右侧抽屉以右上角为固定点。
    horizontal:drawer ? -1 : 2, vertical:centered ? 2 : 1,
    minWidth:280, minHeight:Math.min(minHeight, rect.height),
    maxWidth:document.documentElement.clientWidth - sideGap,
    maxHeight:document.documentElement.clientHeight - (centered ? sideGap : rect.top + bottomGap),
  }
}

function resize(start, dx, dy) {
  const width = Math.min(start.maxWidth, Math.max(start.minWidth, start.width + dx * start.horizontal))
  const height = Math.min(start.maxHeight, Math.max(start.minHeight, start.height + dy * start.vertical))
  panel.value.style.setProperty('--window-width', width+'px')
  panel.value.style.setProperty('--window-height', height+'px')
  panel.value.dataset.windowSized = ''
}
function start(event) {
  if (!event.isPrimary || event.button !== 0) return
  emit('resize-start')
  drag = {...geometry(event.currentTarget), x:event.clientX, y:event.clientY, id:event.pointerId}
  event.currentTarget.setPointerCapture(event.pointerId)
  event.currentTarget.focus({preventScroll:true})
  event.preventDefault()
}
function move(event) {
  if (drag?.id === event.pointerId) resize(drag, event.clientX-drag.x, event.clientY-drag.y)
}
function reset() {
  delete panel.value.dataset.windowSized
  panel.value.style.removeProperty('--window-width')
  panel.value.style.removeProperty('--window-height')
}
function keyboard(event) {
  const delta = {ArrowRight:[12,0], ArrowLeft:[-12,0], ArrowDown:[0,12], ArrowUp:[0,-12]}[event.key]
  if (delta) { emit('resize-start'); resize(geometry(event.currentTarget), ...delta) }
  else if (event.key==='Home' || event.key==='Enter' || event.key===' ') reset()
  else return
  event.preventDefault()
  event.stopPropagation()
}
</script>
<template>
  <span ref="anchor" hidden/>
  <Teleport v-if="panel" :to="panel">
    <button type="button" class="window-resize-handle" aria-label="调整弹窗宽高"
      title="拖动或按方向键调整弹窗宽高，双击恢复默认大小" aria-keyshortcuts="ArrowLeft ArrowRight ArrowUp ArrowDown Home"
      @pointerdown="start" @pointermove="move" @lostpointercapture="drag=null" @dblclick="reset" @keydown="keyboard"/>
  </Teleport>
</template>
