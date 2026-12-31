import {bindDrag} from './drag.js'

// 将多行表头按 rowspan/colspan 还原为物理列，分组标题的右边缘对应组内最后一列。
export function headerLayout(rows) {
  const occupied = [], cells = []
  let count = 0
  for (let row = 0; row < rows.length; row++) {
    let start = 0
    for (const cell of rows[row].cells) {
      while (occupied[start] > row) start++
      const end = start + cell.colSpan
      for (let i = start; i < end; i++) occupied[i] = row + (cell.rowSpan || rows.length)
      cells.push({cell,start,end})
      count = Math.max(count,end)
      start = end
    }
  }
  return {count,cells}
}

// 首次拖动才读取实际列宽。合并单元格内部没有可测边界时，先取正文，剩余空间均分。
export function measureColumns(table, layout) {
  const rect = table.getBoundingClientRect()
  const edges = new Array(layout.count + 1)
  edges[0] = 0
  edges[layout.count] = rect.width
  function measure({cell,start,end}) {
    const box = cell.getBoundingClientRect()
    edges[start] = box.left - rect.left
    edges[end] = box.right - rect.left
  }
  layout.cells.forEach(measure)
  const first = table.tBodies[0]?.rows[0]
  if (first && edges.includes(undefined)) {
    const body = headerLayout([first])
    if (body.count === layout.count) body.cells.forEach(measure)
  }
  const widths = []
  let start = 0
  for (let end = 1; end <= layout.count; end++) {
    if (edges[end] == null) continue
    const width = (edges[end] - edges[start]) / (end - start)
    while (start < end) {
      widths.push(width)
      start++
    }
  }
  return widths
}

function separator(axis, label) {
  const grip = document.createElement('span')
  grip.dataset.hsResize = axis
  grip.tabIndex = 0
  grip.setAttribute('role','separator')
  grip.setAttribute('aria-label',label)
  grip.setAttribute('aria-orientation',axis === 'height' ? 'horizontal' : 'vertical')
  grip.setAttribute('data-lm-suppress-shortcuts','')
  grip.title = label + '，拖动或按方向键调整，双击恢复，Esc 取消'
  return grip
}

function enhance(table) {
  const frame = document.createElement('div')
  const viewport = document.createElement('div')
  frame.className = 'hs-table-frame'
  viewport.className = 'hs-table-scroll'
  viewport.tabIndex = 0
  viewport.setAttribute('role','region')
  viewport.setAttribute('aria-label','表格数据')
  const heightGrip = separator('height','调整表格高度')
  frame.append(viewport,heightGrip)
  table.before(frame)
  viewport.append(table)

  const head = table.tHead
  const layout = headerLayout(head?.rows || [])
  const handles = layout.cells.map(({cell,end}) => {
    const grip = separator('column','调整列宽：' + (cell.textContent.trim() || '第 ' + end + ' 列'))
    grip.dataset.column = end - 1
    cell.append(grip)
    return grip
  })
  const originalGroups = [...table.children].filter(child => child.tagName === 'COLGROUP')
  let group, original, total
  const changed = new Set()
  function clearWidths() {
    if (!group) return
    group.replaceWith(...originalGroups)
    group = null
    changed.clear()
    table.classList.remove('hs-fixed-columns')
    table.style.removeProperty('--hs-width')
  }
  function column(index) {
    const widths = group ? original : measureColumns(table,layout)
    const value = group ? parseFloat(group.children[index].style.width) : widths[index]
    function set(px) {
      if (!group) {
        original = widths
        total = widths.reduce((sum,width) => sum + width, 0)
        group = document.createElement('colgroup')
        for (const width of widths) {
          const col = document.createElement('col')
          col.style.width = width + 'px'
          group.append(col)
        }
        for (const old of originalGroups) old.remove()
        head.before(group)
        table.classList.add('hs-fixed-columns')
      }
      const col = group.children[index]
      total += px - parseFloat(col.style.width)
      col.style.width = px + 'px'
      table.style.setProperty('--hs-width', total + 'px')
      if (px === original[index]) changed.delete(index)
      else changed.add(index)
      if (!changed.size) clearWidths()
    }
    return {
      value, min:Math.min(32, value), max:Math.max(2400, value), set,
      reset() { if (group) set(original[index]) },
      cancel() { set(value) },
    }
  }

  const release = bindDrag(frame, handle => {
    if (handle !== heightGrip) return handles.includes(handle) ? column(Number(handle.dataset.column)) : null
    const before = viewport.style.getPropertyValue('--hs-height')
    const min = Math.max(72, (table.tHead?.offsetHeight || 0) + 48)
    return {
      value:viewport.offsetHeight, min, max:Math.max(min, 2000),
      set(px) { viewport.style.setProperty('--hs-height', px + 'px') },
      reset() { viewport.style.removeProperty('--hs-height') },
      cancel() { viewport.style.setProperty('--hs-height', before) },
    }
  })
  return {
    current:() => table.isConnected && table.parentNode === viewport && table.tHead === head,
    dispose() {
      release()
      clearWidths()
      for (const grip of handles) grip.remove()
      // 富输出可能直接替换表格，保留替换后的内容，避免嵌套旧滚动区。
      frame.replaceWith(...viewport.childNodes)
    },
  }
}

// 同一输出可多次渲染。只包裹原表，不复制内容或改写 Notebook 模型。
export function bindTables(signal) {
  if (signal.aborted) return
  const selector = '.jp-RenderedHTMLCommon table'
  const active = new Map()
  function attach(table) {
    if (table.isConnected && !active.has(table) && !table.parentElement.closest('table')) {
      active.set(table,enhance(table))
    }
  }
  const observer = new MutationObserver(records => {
    if (records.some(record => record.removedNodes.length || record.target.tagName === 'TABLE')) {
      for (const [table, binding] of active) {
        if (binding.current()) continue
        binding.dispose()
        active.delete(table)
      }
    }
    for (const record of records) {
      for (const node of record.addedNodes) {
        if (node.nodeType !== 1) continue
        if (node.matches(selector)) attach(node)
        else if (node.childElementCount) node.querySelectorAll(selector).forEach(attach)
      }
    }
  })
  document.querySelectorAll(selector).forEach(attach)
  observer.observe(document.body,{subtree:true,childList:true})
  signal.addEventListener('abort', () => {
    observer.disconnect()
    for (const binding of active.values()) binding.dispose()
    active.clear()
  }, {once:true})
}
