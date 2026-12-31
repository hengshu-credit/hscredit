import {snippetCode} from './code.js'
import {insertSnippet, notebookProblem} from './notebook.js'
import {datasetPicker} from './dataset-tree.js'

export function createSidebar(Widget, shell, view) {
  return new class Snippets extends Widget {
    onAfterShow(message) {
      super.onAfterShow(message)
      this.controls.refresh()
      // 右栏展开时只临时收起此前打开的文件栏，优先给笔记本留出宽度。
      if (view.innerWidth < 1250 && shell.leftCollapsed === false) {
        shell.collapseLeft()
        this.restoreLeft = true
      }
    }
    onAfterHide(message) {
      super.onAfterHide(message)
      this.controls.close?.()
      if (this.restoreLeft && shell.leftCollapsed) shell.expandLeft()
      this.restoreLeft = false
    }
  }()
}

// 外部名称只赋给 textContent、value 或 Option，不作为 HTML 或选择器拼接。
const template = `
  <header><strong>代码片段</strong><button data-id="refresh" title="刷新平台数据集">刷新数据集</button></header>
  <div class="hs-form">
    <label>平台数据集
      <button data-id="dataset" type="button" role="combobox" aria-label="平台数据集" aria-haspopup="tree"
        aria-expanded="false" aria-controls="hs-dataset-tree"><span class="hs-label"></span></button>
    </label>
    <div data-id="tree" id="hs-dataset-tree" popover="manual" role="tree" aria-label="数据集层级" hidden></div>
    <div class="hs-row"><small data-id="size"></small><label class="hs-check"><input data-id="pin" type="checkbox" checked><span data-id="version"></span></label></div>
    <div class="hs-kinds" role="group" aria-label="代码片段类型">
      <button data-kind="read">读取预览</button><button data-kind="summary">字段概览</button>
      <button data-kind="group">分组汇总</button><button data-kind="graph">图概况</button><button data-kind="list">查看目录</button>
    </div>
    <div data-id="fields">
      <div class="hs-row"><strong>读取字段</strong><button data-id="clear">清空选择</button></div>
      <input data-id="search" type="search" placeholder="搜索字段，可多选" aria-label="搜索字段">
      <div data-id="choices" role="group" aria-label="读取字段"></div>
      <small data-id="count"></small>
    </div>
    <label class="hs-row">预览行数<input data-id="rows" type="number" min="1" max="100" step="1" value="5" aria-label="预览行数"></label>
    <div data-id="grouping">
      <label>分组字段<select data-id="group" aria-label="分组字段"></select></label>
      <div class="hs-pair">
        <label>统计字段<select data-id="value" aria-label="统计字段"></select></label>
        <label>聚合方式<select data-id="agg" aria-label="聚合方式">
          <option value="sum">求和</option><option value="mean">均值</option><option value="count">非空计数</option>
          <option value="nunique">去重计数</option><option value="min">最小值</option><option value="max">最大值</option>
        </select></label>
      </div>
    </div>
    <label class="hs-preview">Python 代码<textarea data-id="code" readonly spellcheck="false" aria-label="Python 代码预览"></textarea></label>
  </div>
  <footer>
    <div class="hs-actions"><button data-id="copy">复制代码</button><button data-id="insert">插入到下方</button></div>
    <small data-id="status" role="status" aria-live="polite"></small>
  </footer>`

function options(select, items, current) {
  const list = items.map(({name}) => {
    const option = new Option(name, name)
    option.title = name
    return option
  })
  // 收起值独立截断，长字段名不占用箭头的位置。
  if (window.HTMLSelectedContentElement && CSS.supports('appearance:base-select')) {
    const button = document.createElement('button')
    button.type = 'button'
    button.append(document.createElement('selectedcontent'))
    list.unshift(button)
  }
  select.replaceChildren(...list)
  if (current && list.some(item => item.value === current)) select.value = current
}

export function setupPanel(panel, app, frame) {
  const root = panel.node
  root.innerHTML = template
  root.setAttribute('aria-label', '代码片段')
  const ui = Object.fromEntries(Array.from(root.querySelectorAll('[data-id]'), el => [el.dataset.id, el]))
  const kinds = Array.from(root.querySelectorAll('[data-kind]'))
  const picker = datasetPicker(ui.dataset, ui.tree, id => frame.hscredit.select(id))
  let item, editor, columns = [], kind = 'list', error = ''
  const chosen = new Set()

  function updateActions() {
    const problem = notebookProblem(app)
    ui.insert.disabled = !!(error || problem)
    ui.copy.disabled = !!error
    ui.status.textContent = error || problem || '将在当前单元格下方插入代码，不自动运行。'
  }

  function preview() {
    try {
      ui.code.value = snippetCode(item, {
        kind, columns:[...chosen], pin:ui.pin.checked, rows:ui.rows.valueAsNumber,
        group:ui.group.value, value:ui.value.value, agg:ui.agg.value,
      })
      error = ''
    } catch (e) {
      ui.code.value = ''
      error = e.message
    }
    updateActions()
  }

  function fieldCount() {
    ui.clear.disabled = !chosen.size
    ui.count.textContent = chosen.size ? '已选 ' + chosen.size + ' 个字段' : '未选择时读取全部字段'
  }

  function renderFields() {
    const query = ui.search.value.trim().toLowerCase()
    const matches = columns.filter(field => field.name.toLowerCase().includes(query))
    const choices = ui.choices
    choices.replaceChildren()
    choices.scrollTop = 0
    // 宽表分批创建控件，搜索始终覆盖全部字段。
    let offset = 0
    function more() {
      for (const {name} of matches.slice(offset, offset + 60)) {
        const label = document.createElement('label')
        label.className = 'hs-check'
        const input = document.createElement('input')
        input.type = 'checkbox'
        input.checked = chosen.has(name)
        input.onchange = () => {
          if (input.checked) chosen.add(name)
          else chosen.delete(name)
          fieldCount()
          preview()
        }
        label.append(input, name)
        choices.append(label)
      }
      offset += 60
    }
    more()
    if (!matches.length) choices.textContent = '没有匹配的字段'
    choices.onscroll = () => {
      if (offset < matches.length && choices.scrollTop + choices.clientHeight >= choices.scrollHeight - 50) more()
    }
    fieldCount()
  }

  function updateValues() {
    const numeric = ['sum','mean'].includes(ui.agg.value)
    const values = columns.filter(f => f.name !== ui.group.value && (!numeric || f.kind === 'numeric'))
    options(ui.value, values, ui.value.value)
    preview()
  }

  function show(next) {
    kind = next
    const graph = item?.kind === 'graph'
    for (const button of kinds) {
      const key = button.dataset.kind
      button.hidden = key !== 'list' && (!item || (key === 'graph') !== graph)
      button.disabled = key === 'group' && columns.length < 2
      button.setAttribute('aria-pressed', String(kind === key))
    }
    ui.pin.parentElement.hidden = kind === 'list'
    ui.fields.hidden = kind !== 'read' && kind !== 'summary'
    ui.rows.parentElement.hidden = kind !== 'read'
    ui.grouping.hidden = kind !== 'group'
    if (!ui.fields.hidden) renderFields()
    if (kind === 'group') {
      const initial = columns.find(f => f.kind === 'category') || columns.find(f => f.kind !== 'numeric')
      options(ui.group, columns, ui.group.value || initial?.name)
      if (!columns.some(f => f.kind === 'numeric' && f.name !== ui.group.value)) ui.agg.value = 'count'
      updateValues()
    } else preview()
  }

  function refresh() {
    if (!panel.isVisible) return
    const catalog = frame.hscredit.catalog()
    const selected = catalog.selected
    const changed = item?.id !== selected?.id || item?.revision !== selected?.revision
    item = selected
    columns = item?.columns || []
    picker.update(catalog.options, item?.id)
    ui.size.textContent = item ? item.rows.toLocaleString() + (item.kind === 'graph' ? ' 个标签' : ' 行 · ' + columns.length.toLocaleString() + ' 列') : catalog.options.length ? '请选择数据集' : '请从平台数据管理导入数据'
    ui.version.textContent = item ? '固定版本 v' + item.revision : ''
    if (changed) {
      chosen.clear()
      ui.search.value = ''
      ui.group.replaceChildren()
      ui.value.replaceChildren()
      kind = !item ? 'list' : item.kind === 'graph' ? 'graph' : 'read'
    }
    show(kind)
  }

  ui.refresh.onclick = () => frame.hscredit.refresh()
  ui.pin.onchange = ui.value.onchange = ui.rows.oninput = preview
  ui.group.onchange = ui.agg.onchange = updateValues
  ui.search.oninput = renderFields
  ui.clear.onclick = () => {chosen.clear(); renderFields(); preview()}
  for (const button of kinds) button.onclick = () => show(button.dataset.kind)
  ui.copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(ui.code.value)
      ui.status.textContent = '已复制 Python 代码'
    } catch {
      ui.code.select()
      ui.status.textContent = '无法写入剪贴板，请手动复制已选代码。'
    }
  }
  ui.insert.onclick = () => {
    try {
      insertSnippet(app, ui.code.value)
      ui.status.textContent = '已插入新代码单元格，按 Shift + Enter 运行。'
    } catch (e) {
      ui.status.textContent = e.message
    }
  }

  function trackNotebook() {
    editor?.activeCellChanged?.disconnect(updateActions)
    const current = app.shell.currentWidget
    editor = current?.content
    editor?.activeCellChanged?.connect(updateActions)
    current?.context?.ready?.then(updateActions)
    updateActions()
  }
  trackNotebook()
  app.shell.currentChanged.connect(trackNotebook)
  frame.addEventListener('hscredit-datasets-change', refresh)
  return {
    refresh,
    close:picker.close,
    dispose() {
      picker.dispose()
      frame.removeEventListener('hscredit-datasets-change', refresh)
      app.shell.currentChanged.disconnect(trackNotebook)
      editor?.activeCellChanged?.disconnect(updateActions)
    }
  }
}
