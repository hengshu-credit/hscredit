import {snippetCode} from './code.js'
import {insertSnippet, notebookProblem} from './notebook.js'
import {datasetPicker} from './dataset-tree.js'
import {createSnippetEditor} from './editor.js'
import {bindHeight} from './resize.js'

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
      <div id="hs-snippet-fields" data-id="choices" role="group" aria-label="读取字段"></div>
      <div data-id="fieldGrip" class="hs-height-grip" role="separator" tabindex="0" aria-orientation="horizontal"
        aria-controls="hs-snippet-fields" aria-label="调整字段列表高度" title="拖动调整字段列表高度，双击恢复默认"></div>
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
    <section class="hs-preview">
      <div class="hs-row"><strong>Python 代码</strong><button data-id="reset" hidden>恢复生成代码</button></div>
      <div id="hs-snippet-editor" data-id="code" aria-label="Python 代码编辑器"></div>
      <div data-id="codeGrip" class="hs-height-grip" role="separator" tabindex="0" aria-orientation="horizontal"
        aria-controls="hs-snippet-editor" aria-label="调整代码编辑器高度" title="拖动调整编辑器高度，双击恢复默认"></div>
    </section>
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

export function setupPanel(panel, app, frame, services, CodeEditor) {
  const root = panel.node
  root.innerHTML = template
  root.setAttribute('aria-label', '代码片段')
  const ui = Object.fromEntries(Array.from(root.querySelectorAll('[data-id]'), el => [el.dataset.id, el]))
  const kinds = Array.from(root.querySelectorAll('[data-kind]'))
  const picker = datasetPicker(ui.dataset, ui.tree, id => frame.hscredit.select(id))
  const profile = frame.hscredit.profile
  let item, notebook, columns = [], kind = 'list', error = '', generated = ''
  const chosen = new Set()
  // 仅本次页面内保留最近修改的片段，不将用户写入的代码存到浏览器偏好中。
  const drafts = new Map()
  const code = createSnippetEditor(ui.code, services, CodeEditor, updateActions)
  const releaseFields = bindHeight(ui.choices, ui.fieldGrip, {
    key:'hscredit.jupyter.fields.height', min:72, max:1600,
  })
  const releaseEditor = bindHeight(ui.code, ui.codeGrip, {
    key:'hscredit.jupyter.editor.height', min:108, max:2000, onResize:code.refresh,
  })

  function updateActions() {
    const text = code.getValue()
    const problem = notebookProblem(app)
    const invalid = !text.trim() && (error || '请输入 Python 代码。')
    ui.reset.hidden = text === generated
    ui.insert.disabled = !!(invalid || problem)
    ui.copy.disabled = !!invalid
    ui.status.textContent = invalid || problem || '将在当前单元格下方插入代码，不自动运行。'
  }

  function preview() {
    let next = ''
    try {
      next = snippetCode(item, {
        kind, columns:[...chosen], pin:ui.pin.checked, rows:ui.rows.valueAsNumber,
        group:ui.group.value, value:ui.value.value, agg:ui.agg.value,
      })
      error = ''
    } catch (e) {
      error = e.message
    }
    if (generated !== next) {
      const text = code.getValue()
      if (generated && text !== generated) {
        drafts.set(generated, text)
        if (drafts.size > 20) drafts.delete(drafts.keys().next().value)
      } else drafts.delete(generated)
      generated = next
      code.setValue(drafts.get(next) ?? next)
    }
    updateActions()
  }

  function fieldCount() {
    ui.clear.disabled = !chosen.size
    ui.count.textContent = chosen.size ? '已选 ' + chosen.size + ' 个字段' : '未选择时读取全部字段'
  }

  function renderFields() {
    profile?.hide()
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
        const inspect = () => profile?.hover(item.id,item.revision,name,label.getBoundingClientRect())
        label.onpointerenter = event => { if (event.pointerType !== 'touch') inspect() }
        label.onpointerleave = () => profile?.leave()
        input.onfocus = () => { if (input.matches(':focus-visible')) inspect() }
        input.onblur = () => { if (!label.matches(':hover')) profile?.leave() }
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
      profile?.hide()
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
    if (ui.fields.hidden) profile?.close()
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
    code.refresh()
  }

  ui.refresh.onclick = () => frame.hscredit.refresh()
  root.querySelector('.hs-form').onscroll = () => profile?.hide()
  root.onkeydown = event => { if (event.key === 'Escape') profile?.close() }
  ui.pin.onchange = ui.value.onchange = ui.rows.oninput = preview
  ui.group.onchange = ui.agg.onchange = updateValues
  ui.search.oninput = renderFields
  ui.clear.onclick = () => {chosen.clear(); renderFields(); preview()}
  ui.reset.onclick = () => {
    drafts.delete(generated)
    code.setValue(generated)
    updateActions()
  }
  for (const button of kinds) button.onclick = () => show(button.dataset.kind)
  ui.copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(code.getValue())
      ui.status.textContent = '已复制 Python 代码'
    } catch {
      code.selectAll()
      ui.status.textContent = '无法写入剪贴板，请手动复制已选代码。'
    }
  }
  ui.insert.onclick = () => {
    try {
      insertSnippet(app, code.getValue())
      ui.status.textContent = '已插入新代码单元格，按 Shift + Enter 运行。'
    } catch (e) {
      ui.status.textContent = e.message
    }
  }

  function trackNotebook() {
    notebook?.activeCellChanged?.disconnect(updateActions)
    const current = app.shell.currentWidget
    notebook = current?.content
    notebook?.activeCellChanged?.connect(updateActions)
    current?.context?.ready?.then(updateActions)
    updateActions()
  }
  trackNotebook()
  app.shell.currentChanged.connect(trackNotebook)
  frame.addEventListener('hscredit-datasets-change', refresh)
  return {
    refresh,
    close() {
      profile?.close()
      picker.close()
    },
    dispose() {
      profile?.close()
      picker.dispose()
      releaseFields()
      releaseEditor()
      code.dispose()
      drafts.clear()
      frame.removeEventListener('hscredit-datasets-change', refresh)
      app.shell.currentChanged.disconnect(trackNotebook)
      notebook?.activeCellChanged?.disconnect(updateActions)
    }
  }
}
