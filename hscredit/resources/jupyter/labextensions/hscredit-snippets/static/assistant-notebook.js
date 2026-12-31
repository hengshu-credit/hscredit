// 助手直接操作当前 Lab 的文档模型与内核。仅在列目录、新建或打开时访问 Contents API。
const isNotebook = panel => panel?.content?.model?.cells && panel.context && !panel.isDisposed
const sourceOf = cell => cell.sharedModel?.getSource?.() ?? cell.value.text
const text = value => Array.isArray(value) ? value.join('') : String(value ?? '')

function panels(shell) {
  // Lumino 1 使用 next() 返回值，Lumino 2 使用标准迭代器。
  const items = shell.widgets('main')
  if (items[Symbol.iterator]) return [...items].filter(isNotebook)
  const result = []
  for (let item = items.next(); item; item = items.next()) if (isNotebook(item)) result.push(item)
  return result
}

function currentNotebook(shell) {
  // iframe 随菜单隐藏时，Lab 的焦点仍可能停在已收起的启动页。只接受唯一可见的笔记本面板。
  if (!shell.currentWidget?.isHidden && shell.currentWidget) return isNotebook(shell.currentWidget) ? shell.currentWidget : null
  const visible = panels(shell).filter(panel => panel.isVisible)
  return visible.length === 1 ? visible[0] : null
}

function snapshot(panel) {
  const {cells} = panel.content.model
  const rows = Array.from({length:cells.length}, (_, i) => {
    const cell = cells.get(i)
    return [cell.id, cell.type, sourceOf(cell)]
  })
  return JSON.stringify([panel.context.path, rows])
}

async function version(value) {
  const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value))
  return Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, '0')).join('')
}

function check(panel, expected) {
  if (!isNotebook(panel) || snapshot(panel) !== expected) throw new Error('笔记本已关闭或内容已变化，请重新读取后再操作')
}

function summary(panel, revision) {
  const {model, activeCellIndex} = panel.content
  return {
    笔记本:panel.context.path, 版本:revision, 已修改:model.dirty, 只读:model.readOnly || panel.context.contentsModel?.writable === false,
    单元格总数:model.cells.length, 选中单元格:activeCellIndex < 0 ? null : activeCellIndex + 1,
    内核:panel.sessionContext?.session?.kernel?.name ?? null,
  }
}

function outputText(output) {
  if (output.output_type === 'stream') return '[' + output.name + '] ' + text(output.text)
  if (output.output_type === 'error') {
    const details = output.traceback?.join('\n') || [output.ename, output.evalue].join(': ')
    return '[error] ' + details.replace(/\x1b\[[\d;]*m/g, '')
  }
  // 图像只列出 MIME 类型，避免将大段二进制数据或可执行内容发送给模型。
  const data = output.data || {}
  let body = data['text/plain'] ?? data['text/markdown'] ?? data['text/latex']
  if (body == null && Object.hasOwn(data, 'application/json')) body = JSON.stringify(data['application/json'])
  if (body == null && data['text/html']) {
    // 只在惰性模板中取文本，不挂载节点，不执行脚本或加载外部资源。
    const template = document.createElement('template')
    template.innerHTML = text(data['text/html'])
    template.content.querySelectorAll('script,style,template,noscript').forEach(node => node.remove())
    template.content.querySelectorAll('tr,p,div,br').forEach(node => node.after('\n'))
    template.content.querySelectorAll('td,th').forEach(node => node.after('\t'))
    body = template.content.textContent.trim()
  }
  return '[' + output.output_type + ' · ' + Object.keys(data).join(', ') + '] ' + text(body)
}

// offset 按每格的源码和输出文本依次计数。转义后的总长度也需要落在工具回执上限以内。
function readCells(panel, start, count, {offset = 0, limit = 6000}) {
  const {cells} = panel.content.model
  const result = {单元格:[]}
  let remaining = 15000
  for (let i = start; i < Math.min(cells.length, start + count); i++) {
    const cell = cells.get(i)
    const row = {序号:i + 1, 类型:cell.type, 源码:'', 执行计数:cell.executionCount ?? null, 输出:'', 总字符数:0}
    let end = offset
    // 按 Unicode 码点分页，不截断表情等非 BMP 字符，避免跨进程传输孤立的代理项。
    function append(key, value) {
      for (const char of value) {
        const position = row.总字符数++
        if (position < offset || end - offset >= limit || remaining < 256) continue
        const part = char.toWellFormed?.() ?? char
        row[key] += part
        remaining -= JSON.stringify(part).length - 2
        end++
      }
    }
    append('源码', sourceOf(cell))
    const outputs = cell.toJSON().outputs || []
    outputs.forEach((output, j) => append('输出', (j ? '\n' : '') + outputText(output)))
    if (end < row.总字符数) row.下一偏移 = end
    result.单元格.push(row)
    remaining -= 160
    if (remaining < 256 && i + 1 < cells.length) return {...result, 下一单元格:i + 2}
  }
  if (start + count < cells.length) result.下一单元格 = start + count + 1
  return result
}

async function list(app, path) {
  const {content} = await app.serviceManager.contents.get(path)
  if (!Array.isArray(content)) throw new Error('请选择笔记本目录')
  const current = currentNotebook(app.shell)
  const result = {目录:path, 当前笔记本:current?.context.path ?? null, 已打开:[], 子目录:[], 笔记本:[]}
  let remaining = 15000
  function add(list, value) {
    remaining -= JSON.stringify(value).length + 1
    if (remaining >= 0) list.push(value)
    else result.已截断 = true
  }
  for (const panel of panels(app.shell)) add(result.已打开, panel.context.path)
  for (const item of content) {
    if (item.type === 'directory') add(result.子目录, item.path)
    if (item.type === 'notebook') add(result.笔记本, item.path)
  }
  return result
}

async function create(app, path, signal) {
  const {contents} = app.serviceManager
  const directory = path.substring(0, path.lastIndexOf('/'))
  const {content} = await contents.get(directory)
  if (!Array.isArray(content)) throw new Error('请先创建笔记本所在的目录')
  if (content.some(item => item.path === path)) throw new Error('同名文件已存在，请另选笔记本名称')
  // newUntitled 由服务端分配唯一文件；rename 在并发重名时会拒绝，避免 PUT 覆盖已有笔记本。
  signal?.throwIfAborted()
  const file = await contents.newUntitled({type:'notebook', path:directory})
  if (file.path !== path) {
    signal?.throwIfAborted()
    try { await contents.rename(file.path, path) }
    catch { throw new Error('新建笔记本重命名失败，已保留为 ' + file.path) }
  }
}

function edit(panel, index, {action, cell_type, source}) {
  const notebook = panel.content
  const {cells, contentFactory, sharedModel} = notebook.model
  const previous = action === 'insert' ? null : cells.get(index)
  // 原生删除最后一格后会异步补回一个空白代码格。一次性替换它，确保回执版本能直接用于下一次操作。
  const reset = action === 'delete' && cells.length === 1
  const type = reset ? 'code' : cell_type ?? previous?.type ?? 'code'
  const data = {cell_type:type, source:reset ? '' : source, metadata:{}}
  if (type === 'code') Object.assign(data, {outputs:[], execution_count:null})
  if (action !== 'delete' && (!['markdown', 'code'].includes(type) || typeof source !== 'string')) {
    throw new Error('请提供代码或 Markdown 单元格的类型与源码')
  }
  const metadata = previous?.toJSON().metadata
  if (metadata?.editable === false || (metadata?.deletable === false && (action === 'delete' || previous.type !== type))) {
    throw new Error('该单元格受保护，无法修改')
  }
  sharedModel.undoManager?.stopCapturing()
  if (action === 'replace' && previous.type === type) {
    // 原位编辑保留单元格标识、标签与附件，清除旧代码的执行结果。
    if (previous.sharedModel?.setSource) previous.sharedModel.setSource(source)
    else previous.value.text = source
    previous.clearExecution?.()
  } else if (typeof cells.insert === 'function') {
    // Lab 3 的工厂创建 ICellModel，Lab 4 的共享模型直接接收 nbformat。
    if (action === 'delete' && !reset) cells.remove(index)
    else {
      const cell = type === 'code' ? contentFactory.createCodeCell({cell:data}) : contentFactory.createMarkdownCell({cell:data})
      if (action === 'insert') cells.insert(index, cell)
      else cells.set(index, cell)
    }
  } else {
    sharedModel.transact(() => {
      if (action !== 'insert') sharedModel.deleteCell(index)
      if (action !== 'delete' || reset) sharedModel.insertCell(index, data)
    })
  }
  sharedModel.undoManager?.stopCapturing()
  notebook.activeCellIndex = Math.min(index, cells.length - 1)
  notebook.deselectAll()
  notebook.scrollToItem?.(notebook.activeCellIndex, 'auto', 0).catch(() => {})
}

async function beforeDeadline(promise, deadline) {
  let timer
  try {
    return await Promise.race([promise, new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('等待内核超时，请在笔记本核实状态，勿重复执行')), deadline - Date.now())
    })])
  } finally {
    clearTimeout(timer)
  }
}

async function run(panel, index, count, request, expected, dependency) {
  const {sessionContext, content} = panel
  const {cells} = content.model
  if (index + count > cells.length) throw new Error('运行范围超出笔记本')
  const code = Array.from({length:count}, (_, i) => {
    const cell = cells.get(index + i)
    if (cell.type !== 'code' || !sourceOf(cell).trim()) throw new Error('请指定连续的非空代码单元格')
    return sourceOf(cell)
  })
  const {CodeCell} = await dependency('@jupyterlab/cells')
  await beforeDeadline(sessionContext.ready, Date.now() + 15000)
  const kernel = sessionContext.session?.kernel
  if (!kernel || kernel.isDisposed) throw new Error('请在 JupyterLab 中连接内核后再运行')
  check(panel, expected)
  request.signal?.throwIfAborted()
  if (!request.confirm || !(await request.confirm({path:panel.context.path, code:code.join('\n\n')}))) {
    throw new Error('已取消运行')
  }
  const deadline = Date.now() + 45000
  for (let i = index; i < index + count; i++) {
    check(panel, expected)
    const widget = content.widgets[i]
    if (content.model.readOnly || panel.context.contentsModel?.writable === false) throw new Error('当前笔记本为只读，已停止后续运行')
    if (sessionContext.session?.kernel !== kernel || kernel.isDisposed) throw new Error('笔记本内核已变化，已停止后续运行')
    if (!widget || widget.model !== cells.get(i)) throw new Error('单元格尚未加载，已停止后续运行')
    // 复用 Lab 的原生执行流程，等待 shell 回复和 IOPub 空闲，让输出同步写入相同的模型。
    request.signal?.throwIfAborted()
    if (Date.now() >= deadline) throw new Error('已达运行时限，已停止后续运行')
    const reply = await beforeDeadline(CodeCell.execute(widget, sessionContext), deadline)
    check(panel, expected)
    if (reply?.content?.status !== 'ok') {
      return {执行状态:'失败', 失败单元格:i + 1, ...readCells(panel, index, i - index + 1, request)}
    }
  }
  return {执行状态:'成功', ...readCells(panel, index, count, request)}
}

export async function operateNotebook(app, request, dependency) {
  const {action, path} = request
  request.signal?.throwIfAborted()
  if (action === 'list') return list(app, path || '')
  let panel
  if (action === 'create' || action === 'open') {
    if (action === 'create') await create(app, path, request.signal)
    const args = {path, factory:'Notebook'}
    if (action === 'create') args.kernel = {name:'python3'}
    request.signal?.throwIfAborted()
    panel = await app.commands.execute('docmanager:open', args)
  } else {
    panel = path ? panels(app.shell).find(item => item.context.path === path) : currentNotebook(app.shell)
  }
  if (!panel?.context) throw new Error('请先打开或选择笔记本')
  await panel.context.ready
  if (!isNotebook(panel)) throw new Error('请选择 JupyterLab 中的笔记本')
  const {model} = panel.content
  const state = snapshot(panel)
  const revision = await version(state)
  check(panel, state)
  const info = summary(panel, revision)
  if (action === 'create' || action === 'open') return info
  const index = (request.index ?? (action === 'insert' ? model.cells.length + 1 : 1)) - 1
  const count = request.count ?? (action === 'read' ? 5 : 1)
  if (!Number.isInteger(count) || count < 1 || count > 20) throw new Error('单元格数量须为 1 到 20')
  if (action !== 'save' && (!Number.isInteger(index) || index < 0 || index >= model.cells.length + Number(action === 'insert'))) {
    throw new Error('单元格序号超出范围，请从 1 开始计数')
  }
  if (action === 'read') return {...info, ...readCells(panel, index, count, request)}
  if (info.只读) throw new Error('当前笔记本为只读')
  if (path !== info.笔记本 || request.revision !== revision) throw new Error('笔记本路径或版本不匹配，请先重新读取')
  request.signal?.throwIfAborted()
  if (action === 'run') return {...await run(panel, index, count, request, state, dependency), ...summary(panel, revision)}
  if (action === 'save') {
    await panel.context.save()
    check(panel, state)
    if (model.dirty) throw new Error('笔记本仍有未保存的更改，请检查 JupyterLab')
    return summary(panel, revision)
  }
  if (!['insert', 'replace', 'delete'].includes(action)) throw new Error('不支持的笔记本操作')
  edit(panel, index, request)
  const next = snapshot(panel)
  const updated = await version(next)
  check(panel, next)
  return summary(panel, updated)
}
