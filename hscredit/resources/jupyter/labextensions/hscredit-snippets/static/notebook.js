// Lab 3 的共享模型也有 insertCell，但接收共享单元对象。优先走它的 NotebookModel 工厂。
function usesCellFactory(model) {
  return typeof model.contentFactory?.createCodeCell === 'function' && typeof model.cells.insert === 'function'
}

export function notebookProblem(app) {
  const panel = app.shell.currentWidget
  const notebook = panel?.content
  const model = notebook?.model
  if (!model?.cells || panel.isDisposed || notebook.isDisposed || model.isDisposed) {
    return '请先打开或新建笔记本'
  }
  if (model.readOnly || panel.context?.contentsModel?.writable === false) {
    return '当前笔记本为只读，请切换至可编辑的笔记本'
  }
  if (panel.context?.isReady === false || notebook.remainingCellToRenderCount > 0) {
    return '笔记本正在加载，请稍后重试'
  }
  const index = notebook.activeCellIndex
  if (!notebook.activeCell || !Number.isInteger(index) || index < 0 || index >= model.cells.length) {
    return '请先在笔记本中选择一个单元格'
  }
  if (!usesCellFactory(model) && typeof model.sharedModel?.insertCell !== 'function') {
    return '当前笔记本不支持插入代码单元格'
  }
  return ''
}

export function insertSnippet(app, code) {
  const problem = notebookProblem(app)
  if (problem) throw new Error(problem)
  if (typeof code !== 'string' || !code.trim()) throw new Error('待插入的代码不能为空')
  const notebook = app.shell.currentWidget.content
  const model = notebook.model
  const index = notebook.activeCellIndex + 1
  const cell = {cell_type:'code', source:code, metadata:{}, outputs:[], execution_count:null}

  // 一次性插入带源码的单元，避免将连续两次插入或相邻编辑合并为同一次撤销。
  const undo = model.sharedModel?.undoManager
  undo?.stopCapturing?.()
  if (usesCellFactory(model)) {
    model.cells.insert(index, model.contentFactory.createCodeCell({cell}))
  } else {
    model.sharedModel.insertCell(index, cell)
  }
  undo?.stopCapturing?.()
  notebook.activeCellIndex = index
  notebook.deselectAll()
  // 将键盘焦点从右栏交还笔记本，Shift + Enter 可直接运行新单元格。
  notebook.mode = 'command'
  notebook.activate()
  if (notebook.scrollToItem) {
    // Lab 4 使用虚拟滚动，用户手动滚动时可中断定位。
    notebook.scrollToItem(index, 'auto', 0).catch(() => {})
  } else {
    notebook.activeCell?.node.scrollIntoView({block:'nearest'})
  }
  return ''
}
