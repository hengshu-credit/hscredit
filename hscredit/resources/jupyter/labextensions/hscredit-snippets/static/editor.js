// 使用独立的代码模型和撤销栈。只有点击「插入」时，侧栏才会更新主笔记本。
export function createSnippetEditor(host, services, CodeEditor, onChange) {
  const model = new CodeEditor.Model({mimeType:'text/x-python'})
  const source = model.sharedModel
  // Lab 3 的 CodeMirror 5 使用 on/off，Lab 4 的 CodeMirror 6 使用布尔值。
  const editor = services.factoryService.newInlineEditor({
    host, model,
    config:{lineNumbers:true, lineWrap:'modelDB' in model ? 'on' : true, autoClosingBrackets:true},
  })
  const input = editor.editor.contentDOM || editor.editor.getInputField()
  input.setAttribute('aria-label', host.getAttribute('aria-label') || 'Python 代码编辑器')
  // Lumino 在 document 捕获阶段处理快捷键，必须在其匹配选择器之前排除编辑器。
  host.setAttribute('data-lm-suppress-shortcuts', '')
  const lifetime = new AbortController()
  // 屏蔽 Lab 的全局撤销后，CodeMirror 6 可能回退到浏览器的 DOM 撤销。
  // 两版均使用编辑器自己的共享模型，避免光标和文档内容不一致。
  host.addEventListener('keydown', event => {
    if (event.isComposing || event.altKey || !(event.ctrlKey || event.metaKey)) return
    const key = event.key.toLowerCase()
    if (key !== 'z' && key !== 'y') return
    event.preventDefault()
    event.stopPropagation()
    if (key === 'y' || event.shiftKey) editor.redo()
    else editor.undo()
  }, {capture:true, signal:lifetime.signal})
  for (const type of ['keydown', 'keyup', 'copy', 'cut', 'paste']) {
    host.addEventListener(type, event => event.stopPropagation(), {signal:lifetime.signal})
  }

  let updating = false
  function changed(_, change) {
    if (!updating && change.sourceChange) onChange(source.getSource())
  }
  source.changed.connect(changed)

  let frame
  function refresh() {
    cancelAnimationFrame(frame)
    frame = requestAnimationFrame(() => {
      if (editor.isDisposed || !host.clientWidth || !host.clientHeight) return
      if (editor.refresh) editor.refresh()
      else editor.editor.requestMeasure()
    })
  }
  const observer = new ResizeObserver(refresh)
  observer.observe(host)

  return {
    getValue:() => source.getSource(),
    setValue(code) {
      if (source.getSource() === code) return
      updating = true
      try {
        source.setSource(code)
        editor.clearHistory()
        editor.setCursorPosition({line:0, column:0})
      } finally {
        updating = false
      }
    },
    selectAll() {
      editor.focus()
      editor.setSelection({start:{line:0, column:0}, end:editor.getPositionAt(source.getSource().length)})
    },
    refresh,
    dispose() {
      if (lifetime.signal.aborted) return
      lifetime.abort()
      observer.disconnect()
      cancelAnimationFrame(frame)
      source.changed.disconnect(changed)
      editor.dispose()
      model.dispose()
      // Lab 3 不随 CodeEditor.Model 一起释放独立共享模型。
      if (!source.isDisposed) source.dispose()
      host.removeAttribute('data-lm-suppress-shortcuts')
      host.replaceChildren()
    },
  }
}
