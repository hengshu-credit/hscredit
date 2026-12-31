// 复用当前 Lab 的编辑器、上下文和内核，不依赖语言服务器。
async function load(shared, name) {
  const versions = Object.values(shared?.[name] || {})
  const entry = versions.find(version => version.loaded) || versions[0]
  return entry ? (await entry.get())() : {}
}

function activeEditor(app, target) {
  const panel = app.shell.currentWidget
  const cell = panel?.content?.activeCell
  let editor, area, session
  if (cell?.model?.type === 'code') {
    editor = cell.editor
    area = 'notebook'
    session = panel.sessionContext?.session
  } else if (panel?.console?.promptCell) {
    editor = panel.console.promptCell.editor
    area = 'console'
    session = panel.console.sessionContext?.session
  } else if (panel?.content?.hasClass?.('jp-FileEditor')) {
    editor = panel.content.editor
    area = 'file'
    if (/^(text\/(plain|markdown|x-ipythongfm|x-rst|latex)|application\/json)$/.test(editor?.model?.mimeType)) return
  }
  if (!editor || editor.isDisposed || !editor.host.contains(target) || !editor.hasFocus()) return
  return {editor, area, session}
}

async function lab3(shared, signal, cancel) {
  const {Completer, CompleterModel, CompletionHandler, CompletionConnector, ContextConnector} =
    await load(shared, '@jupyterlab/completer')
  const {Widget} = await load(shared, '@lumino/widgets')
  if (!Widget || !Completer || signal.aborted) return
  const model = new CompleterModel()
  const popup = new Completer({model})
  popup.hide()
  Widget.attach(popup, document.body)
  // 3.x 的 Tab 命令会直接写入唯一匹配项。用原生候选列表展示，等待用户确认。
  const handler = new CompletionHandler({completer:popup})
  const options = {capture:true, signal}
  window.addEventListener('keydown', event => {
    if (!popup.isVisible || (event.key !== 'Enter' && event.key !== 'Tab') || event.isComposing || event.shiftKey ||
        event.altKey || event.ctrlKey || event.metaKey || !handler.editor?.host.contains(event.target)) return
    // 确认事件不会传到 document，需先撤销尚在等待的输入提示。
    cancel()
    // 抢在 Lab 的 document 快捷键之前交给当前列表。否则 Tab 会再启动一次补全，
    // 两次按相同的旧范围替换，输入 im 后选 import 会得到 importport。
    if (event.key === 'Tab') return popup.handleEvent(event)
    event.preventDefault()
    event.stopImmediatePropagation()
    popup.selectActive()
  }, options)
  signal.addEventListener('abort', () => {
    handler.editor = null
    handler.dispose()
    popup.dispose()
    model.dispose()
  }, {once:true})

  return async ({editor, session}, valid) => {
    const text = editor.model.value.text
    const position = () => editor.getOffsetAt(editor.getCursorPosition())
    const cursor = position()
    const connector = session?.kernel ? new CompletionConnector({session, editor}) : new ContextConnector({editor})
    const offset = Array.from(text.slice(0, cursor)).length
    const result = await connector.fetch({text, offset})
    if (!valid() || editor.model.value.text !== text || position() !== cursor || !result.matches?.length) return
    const items = [...new Set(result.matches)].map(label => ({label}))
    // 先丢弃迟到的响应，避免旧内核请求让新候选列表复位。
    handler.editor = editor
    handler.connector = {
      responseType:CompletionHandler.ICompletionItemsResponseType,
      fetch:async () => ({start:result.start, end:result.end, items}),
    }
    handler.invoke()
  }
}

export async function bindCompletion(app, shared, signal) {
  if (signal.aborted || !app.version) return
  const [major, minor] = app.version.split('.').map(Number)
  let invoke, timer, generation = 0
  function cancel() {
    clearTimeout(timer)
    generation++
  }
  if (major === 3) {
    invoke = await lab3(shared, signal, cancel)
  } else if (major === 4) {
    const {ISettingRegistry} = await load(shared, '@jupyterlab/settingregistry')
    if (!ISettingRegistry) return
    const registry = await app.resolveOptionalService(ISettingRegistry)
    const settings = await registry?.load('@jupyterlab/completer-extension:manager')
    invoke = ({area}) => {
      const command = 'completer:invoke-' + area
      if (settings?.composite.autoCompletion && app.commands.hasCommand(command)) return app.commands.execute(command)
    }
  }
  if (!invoke || signal.aborted) return
  const options = {capture:true, signal}
  signal.addEventListener('abort', cancel, {once:true})
  for (const type of ['keydown', 'pointerdown', 'compositionstart', 'focusout']) {
    document.addEventListener(type, cancel, options)
  }
  document.addEventListener('input', event => {
    cancel()
    const {data, target} = event
    if (event.isComposing || event.inputType !== 'insertText' || !data) return
    // Lab 4.6 起自动补全仅接受标识符；更早的 4.x 已有点号触发。
    const identifier = /^[\p{L}\p{N}\p{M}_$]$/u.test(data)
    if (data !== '.' && !identifier) return
    if (major === 4 && (minor >= 6 ? identifier : data === '.')) return
    const current = activeEditor(app, target)
    if (!current) return
    const ticket = generation
    const valid = () => {
      if (ticket !== generation || current.editor.host.classList.contains('jp-mod-completer-active')) return false
      const active = activeEditor(app, target)
      return active?.editor === current.editor && active.session === current.session
    }
    timer = setTimeout(async () => {
      // 输入、换焦点和手动 Tab 都优先于排队中的自动提示。
      if (!valid()) return
      try { await invoke(current, valid) }
      catch (error) { if (valid()) console.warn('JupyterLab 自动补全请求失败', error) }
    }, 180)
  }, options)
}
