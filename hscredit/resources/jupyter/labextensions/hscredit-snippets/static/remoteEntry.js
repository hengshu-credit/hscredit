// 复用当前 Lab 的 Lumino 与图标模块。Lab 3 和 4 使用各自的 Widget 实例。
;(() => {
  const base = new URL('.', document.currentScript.src)
  let shared
  async function dependency(name) {
    const versions = Object.values(shared[name] || {})
    const entry = versions.find(version => version.loaded) || versions[0]
    if (!entry) throw new Error('JupyterLab 未提供共享模块 ' + name)
    return (await entry.get())()
  }

  async function activate(app) {
    const frame = window.frameElement
    if (!frame?.hscredit) return
    // 独立于片段面板的显示和加载。仅在收到操作时加载助手模块。
    const detach = frame.hscredit.registerNotebook?.(async request => {
      const {operateNotebook} = await import(new URL('assistant-notebook.js', base).href)
      await app.restored
      request.signal.throwIfAborted()
      return operateNotebook(app, request, dependency)
    })
    if (detach) window.addEventListener('pagehide', detach, {once:true})
    const [{Widget}, {LabIcon}, {CodeEditor, IEditorServices}, {createSidebar, setupPanel}, logo] = await Promise.all([
      dependency('@lumino/widgets'), dependency('@jupyterlab/ui-components'),
      dependency('@jupyterlab/codeeditor'), import(new URL('panel.js', base).href),
      fetch(new URL('hscredit-logo.svg', base)).then(response => response.ok ? response.text() : '').catch(() => '')
    ])
    const services = await app.resolveRequiredService(IEditorServices)
    const css = document.createElement('link')
    css.rel = 'stylesheet'
    css.href = new URL('panel.css', base).href
    document.head.appendChild(css)

    const panel = createSidebar(Widget, app.shell, window)
    panel.id = 'hscredit-snippets'
    // Lumino 首次布局时外部样式表可能还未完成加载。
    panel.node.style.minWidth = 'min(360px, 65vw)'
    panel.title.caption = '代码片段'
    panel.title.icon = new LabIcon({
      name: 'hscredit:snippets',
      // LabIcon 会调用 decodeURIComponent，必须先转义渐变定义中的百分号。
      svgstr: logo ? 'data:image/svg+xml,' + encodeURIComponent(logo) : '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><text x="1" y="18" fill="currentColor">HS</text></svg>'
    })
    panel.controls = setupPanel(panel, app, frame, services, CodeEditor)
    panel.disposed.connect(() => {
      panel.controls.dispose()
      css.remove()
    })
    app.shell.add(panel, 'right', {rank: 550})
  }

  const registry = window._JUPYTERLAB ||= {}
  registry['hscredit-snippets'] = {
    init(scope) {shared = scope},
    async get(module) {
      if (module !== './extension') throw new Error('未知的代码片段模块')
      return () => ({id:'hscredit-snippets:sidebar', autoStart:true, activate})
    }
  }
})()
