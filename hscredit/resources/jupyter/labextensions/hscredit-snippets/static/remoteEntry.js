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
    const [{Widget}, {LabIcon}, {createSidebar, setupPanel}] = await Promise.all([
      dependency('@lumino/widgets'), dependency('@jupyterlab/ui-components'), import(new URL('panel.js', base).href)
    ])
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
      svgstr: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path class="jp-icon3" fill="#616161" d="M8 5h13v14H8v2h13a2 2 0 0 0 2-2V5a2 2 0 0 0-2-2H8zM6 7l-5 5 5 5 1.4-1.4L3.8 12l3.6-3.6zm8 0-1.4 1.4 3.6 3.6-3.6 3.6L14 17l5-5zM8 17h2l2-10h-2z"/></svg>'
    })
    panel.controls = setupPanel(panel, app, frame)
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
