// JupyterLab 3/4 的预构建扩展入口。只依赖应用命令与浏览器 API，不捆绑第二份 Lab。
;(() => {
  const stylesheet = new URL('theme.css', document.currentScript.src)
  const tokens = [
    'surface', 'soft', 'page', 'border', 'line-soft', 'hover', 'text', 'muted', 'radius',
    'accent', 'accent-text', 'accent-soft', 'brand', 'on-brand', 'on-primary', 'chart-secondary',
    'success', 'warning', 'danger', 'danger-bg', 'mask', 'shadow', 'table-head', 'table-stripe', 'table-hover',
    'app-font', 'code-font', 'font-body', 'font-caption', 'font-section', 'font-title', 'code-line-height'
  ]

  function activate(app) {
    if (window.parent === window || !window.frameElement) return
    const host = window.parent
    const frame = window.frameElement
    const source = host.document.documentElement
    if (!source.dataset.theme || !frame.hasAttribute('data-snippets')) return
    const root = document.documentElement
    const link = document.createElement('link')
    link.rel = 'stylesheet'
    link.href = stylesheet.href
    document.head.appendChild(link)

    // Lab 3 在 restored 后还会淡出并移除启动遮罩。此时切换主题会重用同一节点，导致重复移除。
    function afterSplash() {
      const splash = document.getElementById('jupyterlab-splash')
      if (!splash) return
      return new Promise(resolve => {
        const observer = new MutationObserver(() => {
          if (splash.isConnected) return
          observer.disconnect()
          resolve()
        })
        observer.observe(document.body, {childList:true})
      })
    }

    // 原生主题也切换，使编辑器语法高亮、图标及终端感知明暗变化。
    // 快速连续预览时串行执行命令，按最新配置完成最后一次切换。
    let pending = app.restored
    let mode
    function sync() {
      const style = host.getComputedStyle(source)
      for (const key of tokens) root.style.setProperty('--hs-' + key, style.getPropertyValue('--' + key).trim())
      root.style.setProperty('--hs-variation', style.fontVariationSettings)
      if (mode === source.dataset.theme) return
      mode = root.dataset.hscredit = source.dataset.theme
      pending = pending.then(afterSplash).then(async () => {
        const theme = mode === 'dark' ? 'JupyterLab Dark' : 'JupyterLab Light'
        if (document.body.dataset.jpThemeName !== theme && app.commands.hasCommand('apputils:change-theme')) {
          await app.commands.execute('apputils:change-theme', {theme})
        }
      }).catch(error => console.warn('JupyterLab 未能切换原生主题', error))
    }
    // 两边同时展开时给编辑器留出空间。用户原先已收起的文件浏览器保持收起。
    let restoreLeft = false
    function fitNotebook() {
      const shell = app.shell
      if (frame.dataset.snippets === 'true') {
        if (window.innerWidth < 1050 && shell.leftCollapsed === false) {
          shell.collapseLeft()
          restoreLeft = true
        }
      } else if (restoreLeft) {
        if (shell.leftCollapsed) shell.expandLeft()
        restoreLeft = false
      }
    }
    const panel = new MutationObserver(fitNotebook)
    panel.observe(frame, {attributes:true, attributeFilter:['data-snippets']})
    app.restored.then(fitNotebook)
    sync()
    host.addEventListener('hscredit-theme-change', sync)
    window.addEventListener('pagehide', () => {
      host.removeEventListener('hscredit-theme-change', sync)
      panel.disconnect()
    }, {once:true})
  }

  // 无共享依赖的 Module Federation 容器，由 Lab 发现并按标准插件生命周期激活。
  const registry = window._JUPYTERLAB ||= {}
  registry['hscredit-theme'] = {
    init() {},
    async get(module) {
      if (module !== './extension') throw new Error('未知的 HSCredit 扩展模块')
      return () => ({id:'hscredit-theme:platform', autoStart:true, activate})
    }
  }
})()
