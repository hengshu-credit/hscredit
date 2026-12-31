// JupyterLab 3/4 原生主题扩展，复用当前 Lab 的终端和设置服务。
;(() => {
  const stylesheet = new URL('theme.css', document.currentScript.src)
  let shared
  const tokens = [
    'surface', 'soft', 'page', 'border', 'line-soft', 'hover', 'text', 'muted', 'radius', 'control-height',
    'accent', 'accent-text', 'accent-soft', 'brand', 'on-brand', 'on-primary', 'chart-secondary',
    'success', 'warning', 'danger', 'danger-bg', 'mask', 'shadow',
    'table-rule', 'table-head', 'table-row', 'table-stripe', 'table-hover', 'table-header-height', 'table-row-height',
    'scrollbar-thumb', 'scrollbar-track', 'app-font', 'code-font', 'font-body', 'font-caption', 'font-section', 'font-title', 'code-line-height'
  ]

  const plainOutput = '.jp-RenderedText.jp-OutputArea-output pre'

  // 方圆体为比例字体。按纯文本表头的分隔线对齐列，保留空格、换行和原始输出模型。
  // HTML、ANSI 着色、链接和其他富文本由 Lab 自己处理。
  function alignColumns(pre) {
    if (pre.childElementCount || !pre.matches(plainOutput)) return
    const text = pre.textContent
    if (text.length > 512000) return
    // stdout 和 stderr 交错时，Lab 可能把表头和分隔线分到不同的输出块。
    const header = /^(?:([^\n]{0,512})\n)?(-{2,}(?: +-{2,})+)\n/.exec(text)
    if (!header) return
    const lines = text.split('\n')
    const starts = Array.from(header[2].matchAll(/-+/g), m => m.index)
    if (starts.length * lines.length > 10000) return
    const parts = []
    if (header[1] === '') {
      lines.shift()
      parts.push('\n')
    }
    let rows = 0
    for (const line of lines) {
      if (rows) parts.push('\n')
      // 遇到表格以外的说明或不规则行时保留余下文本。
      if (!line || starts.some(i => i && line[i - 1] !== ' ')) {
        parts.push(lines.slice(rows).join('\n'))
        break
      }
      for (let i = 1; i < starts.length; i++) {
        const cell = document.createElement('span')
        cell.style.display = 'inline-block'
        cell.style.minWidth = (starts[i] - starts[i - 1]) + 'ch'
        cell.textContent = line.slice(starts[i - 1], starts[i])
        parts.push(cell)
      }
      parts.push(line.slice(starts.at(-1)))
      rows++
    }
    if (rows >= 3) pre.replaceChildren(...parts)
  }

  function watchOutputs(signal) {
    const observer = new MutationObserver(records => {
      for (const {target, addedNodes} of records) {
        if (target.tagName === 'PRE') {
          alignColumns(target)
          continue
        }
        for (const node of addedNodes) {
          if (node.tagName === 'PRE') alignColumns(node)
          else if (node.childElementCount) node.querySelectorAll(plainOutput).forEach(alignColumns)
        }
      }
    })
    observer.observe(document.body, {childList:true, subtree:true})
    document.querySelectorAll(plainOutput).forEach(alignColumns)
    signal.addEventListener('abort', () => observer.disconnect(), {once:true})
  }

  // xterm 的 Canvas/WebGL 渲染器从终端选项取字体，不读取页面 CSS。
  async function service(app, name, token) {
    const versions = Object.values(shared?.[name] || {})
    const entry = versions.find(version => version.loaded) || versions[0]
    if (!entry) return null
    const module = (await entry.get())()
    return app.resolveOptionalService(module[token])
  }

  async function bindTerminals(app, signal, restore = false) {
    const tracker = await service(app, '@jupyterlab/terminal', 'ITerminalTracker')
    if (!tracker || signal.aborted) return
    // xterm 用 W 测量整屏字格。先加载等宽字形，中文继续回退到平台字体。
    const family = '"Maple Mono", Consolas, "Liberation Mono", AlimamaFangYuanTiVF, monospace'
    const previous = new WeakMap()
    await document.fonts.load('400 13px "Maple Mono"', 'Wi08').catch(() => {})
    if (signal.aborted) return
    async function apply(widget) {
      const terminal = widget.content
      // Lab 4 延迟创建 xterm，Lab 3 在构造时已经就绪。
      await terminal.ready
      if (signal.aborted || terminal.isDisposed) return
      const current = terminal.getOption('fontFamily')
      if (current !== family) {
        if (restore) previous.set(terminal, current)
        terminal.setOption('fontFamily', family)
      }
    }
    const applyFont = widget => apply(widget).catch(error => console.warn('终端字体更新失败', error))
    const update = () => tracker.forEach(applyFont)
    const added = (_, widget) => applyFont(widget)
    tracker.widgetAdded.connect(added)
    let settings
    signal.addEventListener('abort', () => {
      tracker.widgetAdded.disconnect(added)
      settings?.changed.disconnect(update)
      if (restore) tracker.forEach(({content}) => {
        if (previous.has(content) && !content.isDisposed && content.getOption('fontFamily') === family) {
          content.setOption('fontFamily', previous.get(content))
        }
      })
    }, {once:true})
    update()
    // 改字号等操作会让 Lab 重新应用整份终端设置。只同步字体，不改写用户偏好。
    const registry = await service(app, '@jupyterlab/settingregistry', 'ISettingRegistry')
    if (registry) {
      settings = await registry.load('@jupyterlab/terminal-extension:plugin')
      if (!signal.aborted) settings.changed.connect(update)
    }
  }

  function watchLogos(app, signal) {
    let panel
    const update = () => {
      for (const item of panel.querySelectorAll('.jp-extensionmanager-entry')) {
        const name = item.querySelector('.jp-extensionmanager-entry-name')?.textContent.trim()
        item.toggleAttribute('data-hscredit-logo', name === 'hscredit-theme' || name === 'hscredit-snippets')
      }
    }
    const observer = new MutationObserver(update)
    function attach() {
      const current = document.getElementById('extensionmanager.main-view')
      if (current === panel) return
      observer.disconnect()
      panel = current
      if (!panel) return
      observer.observe(panel, {childList:true, subtree:true, characterData:true})
      update()
    }
    attach()
    app.shell.layoutModified.connect(attach)
    signal.addEventListener('abort', () => {
      observer.disconnect()
      app.shell.layoutModified.disconnect(attach)
    }, {once:true})
  }

  async function enableTables(signal) {
    try {
      const {bindTables} = await import(new URL('tables.js', stylesheet).href)
      bindTables(signal)
    } catch (error) {
      console.warn('JupyterLab 表格交互初始化失败', error)
    }
  }

  function activate(app) {
    const embedded = window.parent !== window && window.frameElement?.hscredit
    if (!embedded && !shared) return
    const root = document.documentElement
    const link = document.createElement('link')
    link.rel = 'stylesheet'
    link.href = stylesheet.href
    const lifetime = new AbortController()
    if (app.shell) app.restored.then(() => {
      if (!lifetime.signal.aborted) watchLogos(app, lifetime.signal)
    })
    if (!embedded) {
      document.head.appendChild(link)
      window.addEventListener('pagehide', () => lifetime.abort(), {once:true})
      return Promise.all([
        service(app, '@jupyterlab/apputils', 'IThemeManager'),
        import(new URL('standalone.js', stylesheet).href),
      ]).then(([manager, {registerThemes}]) => {
        if (manager) registerThemes(manager, root, stylesheet, signal => {
          enableTables(signal)
          bindTerminals(app, signal, true).catch(error => console.warn('终端字体加载失败', error))
        })
      })
    }
    const host = window.parent
    const source = host.document.documentElement
    if (app.shell) enableTables(lifetime.signal)
    if (shared && app.commands) {
      app.restored.then(async () => {
        if (lifetime.signal.aborted) return
        const {bindCompletion} = await import(new URL('completion.js', stylesheet).href)
        await bindCompletion(app, shared, lifetime.signal)
      }).catch(error => console.warn('JupyterLab 自动补全初始化失败', error))
    }
    link.onload = async () => {
      try {
        await Promise.all([app.restored, document.fonts.load('600 13px AlimamaFangYuanTiVF', 'W衡')])
        if (lifetime.signal.aborted) return
        watchOutputs(lifetime.signal)
        await bindTerminals(app, lifetime.signal)
      } catch (error) {
        console.warn('JupyterLab 终端字体加载失败', error)
      }
    }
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
    sync()
    host.addEventListener('hscredit-theme-change', sync)
    window.addEventListener('pagehide', () => {
      lifetime.abort()
      host.removeEventListener('hscredit-theme-change', sync)
    }, {once:true})
  }

  // 无共享依赖的 Module Federation 容器，由 Lab 发现并按标准插件生命周期激活。
  const registry = window._JUPYTERLAB ||= {}
  registry['hscredit-theme'] = {
    init(scope) {shared = scope},
    async get(module) {
      if (module !== './extension') throw new Error('未知的 HSCredit 扩展模块')
      return () => ({id:'hscredit-theme:platform', autoStart:true, activate})
    }
  }
})()
