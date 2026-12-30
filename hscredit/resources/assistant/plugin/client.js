window.__ModuleLoader__.load({
  id: 'dsh-hscredit-context',
  // 同一个模块会被反复启停。握手、草稿投递记录与界面资源均属于本次挂载。
  factory: require => ({inject: ['slots', 'sessions', 'conversation', 'uiWorkspace', 'connection'], apply(runtime) {
    const {createElement: h, Fragment, useEffect, useLayoutEffect, useRef, useState} = require('react')
    const {Menu, IconChevronDownOutlineRegular, IconDatabaseOutlineRegular, IconWindowOutlineRegular,
      IconChevronRightOutlineRegular, IconFolderOpenOutlineRegular} = require('@deepseek-ai/dsh-client-ui-primitives/client')
    const channel = 'hscredit-context'
    const consumed = new Set()
    const parent = window.parent

    // 默认按来源页锁定端口。平台禁用 Referrer 时，首次来自父窗口的 init 确定端口。
    function allowedOrigin(url) {
      try {
        const {protocol, hostname, origin} = new URL(url)
        if (['http:', 'https:'].includes(protocol) && protocol === location.protocol &&
            ['localhost', '127.0.0.1'].includes(hostname) && hostname === location.hostname) return origin
      } catch { /* 缺少有效来源时拒绝消息。 */ }
      return ''
    }
    let origin = allowedOrigin(document.referrer)
    let initialized = false
    let hostSession = ''
    let disposed = false
    const pending = new Set()

    // React 插槽卸载可能晚于插件停用。两处都能释放资源，且只执行一次。
    function track(cleanup) {
      function release() {
        if (pending.delete(release)) cleanup()
      }
      pending.add(release)
      if (disposed) release()
      return release
    }

    function trusted(event) {
      if (disposed || event.source !== parent || event.data?.channel !== channel) return false
      if (!origin && !document.referrer && event.data.type === 'init') origin = allowedOrigin(event.origin)
      return !!origin && event.origin === origin
    }

    // 在原生插件页启用时输入区尚未挂载。提前接收能力，等真实会话就绪后再发 ready。
    function initialize(message) {
      if (message.hasFiles && !filesEnabled) {
        filesEnabled = true
        installDirectoryFlows(runtime)
        installFileViews(runtime, message.fileView)
      }
      initialized = true
      mentionsEnabled = message.hasMentions === true
      hasPages = message.hasPages === true
      hasTools = message.hasTools === true
    }

    // 下拉菜单和快捷键都先查终端列表。只补发这一个只读请求，绝不重放创建或输入。
    function installTerminalDiscovery(ctx) {
      const rpc = ctx.connection?.rpc
      if (!rpc?.call) return
      ctx.effect(() => {
        const call = rpc.call
        let active = true
        async function discover(...args) {
          const signal = args[3]
          for (let attempt = 0; ; attempt++) {
            try { return await call.apply(rpc, args) }
            catch (error) {
              if (error?.name !== 'TypeError' || !active || signal?.aborted) throw error
              if (attempt) {
                // 同端口由原生连接恢复。进程已重启时，现有连接监听器会向平台索取新地址。
                if (ctx.connection.state.getSnapshot() === 'connected') ctx.connection.reconnect()
                return {ok: false, error: {code: 'gateway/internal', message: '连接中断，请稍后重试。', details: {}}}
              }
              await new Promise(resolve => setTimeout(resolve, 350))
              if (!active || signal?.aborted) throw error
            }
          }
        }
        function invoke(...args) {
          if (active && args[0] === '/api' && args[1] === 'terminal/shells') return discover(...args)
          return call.apply(this, args)
        }
        rpc.call = invoke
        return () => {
          active = false
          if (rpc.call === invoke) rpc.call = call
        }
      }, 'hscredit: terminal discovery')
    }

    function installLifecycle(ctx) {
      ctx.effect(() => {
        function receive(event) {
          if (trusted(event) && event.data.type === 'init') initialize(event.data)
        }
        window.addEventListener('message', receive)
        parent.postMessage({channel, type: 'available'}, origin || '*')
        return () => {
          disposed = true
          initialized = false
          hostSession = ''
          mention = activeEditor = undefined
          window.removeEventListener('message', receive)
          for (const release of pending) release()
          if (origin) parent.postMessage({channel, type: 'disconnected'}, origin)
        }
      }, 'hscredit: host lifecycle')
    }

    // 插件页或账号菜单打开时输入框可能已卸载，仍只向最近握手的宿主和会话发消息。
    function sendHostAction(type) {
      if (!initialized || !origin || !hostSession) return
      const message = {channel, type, sessionId: hostSession}
      if (type === 'restart') {
        const binding = runtime.sessions?.binding(hostSession)
        if (binding) message.draft = runtime.conversation.input.for(binding.ctx).draftSnapshot
      }
      parent.postMessage(message, origin)
    }

    // 宿主只返回用户确认选择的目录，工作区创建和会话切换继续由 DSH 完成。
    function installDirectoryFlows(ctx) {
      function DirectoryFlow({open, onPicked, onCancel}) {
        const latest = useRef(null)
        latest.current = {onPicked, onCancel}
        useEffect(() => {
          if (!open || !initialized || !hostSession) return
          const requestId = crypto.randomUUID()
          const sessionId = hostSession
          function receive(event) {
            const reply = event.data
            if (event.source !== parent || event.origin !== origin || reply?.channel !== channel ||
                reply.type !== 'directory-result' || reply.requestId !== requestId || reply.sessionId !== sessionId) return
            release()
            if (sessionId === hostSession && reply.path) latest.current.onPicked(reply.path)
            else latest.current.onCancel()
          }
          window.addEventListener('message', receive)
          const release = track(() => window.removeEventListener('message', receive))
          parent.postMessage({channel, type: 'directory', sessionId, requestId}, origin)
          return release
        }, [open])
        return null
      }
      for (const name of ['conversation.hero.workspace.directoryFlow', 'sidebar.workspaces.directoryFlow', 'workspace.picker.directoryFlow']) {
        ctx.slots.inject(name, () => ctx.slots.register({name}, DirectoryFlow))
      }
    }
    let filesEnabled = false

    // 文件页工具栏有原生扩展位。复用所在分栏已加载的行及其操作，不另建目录缓存或文件接口。
    function installFileViews(ctx, initial) {
      const views = [
        ['list', '列表', 'M4 5h1m4 0h11M4 12h1m4 0h11M4 19h1m4 0h11'],
        ['icons', '图标', 'M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z'],
        ['tree', '层级目录', 'M4 4h6v5H4zM14 8h6v4h-6zM14 16h6v4h-6zM7 9v9h7M7 10h7'],
      ]
      let preferred = views.some(([id]) => id === initial) ? initial : 'tree'
      function icon(path) {
        return h('svg', {width: 17, height: 17, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor',
          strokeWidth: 1.7, strokeLinejoin: 'round', strokeLinecap: 'round', 'aria-hidden': true}, h('path', {d: path}))
      }
      function FileViews({absolutePath, sessionId}) {
        const anchor = useRef(null), folders = useRef([]), up = useRef(null)
        const [mode, setMode] = useState(preferred)
        const [folder, setFolder] = useState('')
        const [search, setSearch] = useState(false)
        useLayoutEffect(() => {
          const content = anchor.current.closest('[data-files-page]')?.querySelector('[data-files-content]')
          if (!content) return
          const trail = folders.current
          let body, level, buttons = []
          function clear() {
            if (level) delete level.dataset.hsFileLevel
            for (const button of buttons) {
              delete button.dataset.hsFileType
              if (button.dataset.hsFileLabel) {
                button.removeAttribute('aria-label')
                delete button.dataset.hsFileLabel
              }
              if (button.dataset.hsFileTitle) {
                button.removeAttribute('title')
                delete button.dataset.hsFileTitle
              }
            }
            level = null
            buttons = []
          }
          function sync() {
            clear()
            body = content.querySelector('[data-files-body]')
            // 搜索由原生导航栏展示全部匹配项及其祖先，清空关键字后恢复当前目录。
            const searching = body?.dataset.filesView === 'search'
            setSearch(searching)
            if (searching || mode === 'tree') return setFolder('')
            level = body?.querySelector('ul')
            if (!level) return
            // DSH 刷新、过滤隐藏项或目录被删除时退到最近仍存在的上级。
            for (const path of trail) {
              const row = Array.from(level.children).find(item => item.dataset.filesPath === path)
              const child = row?.querySelector(':scope > ul')
              if (!child) {
                trail.length = trail.indexOf(path)
                break
              }
              level = child
            }
            setFolder(trail.map(path => path.slice(path.lastIndexOf('/') + 1)).join(' / '))
            level.dataset.hsFileLevel = mode
            for (const row of level.children) {
              const button = row.querySelector?.(':scope > div > button')
              if (!button) continue
              buttons.push(button)
              if (!button.title) {
                button.title = button.textContent
                button.dataset.hsFileTitle = 'true'
              }
              if (mode === 'list') {
                // 类型列只用于展示，读屏和按名称定位仍然使用完整文件名。
                if (!button.ariaLabel) {
                  button.ariaLabel = button.textContent
                  button.dataset.hsFileLabel = 'true'
                }
                const extension = /.+\.([a-z0-9]{1,10})$/i.exec(button.textContent)?.[1]
                button.dataset.hsFileType = row.dataset.filesEntry === 'directory' ? '文件夹'
                  : extension ? extension.toUpperCase() + ' 文件' : '文件'
              }
            }
          }
          function resetScroll() {
            body.scrollTop = 0
            body.focus()
          }
          function back() {
            trail.pop()
            sync()
            resetScroll()
          }
          function enter(event) {
            const button = event.target.closest('button')
            if (!buttons.includes(button)) return
            const row = button.closest('[data-files-entry]')
            if (row.dataset.filesEntry !== 'directory') return
            trail.push(row.dataset.filesPath)
            // 已展开时拦住原生折叠。未展开时保留本次点击，由 DSH 加载后通知观察器。
            if (button.getAttribute('aria-expanded') === 'true') {
              event.preventDefault()
              event.stopPropagation()
              sync()
            }
            resetScroll()
          }
          function navigate(event) {
            if (!level || event.defaultPrevented || event.isComposing || event.ctrlKey || event.metaKey || event.shiftKey) return
            const index = buttons.indexOf(event.target)
            const input = content.querySelector('[data-files-search]')
            if (index < 0 && event.target !== body && event.target !== input) return
            if (event.target !== input && trail.length &&
                (event.key === 'Backspace' || (event.altKey && event.key === 'ArrowUp'))) {
              event.preventDefault()
              return back()
            }
            if (event.altKey) return
            const grid = mode === 'icons' && index >= 0
            const columns = grid ? getComputedStyle(level).gridTemplateColumns.split(' ').length : 1
            const step = event.key === 'ArrowDown' ? columns : event.key === 'ArrowUp' ? -columns
              : grid && event.key === 'ArrowRight' ? 1 : grid && event.key === 'ArrowLeft' ? -1 : 0
            if (!step) return
            // 原生上下键会命中当前层以外的隐藏行。
            event.preventDefault()
            const next = index + step
            if (next < 0 && event.key === 'ArrowUp') input?.focus()
            else buttons[next]?.focus()
          }
          sync()
          up.current = back
          const observer = new MutationObserver(sync)
          observer.observe(content, {childList: true, subtree: true, attributeFilter: ['data-files-view']})
          if (mode !== 'tree') {
            content.addEventListener('click', enter, true)
            content.addEventListener('keydown', navigate, true)
          }
          return track(() => {
            observer.disconnect()
            content.removeEventListener('click', enter, true)
            content.removeEventListener('keydown', navigate, true)
            clear()
          })
        }, [absolutePath, sessionId, mode])
        function choose(fileView) {
          preferred = fileView
          setMode(fileView)
          parent.postMessage({channel, type: 'file-view', sessionId, fileView}, origin)
        }
        return h('div', {className: 'hs-file-views', role: 'group', 'aria-label': '文件显示方式', ref: anchor},
          ...views.map(([id, label, path]) => h('button', {type: 'button', key: id, 'aria-label': label,
            title: search ? '搜索结果按层级目录显示，清空搜索后可切换' : label, disabled: search,
            'aria-pressed': (search ? 'tree' : mode) === id, onClick: () => choose(id)}, icon(path))),
          folder && require('react-dom').createPortal(h('button', {className: 'hs-file-up', type: 'button',
            'aria-label': '返回上一级', title: '返回上一级 · ' + folder, onClick: () => up.current()},
            icon('M5 11l7-7 7 7M12 4v16'), '上一级', h('span', null, folder)), anchor.current.closest('[data-files-page]')))
      }
      const name = 'sidebar.right.tab.files.actions'
      ctx.slots.inject(name, () => ctx.slots.register({name, id: 'hscredit-file-views', order: 10}, FileViews))
    }

    // 使用 DSH 自带的 @ 列表、键盘导航和触发词范围。文件路径和目录下钻仍由原生来源处理。
    let mentionsEnabled = false
    let mention
    function mentionIcon(item, toggle) {
      if (item.expand) return IconChevronRightOutlineRegular
      if (item.section !== '数据集') return IconWindowOutlineRegular
      const tree = item.depth !== undefined
      const label = (item.collapsed ? '展开' : '收起') + item.name
      function fold(event) {
        event.preventDefault()
        event.stopPropagation()
        toggle(item)
      }
      // 原生列表保留焦点和上下键导航，只有箭头和虚拟方案行专用于展开/收起。
      return props => h('span', {className: tree ? 'hs-dataset-node' : undefined, ref: node => {
        const option = node?.closest('[role="option"]')
        if (!option) return
        const title = option.getAttribute('title')
        option.setAttribute('title', item.path || item.name)
        if (tree) option.style.setProperty('--hs-depth', String(item.depth))
        if (item.branch) option.setAttribute('aria-expanded', String(!item.collapsed))
        if (item.virtual) option.addEventListener('mousedown', fold)
        return track(() => {
          if (item.virtual) option.removeEventListener('mousedown', fold)
          if (item.branch) option.removeAttribute('aria-expanded')
          if (tree) option.style.removeProperty('--hs-depth')
          if (title === null) option.removeAttribute('title')
          else option.setAttribute('title', title)
        })
      }}, item.branch && h('span', {className: 'hs-dataset-toggle', title: label, onMouseDown: fold},
        h(item.collapsed ? IconChevronRightOutlineRegular : IconChevronDownOutlineRegular, {size: 12})),
        h(item.folder ? IconFolderOpenOutlineRegular : IconDatabaseOutlineRegular, props))
    }
    function registerMentions(ctx) {
      ctx.inject(['inputTriggers'], scope => {
        if (!scope.inputTriggers) return
        const collapsed = new Set()
        let treeSession
        function controller() {
          const binding = hostSession && ctx.sessions.binding(hostSession)
          return binding && scope.inputTriggers.sessionOf(binding.ctx)
        }
        function toggle(item) {
          if (!item.branch || disposed) return
          if (item.collapsed) collapsed.delete(item.branchKey)
          else collapsed.add(item.branchKey)
          controller()?.refreshOpenMenu()
        }
        function menuItems(items) {
          let hiddenDepth = Infinity
          const visible = []
          for (const [index, item] of items.entries()) {
            if (item.depth > hiddenDepth) continue
            const branchKey = item.branch ? index + ':' + item.path : undefined
            const row = {...item, branchKey, collapsed: collapsed.has(branchKey)}
            hiddenDepth = row.collapsed ? item.depth : Infinity
            visible.push({...row, icon: mentionIcon(row, toggle)})
          }
          return visible
        }
        scope.effect(() => {
          function navigate(event) {
            if (disposed || event.isComposing || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey ||
                !['ArrowLeft', 'ArrowRight', 'Enter', 'Tab'].includes(event.key) ||
                !event.target?.closest?.('[data-composer-input]')) return
            const menu = controller()
            const state = menu?.menu.getSnapshot()
            if (!state?.open || state.highlight?.source !== 'hscredit') return
            const group = state.groups.find(g => g.source === 'hscredit')
            const i = state.highlight.index, row = group?.items[i]
            if (group?.status !== 'ready' || row?.depth === undefined) return
            const left = event.key === 'ArrowLeft', right = event.key === 'ArrowRight'
            if ((!row.virtual && !left && !right) || (right && !row.branch) ||
                (left && !row.depth && (!row.branch || row.collapsed))) return
            event.preventDefault()
            event.stopPropagation()
            if (row.branch && (left && !row.collapsed || right && row.collapsed || !left && !right)) toggle(row)
            else if (right && row.branch) menu.hover('hscredit', i + 1)
            else if (left && row.depth) {
              let parentIndex = i - 1
              while (parentIndex >= 0 && group.items[parentIndex].depth >= row.depth) parentIndex--
              if (parentIndex >= 0) menu.hover('hscredit', parentIndex)
            }
          }
          window.addEventListener('keydown', navigate, true)
          return () => window.removeEventListener('keydown', navigate, true)
        }, 'hscredit: dataset tree')
        scope.effect(() => scope.inputTriggers.registerSource({
          trigger: '@', name: 'hscredit', order: -10, showGroupTitle: false,
          async candidates({sessionId}, {query, quoted, drilled, signal}) {
            if (disposed || !mentionsEnabled || !origin || hostSession !== sessionId || quoted || drilled || signal.aborted) return []
            const binding = ctx.sessions.binding(sessionId)
            if (!binding || ctx.conversation.input.for(binding.ctx).state.getSnapshot().phase !== 'plain') return []
            const requestId = crypto.randomUUID()
            return new Promise(resolve => {
              let items = []
              const timer = setTimeout(cancel, 2000)
              const release = track(() => {
                clearTimeout(timer)
                signal.removeEventListener('abort', cancel)
                window.removeEventListener('message', receive)
                resolve(items)
              })
              function cancel() { release() }
              function finish(rows) {
                items = rows
                release()
              }
              function receive(event) {
                const data = event.data
                if (event.source !== parent || event.origin !== origin || data?.channel !== channel ||
                    data.type !== 'mention-results' || data.sessionId !== sessionId || data.requestId !== requestId) return
                if (hostSession !== sessionId || !Array.isArray(data.items)) return cancel()
                if (treeSession !== sessionId || !data.items.some(item => item.branch)) collapsed.clear()
                treeSession = sessionId
                finish(menuItems(data.items))
              }
              window.addEventListener('message', receive)
              signal.addEventListener('abort', cancel, {once: true})
              parent.postMessage({channel, type: 'mention-query', sessionId, requestId, query}, origin)
            })
          },
          onPick({session: {sessionId}, candidate, span}) {
            if (!mentionsEnabled || sessionId !== hostSession) return
            if (candidate.expand) return {text: '@' + candidate.expand, continue: true}
            if (!candidate.value) return
            // 保留原词直到引用就绪，取消、路由错误或数据更新均不清空输入框。
            mention = {sessionId, id: candidate.value, span}
            parent.postMessage({channel, type: 'mention', sessionId, value: candidate.value}, origin)
            return 'handled'
          },
        }), 'hscredit: mentions')
      })
    }

    // DSH 的模型选择弹窗只返回候选信息，没有草稿扩展槽。沿用原生推理开关生成当前协议的默认档位。
    function installReasoningDefaults(ctx) {
      ctx.effect(() => {
        const entry = '[data-row-key][class*="_modelEntry"]'
        let section, timer
        async function enableAddedRows(list, existing) {
          if (disposed || !list.isConnected) return
          const focus = document.activeElement
          for (const row of list.querySelectorAll(entry)) {
            if (disposed || !list.isConnected) return
            if (existing.has(row.dataset.rowKey) || !row.isConnected) continue
            const toggle = row.querySelector('button[aria-expanded]')
            const folded = toggle?.getAttribute('aria-expanded') === 'false'
            if (folded) {
              row.querySelector('[class*="_modelSummary"]')?.click()
              await Promise.resolve()
            }
            const control = row.querySelector('[class*="_modelReasoningHead"] [role="switch"]')
            if (control?.getAttribute('aria-checked') === 'false' && !control.disabled) {
              control.click()
              // 每次写入后让原生组件提交当前草稿，避免下一行覆盖上一行的选择。
              await Promise.resolve()
            }
            if (folded && toggle.getAttribute('aria-expanded') === 'true') {
              toggle.click()
              await Promise.resolve()
            }
          }
          if (focus?.isConnected) focus.focus({preventScroll:true})
        }
        function onClick(event) {
          const button = event.target.closest?.('button')
          if (!button || button.disabled) return
          if (button.closest('[class*="_foldActions"]')) {
            const list = button.closest('section')
            section = list?.querySelector('[class*="_addModelButton"]') ? list : null
            return
          }
          if (!section?.isConnected || !button.matches('[role="dialog"][class*="_fetchDialog"] [class*="_footer"] > button:last-child')) return
          const list = section
          section = null
          // 更新列表可能同时删除和添加模型。原生行标识在排序和保留时不变，已有的手工配置不参与初始化。
          const existing = new Set(Array.from(list.querySelectorAll(entry), row => row.dataset.rowKey))
          timer = setTimeout(() => enableAddedRows(list, existing), 0)
        }
        window.addEventListener('click', onClick, true)
        return () => {
          clearTimeout(timer)
          window.removeEventListener('click', onClick, true)
        }
      }, 'hscredit: imported model reasoning')
    }

    // 标题和侧栏使用不同的原生菜单。侧栏已有复制 Session ID，另外两项沿用原生导出、提示和取消逻辑。
    function installSessionActions(ctx) {
      ctx.inject(['contextMenus'], scope => {
        const menus = scope.contextMenus
        if (!menus) return
        const {IconShareOutlineRegular} = require('@deepseek-ai/dsh-client-ui-primitives/client')
        const share = '分享给外部'
        const exportIds = ['session-log-download.export/copy', 'session-log-download.export/download']
        function header(sessionId, read) {
          const menu = menus.resolve({kind: 'sessionHeader', value: {sessionId}})
          try { return read(menu, menu.source.getSnapshot()) }
          finally { menu.dispose() }
        }
        scope.effect(() => menus.register({
          id: 'hscredit.session', target: 'session', order: 460,
          resolve({sessionId, displayTitle}) {
            const exports = header(sessionId, (_, items) => items.filter(item => exportIds.includes(item.id)))
            return [
              ...exports.map(({id, label, icon, disabled}) => ({
                id, label, icon, disabled,
                // 选择动作前 DSH 会销毁原菜单。用捕获的会话同步重新解析，保留剪贴板的用户手势。
                run: () => header(sessionId, (menu, items) => {
                  if (items.some(item => item.id === id && !item.disabled)) menu.select(id)
                  else menus.notify('当前无法导出，请稍后重试')
                }),
              })),
              {id: 'share', label: share, icon: {key: 'hscredit.share'}, run: () => openShare(sessionId, displayTitle, menus)},
            ]
          },
        }), 'hscredit: session actions')
        scope.slots.inject('contextMenu.icon', () => scope.slots.register({
          name: 'contextMenu.icon', key: 'hscredit.share',
        }, IconShareOutlineRegular))
        scope.slots.inject('conversation.session.header.utilities', () => scope.slots.register({
          name: 'conversation.session.header.utilities', id: 'hscredit.share', order: -8,
        }, ({sessionId, useSessions}) => {
          const title = useSessions(state => state.byId[sessionId]?.displayTitle)
          return h('button', {type:'button', 'data-hs-share-session':sessionId, title:share, 'aria-label':share,
            onClick:() => openShare(sessionId, title, menus)}, h(IconShareOutlineRegular, {size:16}), '分享')
        }))
      })
    }

    function installHeaderControls(ctx) {
      ctx.effect(() => {
        // 原生账号菜单没有单项插槽，保留登录/退出登录、设置及其快捷键的原有行为。
        function updateAccountMenu() {
          const trigger = document.querySelector('button[data-signed-out][aria-haspopup="menu"][aria-expanded="true"]')
          if (!trigger) return
          const settings = document.querySelector('[role="menu"] [data-icon="dsw-icon-settings-outline-regular"]')
            ?.closest('button[role="menuitem"]')
          if (!settings) return
          const menu = settings.closest('[role="menu"]')
          const feedback = menu.querySelector('[data-icon="dsw-icon-paper-plane-outline-regular"]')?.closest('button[role="menuitem"]')
          if (feedback && !feedback.disabled) {
            feedback.disabled = true
            feedback.dataset.hsFeedback = String(!!feedback.parentElement.hidden)
            feedback.parentElement.hidden = true
          }
          if (menu.querySelector('[data-hs-restart]')) return
          const row = settings.parentElement.cloneNode(false)
          row.dataset.hsRestart = ''
          const button = document.createElement('button')
          button.type = 'button'
          button.className = settings.className
          button.setAttribute('role', 'menuitem')
          button.title = '重启 DeepSeek Harness'
          const icon = document.createElement('span')
          icon.className = settings.querySelector('[class*="itemIcon"]')?.className || ''
          icon.innerHTML = '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13.2 8a5.2 5.2 0 1 1-1.52-3.68M13.2 2.6v2.6h-2.6"/></svg>'
          const label = document.createElement('span')
          label.className = settings.querySelector('[class*="itemLabel"]')?.className || ''
          label.textContent = '重启'
          button.append(icon, label)
          button.onclick = event => {
            event.stopPropagation()
            if (trigger.getAttribute('aria-expanded') === 'true') trigger.click()
            trigger.focus()
            sendHostAction('restart')
          }
          row.append(button)
          settings.parentElement.after(row)
        }
        // 空白会话没有 utilities 插槽，使用与原生右栏按钮共用的角落，在视图切换后自动恢复。
        function refresh() {
          const add = document.querySelector('button[aria-label="添加工作区"],button[aria-label="Add workspace"]')
          if (add && !add.parentElement.querySelector('[data-hs-files]')) {
            const files = document.createElement('button')
            files.type = 'button'
            files.dataset.hsFiles = ''
            files.className = add.className
            files.title = '浏览工作区文件'
            files.setAttribute('aria-label', files.title)
            files.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" aria-hidden="true"><path d="M3 16V5h7l2 3h8v3M3 20h16l3-9H6z"/></svg>'
            files.onclick = () => sendHostAction('files')
            add.before(files)
          }
          const corner = document.querySelector('[data-conversation-header-corner]')
          if (corner && !corner.querySelector('[data-hs-help]')) {
            const help = document.createElement('button')
            help.type = 'button'
            help.dataset.hsHelp = ''
            help.title = '使用指南与示例'
            help.setAttribute('aria-label', '使用指南与示例')
            help.innerHTML = '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" aria-hidden="true"><circle cx="8" cy="8" r="6.5"/><path d="M6.15 6.2a1.88 1.88 0 1 1 3.05 1.47C8.5 8.18 8 8.45 8 9.25M8 11.4v.1"/></svg>'
            help.onclick = () => sendHostAction('help')
            corner.prepend(help)
          }
          updateAccountMenu()
        }
        const observer = new MutationObserver(refresh)
        observer.observe(document.body, {childList: true, subtree: true, attributes: true, attributeFilter: ['aria-expanded']})
        refresh()
        return () => {
          observer.disconnect()
          document.querySelectorAll('[data-hs-help],[data-hs-restart],[data-hs-files]').forEach(node => node.remove())
          document.querySelectorAll('[data-hs-feedback]').forEach(node => {
            node.disabled = false
            node.parentElement.hidden = node.dataset.hsFeedback === 'true'
            delete node.dataset.hsFeedback
          })
        }
      }, 'hscredit: header controls')
    }

    // 与天枢会话框共用同一纸飞机轮廓，遮罩随平台主题切换前景色。
    const sendPlane = encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
      <path d="M36.221 214.17 L471.815 71.611 L150.772 272.14 Z"/>
      <path d="M161.191 284.816 L431.998 116.035 L247.565 322.672 L211.165 411.949 Z"/>
      <path d="M229.442 410.429 L259.105 337.703 L300.049 358.859 Z"/>
      <path d="M268.021 323.989 L484.157 82.297 L437.697 411.682 Z"/>
    </svg>`)

    // 使用宿主的语义色而非复制一份预设色卡，插件页、设置页和浮层继承同一套变量。
    const themeStyle = `
      [class*="_headerActions"]:has(> [data-hs-files]):not([class*="_headerActionsHidden"]) {max-width:92px}
      [data-conversation-header-corner] {gap:8px}
      /* 仅替换会话头的「更多」，会话行、页签以及消息评价仍用各自的原生菜单。 */
      [class*="_headerUtilities"]:has([data-hs-share-session]) > [data-slot-factory="contextMenu.button"] {display:none!important}
      [class*="_headerUtilities"]:has([data-hs-share-session]) [data-plugin="@deepseek-ai/dsh-experimental-liveshare"] > button {display:none!important}
      [data-hs-share-session] {
        display:inline-flex;align-items:center;gap:5px;height:28px;padding:0 8px;cursor:pointer;border-radius:var(--hs-radius);
        background:transparent;border:1px solid var(--hs-border);color:var(--hs-text);font-size:var(--hs-font-caption);
      }
      [data-hs-share-session]:is(:hover,:focus-visible) {background:var(--hs-hover);color:var(--hs-accent-text)}
      [data-hs-help] {
        display:grid;place-items:center;width:28px;height:28px;padding:0;cursor:pointer;
        background:transparent;color:var(--dsw-alias-label-secondary);border:0;border-radius:var(--dsw-radius-sm);
      }
      [data-hs-help]:is(:hover,:focus-visible) {background:var(--dsw-alias-interactive-bg-hover);color:var(--dsw-alias-brand-primary)}
      /* hscredit:theme.css */
      html[data-hs-theme] [data-composer-card] {
        background:var(--hs-surface)!important;border:1px solid var(--hs-border)!important;
        border-radius:var(--hs-radius)!important;box-shadow:none!important;
      }
      html[data-hs-theme] [data-composer-card]:focus-within {border-color:var(--hs-accent-text)!important}
      html[data-hs-theme] [data-composer-card] button[class*="_primary"] {
        --dsw-alias-button-info-fill:var(--hs-brand);--dsw-alias-button-info-hover:var(--hs-brand);
        --dsw-alias-label-on-color:var(--hs-on-brand);
        &:enabled:hover {filter:brightness(1.08)}
        /* DSH 复用主按钮。仅替换单路径的发送箭头，保留转圈、停止方块和继续图标。 */
        &:not([data-sending]):has(> svg > path:only-child) {
          width:32px;height:32px;padding:0;border:0;border-radius:50%;box-shadow:none;
          &:disabled:not([data-hs-offline] *) {opacity:.88}
          & > svg {display:none}
          &::before {
            content:'';width:24px;height:24px;background:currentColor;
            /* 将四块机翼的面积重心移到圆心。 */
            transform:translate(-10%,1.56%);
            mask:url("data:image/svg+xml,${sendPlane}") center / contain no-repeat;
          }
        }
      }
      html[data-hs-theme] .dssm-main-panel {font-size:var(--hs-font-body)}
      html[data-hs-theme] .dssm-main-panel :is(.dssm-skill-desc,.dssm-source-label) {color:var(--hs-muted)}
      /* 原生插件页有折叠和测量用的两套页头，同步放宽，保留它自己的吸顶和滚动容器。 */
      html[data-hs-theme] [data-plugin-panel] {
        --plugin-page-inset:clamp(14px,2.4vw,40px);--plugin-page-top-inset:20px;
      }
      html[data-hs-theme] [data-plugin-body]:has(> [role="tabpanel"]) {gap:16px}
      html[data-hs-theme] [data-plugin-body] > [data-plugin-bar] > header,
      html[data-hs-theme] [data-plugin-body] > [role="tabpanel"] {max-width:1680px;min-width:0}
      html[data-hs-theme] :is([data-dsh-market-root],[data-dsh-market-portal]) {
        --dsw-alias-settings-card-fill:var(--hs-surface);--dsw-alias-settings-card-stroke:var(--hs-border);
        --dshm-sticky-bg:var(--hs-page);
      }
      /* 旧会话热加载侧栏时只隐藏市场的独立导航行，保留插件页签。 */
      html[data-hs-theme] nav[class*="_panelList"] > [class*="_panelEntry"]:has(> button:is(
        [aria-label="插件市场"],[aria-label="Plugin Market"],[aria-label="プラグインマーケット"],[aria-label="Магазин плагинов"]
      )) {display:none!important}
      /* 首屏和热更新时策略可能尚未返回，赞助条、置顶推广与收录链接均不占位。 */
      html[data-hs-theme] :is([data-dsh-market-root],[data-dsh-market-portal]) :is(
        [class*="_sponsorSlot"],[class*="_sponsorWrap"],[data-sponsor-swap],
        [class*="_recentTile"]:has([class*="_recentSponsorLogo"]),a[rel~="sponsored"],a[class*="_submitLink"]
      ) {display:none!important}
      /* 已在“插件市场”页签中，合并重复标题行，保留右侧仓库和版本入口。 */
      html[data-hs-theme] [data-dsh-market-plugins-tab="true"]:not([data-dsh-market-fullscreen="true"]) {
        & > [class*="_head"] {
          flex-flow:row wrap;align-items:center;justify-content:space-between;
          border-bottom:1px solid var(--hs-line-soft);padding:4px 8px;margin-inline:0;
        }
        & [class*="_headTop"] {order:1;margin-left:auto}
        & [class*="_headTop"] > [class*="_titleRow"] {display:none}
        & [class*="_tabs"] {order:-1;margin-inline:-8px auto;gap:6px}
        & details[class*="_updateChecks"] {margin:4px 0}
        /* 保留自然换行供市场测量。宽屏缩到侧栏后，收起状态只占一行。 */
        & [class*="_catsRow"]:has([data-icon*="chevron-down"]) > [class*="_catsWrap"] {
          max-height:28px;overflow-y:auto;scrollbar-width:thin;
        }
        @container (width < 460px) {
          & [class*="_tabs"] {gap:2px}
          & [class*="_tabs"] > button {padding-inline:6px}
          & button[class*="_headMore"] {padding-inline:4px;min-width:28px}
        }
        & > [class*="_body"] {padding-block:14px 32px}
      }
      html[data-hs-theme] [data-dsh-market-root] {
        & button[class*="_tab"][class*="_on"] {color:var(--hs-accent-text);font-weight:600}
        & button[class*="_tab"][class*="_on"]::after {background:var(--hs-brand)}
        & button[data-chip] {min-height:26px;padding-inline:10px;white-space:nowrap;flex:none}
        & button:is([data-chip][class*="_active"],[class*="_viewOn"],[class*="_setSegOn"]) {
          color:var(--hs-on-brand);background:var(--hs-brand);box-shadow:none;
        }
        & button[class*="_installBtn"]:enabled {color:var(--hs-accent-text);border:1px solid var(--hs-border);box-shadow:none}
        & button[class*="_installBtn"]:enabled:is(:hover,:focus-visible) {background:var(--hs-brand);color:var(--hs-on-brand)}
        & :is([class*="_recentTile"],[class*="_masonryCol"] > div):is(:hover,:focus-within) {border-color:var(--hs-accent-text)}
        & [class*="_masonry"] {gap:14px}
        & button:is([data-chip],[class*="_tab"]):focus-visible {outline:2px solid var(--hs-accent-text);outline-offset:1px}
        & button[data-chip]:not([class*="_active"]):enabled:hover {background:var(--hs-accent-soft);color:var(--hs-accent-text)}
      }
      html[data-hs-theme] :is([data-dsh-market-root],[data-dsh-market-portal])
        :is([class*="_recentRow"],[class*="_cardShots"],[class*="_shots"]) {
        scrollbar-width:thin;scrollbar-color:var(--hs-scrollbar-thumb) var(--hs-scrollbar-track);
      }
      html[data-hs-theme] :is([role="menu"],[role="listbox"],[data-menu-popup],select,option) {
        background-color:var(--hs-surface)!important;color:var(--hs-text)!important;border-color:var(--hs-border)!important;
      }
      html[data-hs-theme] :is([role="menuitem"],[role="option"]):not([aria-disabled=true]):is(:hover,:focus-visible,[data-highlighted]) {
        background-color:var(--hs-hover)!important;color:var(--hs-accent-text)!important;
      }
      /* 会话页签沿用 Harness 原生的主题色文字和底部指示线。 */
      html[data-hs-theme] :not([data-conversation-tabs]) > [role="tab"][aria-selected=true],
      html[data-hs-theme] [role="option"][aria-selected=true] {
        background:var(--hs-brand)!important;color:var(--hs-on-brand)!important;
      }
      html[data-hs-theme] [role="option"][id^="dsh-slash-option-"][aria-selected=true] {
        background:var(--hs-brand)!important;color:var(--hs-on-brand)!important;
      }
      html[data-hs-theme] [role="option"][id^="dsh-slash-option-"][aria-selected=true] > span {
        color:inherit;
      }
      html[data-hs-theme] [id^="dsh-slash-option-hscredit-"] > [class*="_itemName"] {max-width:58%}
      [role="option"] > span:has(> .hs-dataset-node) {
        width:34px;flex:none;margin-inline-start:min(calc(var(--hs-depth) * 18px), 28%);
      }
      .hs-dataset-node {display:inline-flex;align-items:center;justify-content:flex-end;width:100%}
      .hs-dataset-toggle {display:inline-grid;place-items:center;width:20px;height:24px;cursor:pointer}
      .hs-dataset-toggle:hover {background:color-mix(in srgb, currentColor 12%, transparent)}
      /* 仅压缩带技能的斜杠菜单，保留原生高度限制、滚动、键盘顺序和选中状态。 */
      html[data-hs-theme] [data-trigger-menu] [role="listbox"]:has([id^="dsh-slash-option-skill-"]) > [role="option"] {
        min-height:clamp(24px, 2.7vh, 27px);padding-block:2px;
      }
      html[data-hs-theme] [data-trigger-menu] [role="listbox"]:has([id^="dsh-slash-option-skill-"]) > [role="presentation"] {
        min-height:18px;padding-block:2px 0;margin-top:1px;
      }
      html[data-hs-theme] :is([role="tab"],[role="tablist"],[role="dialog"],[data-message-bubble],[data-quote-preview],
        .hs-source-preview,.hs-source-preview button,.hscredit-context-actions button,.hs-context-tag) {border-radius:var(--hs-radius)!important}
      html[data-hs-theme] :is(button,a,input,select,textarea):focus-visible {outline-color:var(--hs-accent-text)}
    `

    function installTheme(ctx) {
      ctx.effect(() => {
        let face, style, dark
        const root = document.documentElement
        const originals = new Map()
        const previousTheme = root.dataset.hsTheme
        let scheme = root.style.colorScheme
        let nativeDark = document.body.hasAttribute?.('data-ds-dark-theme')
        function applyScheme() {
          if (dark === undefined) return
          root.dataset.hsTheme = dark ? 'dark' : 'light'
          root.style.colorScheme = root.dataset.hsTheme
          document.body.toggleAttribute('data-ds-dark-theme', dark)
        }
        function receive(event) {
          const message = event.data
          if (!trusted(event)) return
          if (message.type === 'font' && !face && message.font instanceof ArrayBuffer) {
            const bytes = message.font
            if (bytes.byteLength < 4 || bytes.byteLength > 5000000 || new DataView(bytes).getUint32(0) !== 0x774f4632) return
            face = new FontFace('AlimamaFangYuanTiVF', bytes, {weight:'100 900'})
            face.load().then(font => {if (font === face) document.fonts.add(font)}).catch(() => {face = null})
            return
          }
          if (!['theme','init'].includes(message.type) || !message.theme?.vars) return
          const {vars, variation} = message.theme
          if (!style) {
            style = document.createElement('style')
            style.textContent = themeStyle
            document.head.append(style)
          }
          for (const [key,value] of Object.entries({...vars, variation})) {
            if (!/^[a-z-]{1,30}$/.test(key) || typeof value !== 'string' || value.length > 250 || /[{};@\\]|url\(|var\(|image-set\(/i.test(value)) continue
            if (key === 'brand' && !/^[a-z0-9#(),. ]+$/i.test(value.replaceAll('-gradient', ''))) continue
            const property = key === 'brand' ? 'background' : key === 'variation' ? 'font-variation-settings' :
              key.endsWith('-font') ? 'font-family' : key.startsWith('font-') || key === 'radius' ? 'font-size' : 'color'
            if (!CSS.supports(property, value)) continue
            const name = '--hs-' + key
            if (!originals.has(name)) originals.set(name, [root.style.getPropertyValue?.(name), root.style.getPropertyPriority?.(name)])
            root.style.setProperty(name, value)
          }
          dark = message.theme.dark === true
          applyScheme()
        }
        window.addEventListener('message', receive)
        const off = ctx.on('theme/change', snapshot => {
          // 插件启用期间原生主题仍可能随设置或操作系统切换。
          scheme = snapshot.active.colorScheme
          nativeDark = scheme === 'dark'
          queueMicrotask(applyScheme)
        })
        return () => {
          window.removeEventListener('message', receive)
          off()
          style?.remove()
          if (face) document.fonts.delete(face)
          face = null
          dark = undefined
          for (const [name, [value, priority]] of originals) {
            if (value) root.style.setProperty(name, value, priority)
            else root.style.removeProperty?.(name)
          }
          if (style) {
            if (previousTheme === undefined) delete root.dataset.hsTheme
            else root.dataset.hsTheme = previousTheme
            root.style.colorScheme = scheme
            document.body.toggleAttribute('data-ds-dark-theme', nativeDark)
          }
        }
      }, 'hscredit: platform theme')
    }

    const tasks = [
      {id: 'datasets', label: '查看平台数据集',
        prompt: '帮我查一下平台有哪些数据集，列出名称、类型、版本和规模。只查目录，不读取样本。'},
      {id: 'profile', label: '诊断数据质量',
        prompt: '帮我检查数据质量。先定位表格数据集，多个候选时让我选择。找出缺失严重、取值单一或可能泄漏标签的字段，给出统计依据和处理建议。'},
      {id: 'trend', label: '按月排查坏率波动',
        prompt: '帮我按月分析坏样本率的变化。先核对数据集、日期字段和坏样本定义，再对比每月样本量、有效标签数和坏率，指出值得排查的月份和原因。'},
      {id: 'plan', label: '配置模型对比任务',
        prompt: '帮我配置逻辑回归和 WOE 评分卡的对比任务。查数据集和字段，核对标签、决策时可用的特征和留出比例，预检配置并说明还缺哪些信息。先不提交。'},
      {id: 'run', label: '执行已确认的任务',
        prompt: '请执行我已确认的任务方案。先核对数据版本和参数，预检通过后只提交一次，返回任务编号和状态。方案不明确、版本有变或已提交过时，先向我确认。'},
      {id: 'jobs', label: '跟踪最近任务和结果',
        prompt: '请查平台最近的任务，列出编号、状态和进度。帮我分析最近一项已结束的任务，根据实际结果解读关键指标或排查失败原因，不要重跑。'},
      {id: 'flow', label: '搭建评分卡流程画布',
        prompt: '帮我搭建 WOE 评分卡流程画布。先核对数据版本、标签和特征，再生成流程并校验连线，说明如何隔离训练集和测试集。先不保存或运行。'},
    ]
    const tutorials = [
      {id: 'concept', label: '为什么要看 KS 和 AUC？',
        prompt: 'KS 和 AUC 分别衡量什么？用一个简单例子说明为什么要对照测试集看。'},
      {id: 'web', label: '在 Web 上查看分箱坏率',
        prompt: '请演示在 HSCredit Web 上怎样查看分箱坏样本率。说明菜单、按钮和结果核对方法，只演示，不运行任务。'},
      {id: 'python', label: '用 Python 评估一条规则',
        prompt: '请用虚构数据给一个可运行的 HSCredit Python 示例，演示用 Rule.report 评估评分低于 600 的规则，解释命中占比和坏样本率。'},
    ]
    // 菜单和工具抽屉都在选区末尾分行插入，保留用户填写的参数、引用和草稿版本校验。
    function insertPrompt(inputActions, prompt) {
      const span = inputActions.captureInsertion()
      const text = (span.end ? '\n' : '') + prompt
      return inputActions.insertText(text, {...span, start: span.end})
    }
    function TaskMenu({inputActions, useInput}) {
      const [open, setOpen] = useState(false)
      const locked = useInput(state => state.phase !== 'plain')
      function choose(id) {
        setOpen(false)
        const item = tasks.find(row => row.id === id) || tutorials.find(row => row.id === id)
        if (locked || !item) return
        if (insertPrompt(inputActions, item.prompt)) inputActions.persistDraft()
      }
      return h(Menu, {
        open, items: [{type: 'label', id: 'tip', text: '选择后填入草稿'}, ...tasks,
          {type: 'label', id: 'learn', text: '答疑与演示'}, ...tutorials], onSelect: choose,
        onClose: () => setOpen(false), side: 'bottom', align: 'end', portal: true, dense: true,
        anchor: h('button', {
          type: 'button', className: 'hscredit-examples', disabled: locked,
          'aria-label': '常用任务', title: '选择常用任务或示例，填入草稿', 'aria-haspopup': 'menu', 'aria-expanded': open,
          onClick: () => setOpen(!open),
        },
        h('style', null, `
          .hscredit-examples {display:inline-flex;align-items:center;gap:3px;white-space:nowrap;border:0;
            background:transparent;color:var(--dsw-alias-label-secondary);cursor:pointer;font:inherit;
            font-size:13px;height:28px;padding:0 6px;border-radius:8px}
          .hscredit-examples:is(:hover,[aria-expanded=true]) {background:var(--dsw-alias-interactive-bg-hover);
            color:var(--dsw-alias-label-primary)}
          .hscredit-examples:disabled {opacity:.55;cursor:not-allowed}
          @media (max-width:460px) {.hscredit-examples span {display:none}}
        `),
        h('span', null, '常用'), '任务', h(IconChevronDownOutlineRegular, {size: 12})),
      })
    }

    // DSH 原生引用会被序列化为 Markdown。只接管衡枢的页面和控件，普通引用仍由 DSH 渲染。
    const prefix = '衡枢业务上下文'
    const contextPattern = () => /^> 衡枢业务上下文[^\n]*\n> \x60{3}json\n(?:> [^\n]*\n)+?> \x60{3}(?=\s|$)/gm
    function decodeQuote(text) {
      const clean = text.replace(/^> ?/gm, '')
      const fence = '\n\x60\x60\x60json\n'
      const start = clean.indexOf(fence)
      if (!clean.startsWith(prefix) || start < 0 || !clean.endsWith('\n\x60\x60\x60')) return
      try {
        const data = JSON.parse(clean.slice(start + fence.length, -4))
        if (data?.application !== 'hscredit' || !Array.isArray(data.selection) || !data.selection.every(Boolean)) return
        const title = data.page?.title
        const block = data.selection[0] || data.page?.actualData
        if (typeof title !== 'string' || !title || typeof block?.html !== 'string' || !block.html) return
        const label = typeof block.label === 'string' && block.label.trim() || title
        return {data, block, title, label}
      } catch { /* 非结构化引用使用默认渲染。 */ }
    }

    // 内置 MCP 由 Host 插件注册。这里只读状态、探测工具和修改开关，不向客户端传递地址或认证头。
    const connectorTools = {
      datasets: '平台数据集', profile: '数据质量诊断', trend: '分期趋势分析', rule_compare: '规则对比',
      recent_jobs: '最近任务', jobs: '当前版本任务', plan_job: '任务配置预检',
      guide: '使用指南', fields: '字段查询', target: '标签分布', binning: '分箱统计',
      skills: '技能目录', run_skill: '执行技能', export_skill: '导出技能图表与工作簿', submit_job: '提交任务', job: '任务进度与结果',
      flow_catalog: '算子目录', flow_operator: '算子详情', flow_template: '生成模板',
      flow_list: '画布列表', flow_get: '读取画布', flow_validate: '校验画布',
      flow_save: '保存画布', flow_run: '运行画布', flow_result: '流程结果',
    }
    function CreditConnector({remote}) {
      const {Button, Switch} = require('@deepseek-ai/dsh-client-ui-primitives/client')
      const [settings, setSettings] = useState(null)
      const [status, setStatus] = useState(null)
      const [tools, setTools] = useState(null)
      const [busy, setBusy] = useState('')
      const [message, setMessage] = useState('')
      const [error, setError] = useState('')
      const lifetime = useRef(null)
      const ns = 'hscredit-connector'
      const enabled = settings?.value.enabled === true
      useEffect(() => {
        const controller = new AbortController()
        lifetime.current = controller
        const {signal} = controller
        const stream = remote.$stream({
          name: '衡枢真信 MCP', open: cancel => remote.mcpManager.watch(cancel),
          ended: () => Error('连接状态已中断'),
        })
        async function follow() {
          for await (const item of stream) {
            const row = item.value.find(entry => entry.name === 'hscredit' && entry.configured)
            if (!signal.aborted) setStatus(row?.status || null)
            item.accept()
          }
        }
        async function read() {
          const result = await remote.settings.describe()
          const entry = result.ok && result.value.namespaces.find(row => row.ns === ns)
          if (!entry) throw Error('未找到衡枢连接器')
          if (!signal.aborted) setSettings(previous => previous?.revision > entry.revision ? previous : entry)
        }
        function unavailable() {
          if (!signal.aborted) setError('无法读取内置连接器，请重新打开连接器页。')
        }
        const unsubscribe = remote.$on('settings/document-updated', key => {
          if (key === ns) read().catch(unavailable)
        })
        Promise.all([read(), follow()]).catch(unavailable)
        return track(() => {controller.abort(); unsubscribe(); void stream.dispose()})
      }, [remote])
      useEffect(() => {
        if (!enabled) {setTools(null); setMessage('')}
      }, [enabled])
      async function run(action) {
        if (busy) return
        const {signal} = lifetime.current
        setBusy(action); setMessage(''); setError('')
        try {
          if (action === 'toggle') {
            const result = await remote.settings.mutate(ns, [{op:'set', path:['enabled'], value:!enabled}], settings.revision)
            if (!result.ok) throw Error('切换失败')
            if (!signal.aborted) setSettings(previous => previous?.revision > result.value.revision ? previous : result.value)
            return
          }
          const result = await remote.mcpManager.probe('hscredit', signal)
          if (signal.aborted) return
          const probe = result.ok && result.value
          if (!probe?.ok || probe.serverInfo?.name !== 'hscredit' || !probe.toolNames.includes('hscredit_guide')) {
            throw Error('工具发现失败')
          }
          if (action === 'tools') setTools(probe.toolNames)
          else setMessage('连接成功，发现 ' + probe.toolNames.length + ' 个工具，耗时 ' + probe.durationMs + ' ms。')
        } catch {
          if (!signal.aborted) setError(action === 'toggle' ? '切换失败，请重新打开连接器页后重试。' : '连接测试失败，请确认衡枢平台正在运行。')
        } finally {if (!signal.aborted) setBusy('')}
      }
      const state = settings && !enabled ? 'disabled' : status?.state || (!settings && !error ? 'loading' : 'unavailable')
      const label = {loading:'读取中', disabled:'已停用', connected:'已连接', connecting:'连接中', reconnecting:'正在重连', failed:'连接失败'}[state] || '未连接'
      return h('section', {className:'hs-connector', 'aria-label':'衡枢内置连接器'},
        h('style', null, `
          .hs-connector {color:var(--dsw-alias-label-primary);font-size:var(--hs-font-body,14px);line-height:1.5}
          .hs-connector h3 {color:var(--dsw-alias-label-secondary);font-size:inherit;font-weight:500;margin:0 0 10px}
          .hs-connector p {color:var(--dsw-alias-label-secondary);margin:3px 0;font-size:var(--hs-font-caption,13px)}
          .hs-connector .hs-row,.hs-connector .hs-actions {display:flex;align-items:center;gap:10px;flex-wrap:wrap}
          .hs-connector .hs-server-icon {box-sizing:border-box;width:48px;height:48px;padding:6px;object-fit:contain;border:1px solid var(--dsw-alias-border-l3);border-radius:var(--dsw-radius-lg)}
          .hs-connector .hs-summary {flex:1 1 220px}
          .hs-connector .hs-actions {margin-left:auto}
          .hs-connector .hs-state {margin-left:10px;font-size:var(--hs-font-caption,13px);color:var(--dsw-alias-label-secondary)}
          .hs-connector [role=alert],.hs-connector [data-state=failed] {color:var(--dsw-alias-state-error-primary)}
          .hs-connector [data-state=connected] {color:var(--dsw-alias-state-success-primary)}
          .hs-connector .hs-tools-list {list-style:none;padding:0;margin:10px 0;display:grid;gap:4px 20px;grid-template-columns:repeat(auto-fit,minmax(min(270px,100%),1fr))}
          .hs-connector li {display:flex;justify-content:space-between;gap:8px;padding:4px 0;border-bottom:1px solid var(--dsw-alias-border-l1)}
          .hs-connector code {overflow-wrap:anywhere;color:var(--dsw-alias-label-secondary);font-size:var(--hs-font-caption,13px)}
        `),
        h('h3', null, '内置连接器'),
        h('div', {className:'hs-row'},
          h('img', {className:'hs-server-icon', src:'plugins/dsh-hscredit-context/assets/hscredit-logo.svg',
            alt:'', draggable:false, 'aria-hidden':true}),
          h('div', {className:'hs-summary'},
            h('strong', null, '衡枢真信 MCP'), h('span', {role:'status', className:'hs-state','data-state':state}, label),
            h('p', null, '查数据集、诊断风险、搭建流程、配置和执行任务。')),
          h('div', {className:'hs-actions'},
            h(Button, {size:'sm', variant:'outline', disabled:!enabled || !!busy, 'aria-expanded':!!tools,
              onClick:() => tools ? setTools(null) : run('tools')}, tools ? '收起工具' : '查看工具'),
            h(Button, {size:'sm', variant:'outline', disabled:!enabled || !!busy,
              onClick:() => run('probe')}, busy === 'probe' ? '测试中…' : '测试连接'),
            h(Switch, {checked:enabled, label:'启用衡枢真信 MCP', disabled:!settings || !!busy, onChange:() => run('toggle')}))),
        error && h('p', {role:'alert'}, error),
        message && h('p', {role:'status'}, message),
        tools && h('p', null, '共 ' + tools.length + ' 个工具，可用范围取决于会话模式。' +
          (tools.includes('hscredit_datasets') && tools.includes('hscredit_recent_jobs')
            ? '标准模式可直接查数据集和任务。输入 / 选择技能，用 @ 指定数据版本。' : '本次连接未提供完整的平台目录查询。')),
        tools && h('ul', {className:'hs-tools-list'}, ...tools.map(name =>
          h('li', {key:name}, h('span', null, connectorTools[name.replace(/^hscredit_/, '')] || '平台工具'), h('code', null, name)))))
    }

    function registerConnector(ctx) {
      const {createPortal} = require('react-dom')
      if (!createPortal) return
      // 官方自定义服务器为独占槽，使用 actions 列表的生命周期挂载内置区域，保留添加、导入和编辑入口。
      function ConnectorSection({remote}) {
        const anchor = useRef(null)
        const [container, setContainer] = useState(null)
        useEffect(() => {
          const tab = anchor.current?.closest('[data-connectors]')
          if (!tab) return
          const node = document.createElement('div')
          tab.insertBefore(node, tab.querySelector(':scope > [data-slot="connectors.custom"]'))
          setContainer(node)
          return track(() => node.remove())
        }, [])
        return h(require('react').Fragment, null, h('span', {hidden:true, ref:anchor}),
          container && createPortal(h(CreditConnector, {remote}), container))
      }
      ctx.inject(['remote', 'remote.settings', 'remote.mcpManager'], scope => {
        const remote = scope.remote
        scope.slots.inject('connectors.actions', () => scope.slots.register({
          name:'connectors.actions', id:'hscredit-connector', inject:() => ({remote}),
        }, ConnectorSection))
      })
    }

    function registerMessageTags(ctx) {
      ctx.inject(['uiConversation'], scope => {
        scope.effect(() => scope.uiConversation.userText.register({
          id: 'hscredit-context', order: -20,
          match(text, from) {
            const pattern = contextPattern()
            pattern.lastIndex = from
            for (let match; (match = pattern.exec(text));) {
              if (decodeQuote(match[0])) return {id: 'hscredit-context', start: match.index, end: pattern.lastIndex, data: {text: match[0]}}
            }
          },
        }), 'hscredit: message context')
      })
      ctx.slots.inject('conversation.user.text.node', () => ctx.slots.register({
        name: 'conversation.user.text.node', key: 'hscredit-context', priority: 100,
      }, ({node}) => contextTag(decodeQuote(node.data.text))))
    }

    function contextTag(quote, remove, disabled) {
      return quote && h('span', {className: 'hs-context-tag', key: quote.id},
        h('button', {type: 'button', title: quote.title, 'aria-label': '预览引用 ' + quote.label,
          onClick: () => previewQuote(quote)}, quote.label),
        remove && h('button', {type: 'button', 'aria-label': '移除引用 ' + quote.label, onClick: remove, disabled}, '×'))
    }

    // 静态图层由原平台按随机编号读取，不能从模型回复、消息 HTML 或外部链接加载图片。
    function previewImages(key, done) {
      const sessionId = hostSession
      const requestId = crypto.randomUUID()
      const timer = setTimeout(() => finish(null), 3000)
      const release = track(() => {
        clearTimeout(timer)
        window.removeEventListener('message', receive)
      })
      function finish(images) {
        release()
        if (sessionId === hostSession) done(images)
      }
      function receive(event) {
        const data = event.data
        if (trusted(event) && data.type === 'preview-images' && data.sessionId === sessionId && data.requestId === requestId) {
          finish(data.images)
        }
      }
      window.addEventListener('message', receive)
      parent.postMessage({channel, type: 'preview-visuals', key, sessionId, requestId}, origin)
    }

    // 统计值只能写入文本节点。历史消息不能用它增加标签、样式、事件或链接。
    function previewTable(target, data, detail) {
      const {widths, aligns, height, header, rows} = data
      if (!Array.isArray(widths) || !widths.length || widths.length > 2048 ||
          !widths.every(n => Number.isFinite(n) && n >= 0 && n <= 50000) ||
          !Array.isArray(rows) || rows.length * widths.length > 50000 ||
          !rows.every(row => Array.isArray(row) && row.length === widths.length && row.every(value => typeof value === 'string')) ||
          !Array.isArray(header) || header.length > 32 ||
          !header.every(row => Array.isArray(row) && row.length <= widths.length && row.every(cell => typeof cell?.text === 'string'))) return
      const table = element('table'), group = element('colgroup')
      const total = widths.reduce((a, b) => a + b, 0) || 1
      table.style.width = data.wide && !detail ? total + 'px' : '100%'
      for (const width of widths) {
        const col = element('col')
        col.style.width = detail ? Math.max(108, Math.min(440, width)) + 'px' : (width / total * 100) + '%'
        group.append(col)
      }
      table.append(group)
      const align = i => ['left','center','right'].includes(aligns?.[i]) ? aligns[i] : 'left'
      const head = table.createTHead()
      for (const line of header) {
        const tr = head.insertRow()
        for (const cell of line) {
          const th = element('th', cell.text)
          th.title = cell.text
          if (Number.isInteger(cell.cols)) th.colSpan = Math.max(1, Math.min(cell.cols, widths.length))
          if (Number.isInteger(cell.rows)) th.rowSpan = Math.max(1, Math.min(cell.rows, header.length))
          th.style.textAlign = header.length === 1 ? align(tr.cells.length) : 'center'
          tr.append(th)
        }
      }
      const body = table.createTBody()
      for (const line of rows) {
        const tr = body.insertRow()
        if (Number.isFinite(height)) tr.style.height = Math.min(height, 500) + 'px'
        line.forEach((value, i) => {
          const td = tr.insertCell()
          td.textContent = value
          td.title = value
          td.style.textAlign = align(i)
        })
      }
      target.replaceChildren(table)
      // 无脚本沙箱中用 CSS 还原原表滚动位置，未支持的浏览器从首行开始。
      if (!detail && (data.top || data.left)) {
        const anchor = element('span')
        anchor.style.cssText = 'position:absolute;opacity:0;pointer-events:none;width:1px;height:1px;scroll-initial-target:nearest'
        for (const key of ['top','left']) if (Number.isInteger(data[key])) anchor.style[key] = Math.min(1000000, Math.max(0, data[key])) + 'px'
        target.append(anchor)
      }
    }

    // 历史消息可能是手工输入的。预览只保留快照格式允许的标签和类名，不执行引用中的脚本。
    function webPreview(block, fit, single, status, detail) {
      const fragment = document.createElement('template')
      fragment.innerHTML = block.html
      for (const node of fragment.content.querySelectorAll('*')) {
        if (!/^(main|button|div|span|h[1-6])$/.test(node.localName) || node.namespaceURI !== 'http://www.w3.org/1999/xhtml') {
          node.remove()
          continue
        }
        for (const attr of [...node.attributes]) if (attr.name !== 'class') node.removeAttributeNode(attr)
        if (node.localName === 'button') node.disabled = true
      }
      const frame = document.createElement('iframe')
      frame.title = '网页预览'
      frame.setAttribute('sandbox', '')
      frame.referrerPolicy = 'no-referrer'
      const css = typeof block.css === 'string' ? block.css.replace(/<\/style/gi, '<\\/style') : ''
      const width = Number(block.width)
      const region = block.layout === 'region'
      const reflow = single && !region
      const canFit = !detail && (reflow || (width > 0 && Number.isFinite(width) && CSS.supports('zoom', 'calc(1px / 1px)')))
      if (detail) {
        const panels = [...fragment.content.querySelectorAll('div.stats-preview')]
        const sections = panels.map(panel => {
          const section = element('section')
          section.append(element('strong', panel.textContent), panel)
          return section
        })
        fragment.content.replaceChildren(...sections)
      }
      const scroll = getComputedStyle(fit.closest('dialog') || document.body).scrollbarColor
      const scrollbar = scroll && !/[;{}<>]/.test(scroll) && CSS.supports('scrollbar-color', scroll) ? 'scrollbar-color:' + scroll + ';' : ''
      const head = '<!doctype html><html><head><meta charset="utf-8">' +
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'">' +
        '<style>html{' + scrollbar + 'scrollbar-width:thin;color-scheme:' + (document.documentElement.dataset.hsTheme === 'dark' ? 'dark' : 'light') + '}' +
        (reflow ? 'body{margin:0;box-sizing:border-box;display:grid;justify-items:safe center;align-items:safe center;min-height:100vh}' :
          'body{margin:0;padding:0}main{margin-inline:auto!important} .chart-preview img{display:block;width:100%;height:100%}') +
        css + '\n*{animation:none!important;transition:none!important}' +
        (detail ? `
          body{padding:12px}
          section+section{margin-top:18px}
          section strong{display:block;margin:0 0 10px;font:600 13px/1.5 sans-serif;color:inherit}
          body section .stats-preview{position:relative;inset:auto;width:100%;height:auto;max-height:calc(100dvh - 60px);font-size:13px}
          body .stats-preview :is(td,th){white-space:normal;overflow-wrap:anywhere;line-height:1.6;padding:7px 10px}
        ` : '')
      fit.hidden = !canFit
      function render(fitted) {
        fit.textContent = fitted ? '原始大小' : '适应宽度'
        fit.onclick = () => render(!fitted)
        // 单条文字换行。整页和面板共用一套等比缩放，原始大小按内容的真实宽高滚动。
        const layout = reflow
          ? 'body{padding:16px;grid-template-columns:minmax(0,1fr)}body>.item{max-width:100%;height:auto;white-space:normal;overflow-wrap:anywhere}'
          : 'main{zoom:min(1,calc((100vw - 12px) / ' + width + 'px))}'
        frame.srcdoc = head + (fitted ? layout : '') + '</style></head><body>' + fragment.innerHTML + '</body></html>'
      }
      function tables(source) {
        for (const [id, value] of Object.entries(source || {})) {
          if (!/^p\d{1,6}$/.test(id) || value?.kind !== 'stats') continue
          const target = fragment.content.querySelector('.stats-preview.' + id)
          if (target) previewTable(target, value, detail)
        }
      }
      if (region) tables(block.tables)
      if (region && block.visualKey) {
        previewImages(block.visualKey, images => {
          if (!frame.isConnected) return
          tables(images)
          for (const [id, src] of Object.entries(images || {})) {
            if (!/^p\d+$/.test(id) || typeof src !== 'string' || !/^data:image\/png;base64,[A-Za-z0-9+/]+=*$/.test(src)) continue
            const target = fragment.content.querySelector('.chart-preview.' + id)
            if (!target) continue
            const image = document.createElement('img')
            image.alt = target.textContent
            image.src = src
            target.replaceChildren(image)
          }
          if (!images) status.textContent = '本机快照已失效，重新点选可恢复完整预览'
          render(canFit)
        })
      } else render(canFit)
      return frame
    }

    function element(tag, text) {
      const node = document.createElement(tag)
      if (text) node.textContent = text
      if (tag === 'button') node.type = 'button'
      return node
    }

    // 旧 LiveShare 链接由原生服务管理。只给本次已握手的弹窗返回展示字段和受限操作。
    function liveHistory(port, targetSessionId, menus) {
      const ids = new Set()
      const release = track(() => port.close())
      port.onmessage = async ({data}) => {
        const {action, requestId, id, minutes} = data
        if (action === 'close') return release()
        if (action === 'open') {
          openNativeShare(targetSessionId, menus)
          return release()
        }
        const shares = runtime.get('remote.liveshareShares')
        const respond = (value, error) => port.postMessage({requestId, value, error})
        try {
          if (!shares) return respond(null, '原生 LiveShare 已停用')
          if (action === 'list') {
            const result = await shares.list()
            if (!result.ok) return respond(null, '无法读取 LiveShare 记录')
            ids.clear()
            return respond(result.value.shares.map(item => {
              ids.add(item.shareId)
              return {id:item.shareId, excerpt:item.sessionTitle, url:item.link, live:true,
                created_at:item.createdAt, expires_at:item.expiresAt, online:item.online}
            }))
          }
          if (!ids.has(id)) return respond(null, '请刷新分享记录')
          if (action === 'stop') {
            const result = await shares.stop({shareId:id})
            if (!result.ok) return respond(null, '停止 LiveShare 失败，请重试')
            ids.delete(id)
            return respond({pending:result.value.relay === 'unreachable'})
          }
          if (action === 'expiry' && [60, 1440, 10080, null].includes(minutes)) {
            const result = await shares.updatePermissions({shareId:id, ttlMinutes:minutes})
            if (!result.ok) return respond(null, '修改 LiveShare 有效期失败')
            return respond({expires_at:result.value.expiresAt})
          }
          respond(null, '无效的分享操作')
        } catch { respond(null, 'LiveShare 暂时不可用') }
      }
      return release
    }

    let cancelShare
    async function openShare(targetSessionId, title, menus) {
      if (disposed || !targetSessionId) return
      if (!initialized || !hostSession || !origin) return menus.notify('工作台连接中，请稍后重试')
      cancelShare?.()
      const sessionId = hostSession
      const controller = new AbortController()
      const release = track(() => controller.abort())
      cancelShare = release
      const message = {channel, type:'share-preview', sessionId, targetSessionId, title}
      try {
        const url = new URL('api/hscredit/share-preview', document.baseURI)
        url.searchParams.set('sessionId', targetSessionId)
        url.searchParams.set('format', 'timeline')
        const response = await fetch(url, {signal:controller.signal})
        if (!response.ok) throw Error()
        message.events = (await response.json()).events
      } catch {
        message.error = '无法读取当前会话，仍可管理历史分享。'
      }
      if (controller.signal.aborted) return
      release()
      if (disposed || sessionId !== hostSession) return
      if (runtime.get('remote.liveshareShares')) {
        const {port1, port2} = new MessageChannel()
        cancelShare = liveHistory(port1, targetSessionId, menus)
        parent.postMessage({...message, livePort:port2}, origin, [port2])
      } else parent.postMessage(message, origin)
    }

    // 原生协作窗口仍由 LiveShare 提供。只有用户明确选择协作时才切换到对应会话。
    function openNativeShare(sessionId, menus) {
      if (!runtime.get('remote.liveshareShares')) return menus.notify('请在插件中启用 DSH LiveShare')
      const selector = '[data-hs-share-session="' + CSS.escape(sessionId) + '"]'
      function open() {
        const header = document.querySelector(selector)?.closest('[class*="_headerUtilities"]')
        const button = header?.querySelector('[data-plugin="@deepseek-ai/dsh-experimental-liveshare"] button')
        if (!button) return false
        cancelShare?.()
        button.click()
        return true
      }
      if (open()) return
      const observer = new MutationObserver(open)
      const timer = setTimeout(() => {
        cancelShare()
        menus.notify('未能打开 LiveShare，请切换到目标会话重试')
      }, 6000)
      cancelShare = track(() => { observer.disconnect(); clearTimeout(timer); cancelShare = undefined })
      observer.observe(document.body, {childList:true, subtree:true, attributes:true, attributeFilter:['data-hs-share-session']})
      runtime.uiWorkspace.openSession(sessionId)
    }

    function previewQuote({data, block, title, label}) {
      const dialog = element('dialog')
      dialog.className = 'hs-source-preview'
      if (block.layout === 'region' && Number.isFinite(block.width) && Number.isFinite(block.height)) {
        dialog.style.width = 'min(94vw,' + Math.max(840, block.width + 18) + 'px)'
        dialog.style.height = 'min(90dvh,' + Math.max(430, block.height + 158) + 'px)'
      }
      const header = element('header'), close = element('button', '×')
      const caption = label === title ? title : title + ' · ' + label
      dialog.setAttribute('aria-label', caption)
      close.setAttribute('aria-label', '关闭预览')
      close.onclick = () => dialog.close()
      header.append(element('strong', caption), close)
      dialog.addEventListener('close', track(() => dialog.remove()), {once: true})
      dialog.onclick = event => {
        if (event.target !== dialog) return
        const rect = dialog.getBoundingClientRect()
        if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close()
      }
      const toolbar = element('nav'), footer = element('footer'), status = element('span')
      const fit = element('button'), copy = element('button', '复制内容')
      let body = element('pre')
      copy.onclick = async () => {
        try { await navigator.clipboard.writeText(body.textContent); copy.textContent = '已复制' }
        catch { copy.textContent = '请选中文字复制' }
      }
      footer.append(status, fit, copy)
      for (const [name, content] of [
        ['网页预览', block.html], ['统计表', (block.tables || block.localTables) && block.html], ['HTML', block.html], ['CSS', block.css],
        ['JavaScript', block.javascript], ['完整上下文', JSON.stringify(data, null, 2)],
      ]) {
        if (typeof content !== 'string' || !content) continue
        const tab = element('button', name)
        tab.onclick = () => {
          for (const child of toolbar.children) child.setAttribute('aria-pressed', String(child === tab))
          const preview = name === '网页预览' || name === '统计表'
          fit.hidden = true
          fit.onclick = null
          const next = preview ? webPreview(block, fit, data.selection.length > 0, status, name === '统计表') : element('pre', content)
          body.replaceWith(next)
          body = next
          status.textContent = (data.truncated ? '部分内容已截断 · ' : '') +
            (preview ? '静态预览 · 不运行脚本' : content.length.toLocaleString() + ' 字符')
          if (preview && block.tables) status.textContent += ' · 统计表随引用发送'
          if (preview && block.localTables) status.textContent += ' · 超长表仅本机可见'
          copy.hidden = preview
          copy.textContent = '复制内容'
        }
        toolbar.append(tab)
      }
      dialog.append(header, toolbar, body, footer)
      document.body.append(dialog)
      toolbar.firstElementChild.click()
      dialog.showModal()
    }

    let hasPages = false
    let hasTools = false
    const previewStyle = `
      .hs-history-editing > :not(.hs-history-editor) {display:none!important}
      .hs-history-editor {
        width:100%;max-width:var(--dsh-composer-card-max-width,100%);padding:12px;box-sizing:border-box;
        background:var(--dsw-alias-bg-layer-1);color:var(--dsw-alias-label-primary);text-align:left;
        border:1px solid var(--dsw-alias-brand-primary);border-radius:var(--dsw-radius-lg);
      }
      .hs-history-editor textarea {
        display:block;width:100%;min-height:56px;box-sizing:border-box;resize:none;padding:6px 4px;
        color:inherit;background:transparent;outline:none;border:0;font:inherit;line-height:1.6;
      }
      .hs-history-editor [role=alert] {color:var(--dsw-alias-state-error-primary);padding:4px;overflow-wrap:anywhere}
      .hs-history-editor label,.hs-edit-actions,.hs-edit-files,.hs-history-versions {display:flex;align-items:center;gap:8px}
      .hs-history-editor label {margin:6px 0;font-size:13px;cursor:pointer}
      .hs-history-editor input[type=checkbox] {accent-color:var(--dsw-alias-brand-primary)}
      .hs-history-edit,.hs-history-editor button,.hs-history-versions button {
        display:inline-flex;align-items:center;justify-content:center;cursor:pointer;color:inherit;
        background:transparent;border:0;padding:0;font:inherit;
      }
      .hs-history-edit {width:28px;height:28px;color:var(--dsw-alias-label-secondary)}
      .hs-history-versions {white-space:nowrap;gap:4px;color:var(--dsw-alias-label-secondary);font-size:12px}
      .hs-history-versions button {width:24px;height:24px;font-size:19px}
      [data-clock=start]:has(.hs-history-versions) {opacity:1!important}
      .hs-history-editor button:disabled,.hs-history-versions button:disabled {opacity:.45;cursor:default}
      .hs-history-edit:hover,.hs-history-versions button:enabled:hover,.hs-history-editor button:enabled:hover {
        background:var(--dsw-alias-interactive-bg-hover);color:var(--dsw-alias-brand-primary);
      }
      .hs-edit-actions {margin-top:8px;flex-wrap:wrap}
      .hs-edit-actions small {margin-right:auto;font-size:12px;color:var(--dsw-alias-label-secondary)}
      .hs-edit-actions button {padding:0 14px;height:32px;border:1px solid var(--dsw-alias-border-l2);font-size:13px}
      .hs-edit-actions button[aria-label] {width:32px;padding:0;border:0}
      .hs-history-editor .hs-edit-actions .primary {
        border-color:transparent;background:var(--hs-brand,var(--dsw-alias-button-primary-fill));
        color:var(--hs-on-brand,var(--dsw-alias-label-primary-foreground));
      }
      .hs-edit-files {gap:10px;flex-wrap:wrap;padding-bottom:8px}
      .hs-edit-file {
        display:flex;align-items:center;max-width:min(230px,100%);box-sizing:border-box;min-width:0;
        border:1px solid var(--dsw-alias-border-l2);background:var(--dsw-alias-bg-layer-2);
      }
      .hs-edit-file button:first-child {min-width:0;display:block;text-align:left;padding:6px 10px}
      .hs-edit-file img {width:44px;height:44px;display:block;object-fit:cover}
      .hs-edit-file strong {display:block;white-space:nowrap;text-overflow:ellipsis;overflow:hidden;font-size:13px}
      .hs-edit-file small {font-size:12px;color:var(--dsw-alias-label-secondary)}
      .hs-edit-file .hs-remove {flex:none;width:26px;height:26px;margin-right:4px;font-size:17px}
      @media(max-width:420px){.hs-edit-actions small{font-size:11px}.hs-edit-actions button{padding:0 8px}}
      html body [data-hs-quote] {
        display: inline-flex; max-width: min(100%, 270px); vertical-align: middle;
        margin: 2px 3px 2px 0; white-space: nowrap; user-select: none; cursor: pointer;
      }
      [data-hs-quote] [data-quote-preview], .hs-context-tag {
        display: inline-flex !important; align-items: center !important; gap: 6px;
        padding: 3px 8px; border-radius: 7px; line-height: 20px !important; font-size: 13px !important;
        color: var(--dsw-alias-brand-primary); border: 1px solid color-mix(in srgb, var(--dsw-alias-brand-primary) 30%, transparent);
        background: color-mix(in srgb, var(--dsw-alias-brand-primary) 9%, var(--dsw-alias-bg-layer-1));
        max-width: 100% !important; box-sizing: border-box; overflow: hidden;
      }
      .hs-context-tag { vertical-align: middle; max-width: min(100%, 310px) !important; }
      [data-hs-quote]:is(:hover, :focus-within) [data-quote-preview], .hs-context-tag:is(:hover, :focus-within) {
        border-color: var(--dsw-alias-brand-primary);
        background: color-mix(in srgb, var(--dsw-alias-brand-primary) 15%, var(--dsw-alias-bg-layer-1));
      }
      [data-hs-quote] [data-quote-preview] button { order: 2; opacity: 1; color: inherit; }
      [data-hs-quote] [data-quote-preview] button svg { display: none; }
      [data-hs-quote] [data-quote-preview] button::after { content: '×'; font-size: 16px; }
      [data-hs-quote] [data-quote-preview-text][role=button] { cursor: pointer; }
      [data-hs-quote] [data-quote-preview-text] > span:not(:last-child) { display: none; }
      [data-hs-quote] [data-quote-preview-text] > span:last-child { color: inherit; }
      [data-hs-quote][data-hs-selected] [data-quote-preview],
      .hs-selection-actions button:first-child, .hs-source-preview button[aria-pressed=true] {
        color: var(--dsw-alias-label-primary-foreground, var(--dsw-alias-bg-layer-1));
        background: var(--dsw-alias-button-primary-fill);
      }
      .hs-selection-actions { display: inline-flex; gap: 6px; align-items: center; font-size: 13px; }
      .hs-selection-actions button, .hs-source-preview button, .hs-context-tag button {
        color: inherit; border: 0; font: inherit; background: transparent; padding: 0; cursor: pointer;
      }
      .hs-context-tag button { white-space: nowrap; text-overflow: ellipsis; overflow: hidden; }
      .hs-selection-actions button { padding: 5px 9px; border-radius: 7px; }
      body:has([data-hs-selected]) [class*="_portal"]:has([data-quote-popover]),
      body:has(.hs-source-selection) [class*="_portal"]:has([data-quote-popover]) { display: none !important; }
      .hs-source-selection { position: fixed; pointer-events: none; z-index: 99999;
        border: 1px solid var(--dsw-alias-brand-primary); background: color-mix(in srgb, var(--dsw-alias-brand-primary) 12%, transparent); }
      .hs-source-preview {
        box-sizing: border-box; margin: auto; padding: 0; width: min(840px, 94vw); height: min(650px, 85dvh);
        max-width: 96vw; max-height: 94dvh; min-width: min(280px, 94vw); min-height: min(230px, 85dvh);
        border-radius: 16px; border: 1px solid var(--dsw-alias-border-l2); resize: both; overflow: hidden;
        background: var(--dsw-alias-bg-layer-1); color: var(--dsw-alias-label-primary);
      }
      .hs-source-preview [hidden] { display: none !important; }
      [data-hs-quote] [data-quote-preview-text]:focus-visible { outline: 1px solid currentColor; outline-offset: -1px; }
      .hs-source-preview[open] { display: flex; flex-direction: column; }
      .hs-source-preview::backdrop { background: rgb(15 23 42 / 48%); }
      .hs-source-preview header, .hs-source-preview footer, .hs-source-preview nav {
        display: flex; gap: 8px; align-items: center; justify-content: space-between; flex-wrap: wrap; padding: 14px 18px;
      }
      .hs-source-preview header { border-bottom: 1px solid var(--dsw-alias-border-l1); }
      .hs-source-preview header strong { flex: 1; font-size: 16px; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .hs-source-preview button { border-radius: 7px; padding: 5px 9px; }
      .hs-source-preview button:not([aria-pressed=true]):hover, .hs-selection-actions button:last-child:hover {
        background: var(--dsw-alias-interactive-bg-hover);
      }
      .hs-source-preview header button { font-size: 20px; }
      .hs-source-preview nav { justify-content: flex-start; padding: 12px; font-size: 13px; }
      html body .hs-source-preview pre {
        flex: 1; min-height: 0; margin: 0; padding: 16px 20px; overflow: auto;
        background: var(--dsw-alias-bg-base); font: 13px/1.65 var(--ds-font-family-code, monospace) !important;
        white-space: pre-wrap; overflow-wrap: anywhere; user-select: text;
      }
      .hs-source-preview iframe { flex: 1; width: 100%; min-height: 0; border: 0; background: var(--dsw-alias-bg-base); }
      .hs-source-preview footer span { flex: 1; min-width: min(100%, 9em); }
      @media (max-width: 480px), (max-height: 420px) {
        .hs-source-preview header, .hs-source-preview footer, .hs-source-preview nav { padding: 8px 12px; gap: 4px; }
      }
      .hs-source-preview footer { font-size: 13px; color: var(--dsw-alias-label-secondary); border-top: 1px solid var(--dsw-alias-border-l1); }
      .hs-source-preview footer button { color: var(--dsw-alias-brand-primary); }
    `

    // 按消息建立版本关系。这里只缓存标识，正文、附件与分支仍由 Harness 管理。
    const versionLinks = new Map()
    const versionKey = (sessionId, messageId) => 'hscredit:versions:' + sessionId + ':' + messageId
    const versionChanged = 'hscredit:versions-changed'

    function versionsFor(sessionId, messageId) {
      const key = versionKey(sessionId, messageId)
      let rows = versionLinks.get(key)
      if (!rows) {
        try { rows = JSON.parse(localStorage.getItem(key)) } catch { return [] }
      }
      if (!Array.isArray(rows)) return []
      const {byId} = runtime.sessions.list.getSnapshot()
      return rows.filter(row => typeof row?.messageId === 'string' && Object.hasOwn(byId, row.sessionId))
    }

    function rememberEdit(sessionId, messageId, childId, newMessageId) {
      const versions = versionsFor(sessionId, messageId)
      if (!versions.some(item => item.sessionId === sessionId)) versions.push({sessionId, messageId})
      versions.push({sessionId: childId, messageId: newMessageId})
      for (const row of versions) {
        const key = versionKey(row.sessionId, row.messageId)
        versionLinks.set(key, versions)
        try { localStorage.setItem(key, JSON.stringify(versions)) } catch { /* 当前窗口仍能切换。 */ }
      }
      window.dispatchEvent(new Event(versionChanged))
    }

    const userMessage = event => event.type === 'user/message' && event.data.source?.kind === 'user'
    const eventsOf = binding => binding.eventSource.getSnapshot().entries.filter(row => row.type === 'event').map(row => row.event)

    // atSeq 包含切点事件。保留上一轮完整回答；首轮在请求入队和开始执行前截断。
    async function readQuestion(binding, messageId) {
      let events = eventsOf(binding)
      let index = events.findIndex(event => userMessage(event) && event.data.id === messageId)
      if (binding.eventSource.getSnapshot().hasMore &&
          (index < 0 || !events.slice(0, index).some(event => event.type === 'turn/end'))) {
        await binding.session.loadThrough(0)
        events = eventsOf(binding)
        index = events.findIndex(event => userMessage(event) && event.data.id === messageId)
      }
      if (index < 0) throw Error('未找到原问题，请重新打开会话。')
      const question = events[index]
      const before = events.slice(0, index)
      const previous = before.findLast(event => event.type === 'turn/end')
      const start = before.findLast(event => event.type === 'turn/start')
      const queued = before.find(event => event.type === 'agent/inbox/spliced' &&
        event.data.inserted?.some(item => item.id === messageId))
      const atSeq = previous?.seq ?? Math.min(start?.seq ?? Infinity, queued?.seq ?? Infinity) - 1
      if (!Number.isSafeInteger(atSeq) || atSeq < 0 || atSeq >= question.seq) {
        throw Error('无法确定原问题的起点，未发送修改。')
      }
      let text = ''
      const files = [], quotes = [], data = []
      question.data.content.forEach((part, index) => {
        if (part.type === 'text') text += part.text
        else if (part.attachment && ['file', 'image'].includes(part.type)) {
          files.push({id: crypto.randomUUID(), name: part.attachment.name || '图片', size: part.attachment.bytes,
            image: part.type === 'image', part, index, seq: question.seq, messageId})
        } else throw Error('这条问题包含无法重发的内容，请在新消息中提问。')
      })
      text = text.replace(contextPattern(), block => {
        const quote = decodeQuote(block)
        if (!quote) return block
        quotes.push({...quote, raw: block, id: crypto.randomUUID()})
        return ''
      })
      // 原生引用在消息里是 Markdown 引用块。重发属于新的一轮，不默认沿用历史数据权限。
      text = text.replace(/^(?:(?:> )?((?:表格|图)数据 · 版本 \d+)\n)?(?:> )?【数据引用：[a-f0-9]{32}】$/gm, (block, label) => {
        data.push({block, label: label || '数据集', id: crypto.randomUUID()})
        return ''
      })
      return {atSeq, files, quotes, data, text: quotes.length || data.length ? text.trim() : text}
    }

    async function readFile(binding, item, signal) {
      if (item.file) return item.file
      const {part, name, messageId, seq, index} = item
      try {
        if (item.image) {
          const result = await binding.session.readAttachment(part.attachment)
          if (!result.ok) throw Error()
          return new File([result.value.data], name, {type: part.attachment.mediaType})
        }
        const response = await fetch(new URL('api/hscredit/history-file', document.baseURI), {
          method: 'POST', signal, headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({sessionId: binding.sessionId, messageId, seq, index}),
        })
        if (!response.ok) throw Error()
        const blob = await response.blob()
        if (blob.size !== item.size) throw Error()
        return new File([blob], name, {type: 'application/octet-stream'})
      } catch {
        throw Error('无法读取附件「' + name + '」，请移除或重新添加。')
      }
    }

    function waitForUploads(store, ids, signal) {
      if (!ids.length) return
      return new Promise((resolve, reject) => {
        const finish = error => {
          unsubscribe()
          signal.removeEventListener('abort', cancel)
          if (error) reject(error)
          else resolve()
        }
        const cancel = () => finish(Error('附件上传已取消或超时。'))
        const check = () => {
          const all = store.getSnapshot()
          const states = ids.map(id => all[id])
          const failure = states.find(item => item?.status === 'error')
          if (failure) finish(Error(failure.message || '附件上传失败。'))
          else if (states.every(item => item?.status === 'ready')) finish()
        }
        const unsubscribe = store.subscribe(check)
        signal.addEventListener('abort', cancel, {once: true})
        if (signal.aborted) cancel()
        else check()
      })
    }

    // 接收回执早于消息进入事件列表。等到新问题拿到正式 ID 后再关联原版本。
    function firstQuestion(child, atSeq) {
      if (disposed) return Promise.resolve()
      const find = () => eventsOf(child).find(event => event.seq > atSeq && userMessage(event))
      const existing = find()
      if (existing) return Promise.resolve(existing)
      return new Promise(resolve => {
        const timer = setTimeout(() => finish(), 8000)
        const finish = track(() => {clearTimeout(timer);unsubscribe();resolve(disposed ? undefined : find())})
        const unsubscribe = child.eventSource.subscribe(() => {if (find()) finish()})
        if (find()) finish()
      })
    }

    async function resend(binding, messageId, atSeq, text, attachments, signal, submission) {
      const {sessions, uiWorkspace, conversation} = runtime
      const {sessionId} = binding
      const check = () => {
        signal.throwIfAborted()
        if (sessions.binding(sessionId) !== binding || hostSession !== sessionId) throw Error('会话已切换，未发送修改。')
      }
      check()
      const files = await Promise.all(attachments.map(item => readFile(binding, item, signal)))
      check()
      const childId = await uiWorkspace.forkSession(sessionId, undefined, {atSeq})
      await sessions.using(childId, {source: 'draft', facets: {conversation: true}}, async ({binding: child}) => {
        // 提前排队的提问可能写在上一轮结束之前。只清理新分支继承的待发项，不碰原会话。
        const inbox = child.session.projections.faceOf('inbox').getSnapshot()
        for (const item of [...(inbox?.['next-turn'] || []), ...(inbox?.['next-step'] || [])]) {
          const result = await child.session.updateQueue(item.id, {kind: 'remove'})
          if (!result.ok) throw Error('无法清理新版本中的排队问题，未发送修改。')
        }
        check()
        // 上传回执只属于生成它的会话，每个文件实例都必须重新上传。
        const drafts = conversation.createDrafts(childId, files, true)
        const ids = drafts.map(row => row.id)
        try {
          await waitForUploads(conversation.fileUploads, ids, signal)
          check()
          const result = await conversation.sendSession(child.session, text, ids, 'queue', signal, () => {
            submission.accepted = true
          })
          if (!submission.accepted && result.kind !== 'success') throw Error('发送失败，请检查模型配置和网络后重试。')
          submission.accepted = true
          const first = await firstQuestion(child, atSeq)
          if (first) rememberEdit(sessionId, messageId, childId, first.data.id)
        } finally {
          if (!submission.accepted) conversation.releaseDraftAttachments(drafts)
        }
      })
      if (hostSession === sessionId) uiWorkspace.openSession(childId)
    }

    function EditAttachment({binding, item, remove, locked}) {
      const [src, setSrc] = useState('')
      const [error, setError] = useState('')
      useEffect(() => {
        if (!item.image) return
        const controller = new AbortController()
        let url
        readFile(binding, item, controller.signal).then(file => {
          if (!controller.signal.aborted) {
            url = URL.createObjectURL(file)
            setSrc(url)
          }
        }).catch(() => {if (!controller.signal.aborted) setError('无法读取原图')})
        return track(() => {controller.abort();if (url) URL.revokeObjectURL(url)})
      }, [binding, item])

      async function preview() {
        const dialog = document.createElement('dialog')
        dialog.className = 'hs-source-preview'
        const header = document.createElement('header'), name = document.createElement('strong')
        name.textContent = item.name
        const close = document.createElement('button')
        close.type = 'button'
        close.setAttribute('aria-label', '关闭预览')
        close.textContent = '×'
        close.onclick = () => dialog.close()
        header.append(name, close)
        const body = document.createElement(src ? 'img' : 'pre')
        dialog.append(header, body)
        const controller = new AbortController()
        dialog.onclose = track(() => {controller.abort(); dialog.remove()})
        document.body.append(dialog)
        dialog.showModal()
        if (src) {
          body.src = src
          body.alt = item.name
          body.style.cssText = 'object-fit:contain;width:100%;min-height:0;flex:1'
          return
        }
        body.textContent = '正在读取…'
        try {
          const file = await readFile(binding, item, controller.signal)
          const content = await file.slice(0, 131072).text()
          body.textContent = /[\u0000\ufffd]/.test(content) ? '该附件不支持文本预览。' :
            content + (file.size > 131072 ? '\n\n仅显示前 128 KiB。' : '')
        } catch (error) { body.textContent = error.message }
      }
      return h('div', {className: 'hs-edit-file'},
        h('button', {type: 'button', onClick: preview, title: item.name, 'aria-label': '预览 ' + item.name},
          src ? h('img', {src, alt: item.name}) : h(Fragment, null, h('strong', null, item.name),
            h('small', null, error || (item.size < 1024 ? item.size + ' B' : Math.ceil(item.size / 1024) + ' KiB')))),
        h('button', {type: 'button', className: 'hs-remove', disabled: locked,
          'aria-label': '移除附件 ' + item.name, onClick: remove}, '×'))
    }

    function InlineEditor({initial, close, messageId}) {
      const [text, setText] = useState(initial.text)
      const [files, setFiles] = useState(initial.files)
      const [quotes, setQuotes] = useState(initial.quotes)
      const [references, setReferences] = useState([])
      const [sending, setSending] = useState(false)
      const [error, setError] = useState('')
      const field = useRef(null), picker = useRef(null), pending = useRef(null)
      const [sent, setSent] = useState(false)
      const empty = !text.trim() && !files.length && !quotes.length && !references.length
      useLayoutEffect(() => {
        field.current.style.height = 'auto'
        field.current.style.height = Math.min(field.current.scrollHeight, 320) + 'px'
      }, [text])
      useEffect(() => {
        field.current.focus()
        field.current.setSelectionRange(initial.text.length, initial.text.length)
        return track(() => pending.current?.abort())
      }, [initial])
      function add(items) {
        const added = Array.from(items, file => ({id: crypto.randomUUID(), file, name: file.name,
          size: file.size, image: file.type.startsWith('image/')}))
        if (!pending.current) setFiles(old => [...old, ...added])
      }
      async function submit() {
        if (pending.current || sent || empty) return
        pending.current = new AbortController()
        const signal = AbortSignal.any([pending.current.signal, AbortSignal.timeout(120000)])
        const submission = {accepted: false}
        setSending(true)
        setError('')
        try {
          const content = [text, ...quotes.map(q => q.raw), ...references.map(r => r.block)].filter(Boolean).join('\n\n')
          await resend(initial.binding, messageId, initial.atSeq, content, files, signal, submission)
          close()
        } catch (failure) {
          // 已接收的请求不能因打开新分支失败而被重复提交。
          setSent(submission.accepted)
          setError(submission.accepted ? '问题已发送，请从会话列表查看新版本。' :
            signal.aborted ? '等待超时，请先核对会话记录再重试。' : failure.message || '重新发送失败。')
          setSending(false)
        } finally { pending.current = null }
      }
      function keydown(event) {
        event.stopPropagation()
        if (event.nativeEvent.isComposing || sending) return
        if (event.key === 'Escape') {event.preventDefault();close()}
        if (event.target === field.current && event.key === 'Enter' && !event.shiftKey) {
          event.preventDefault()
          void submit()
        }
      }
      return h('div', {
        className: 'hs-history-editor', role: 'group', 'aria-label': '编辑历史问题', onKeyDown: keydown,
        onDragOver: event => {event.preventDefault();event.stopPropagation()},
        onDrop: event => {event.preventDefault();event.stopPropagation();add(event.dataTransfer.files)},
        onPaste: event => {
          if (event.clipboardData.files.length) {event.stopPropagation();event.preventDefault();add(event.clipboardData.files)}
        },
      },
      (files.length || quotes.length) ? h('div', {className: 'hs-edit-files'},
        ...files.map(item => h(EditAttachment, {key: item.id, item, binding: initial.binding, locked: sending,
          remove: () => setFiles(old => old.filter(row => row !== item))})),
        ...quotes.map(q => contextTag(q, () => setQuotes(old => old.filter(item => item !== q)), sending))) : null,
      ...initial.data.map(ref => h('label', {key: ref.id},
        h('input', {type: 'checkbox', disabled: sending, checked: references.includes(ref), onChange: event =>
          setReferences(event.target.checked ? [...references, ref] : references.filter(item => item !== ref))}),
        '本轮重新引用' + ref.label)),
      h('textarea', {ref: field, rows: 2, 'aria-label': '编辑历史问题', value: text, disabled: sending,
        placeholder: '编辑问题，Shift + Enter 换行', onChange: event => setText(event.target.value)}),
      error && h('div', {role: 'alert'}, error),
      h('div', {className: 'hs-edit-actions'},
        h('input', {type: 'file', ref: picker, hidden: true, multiple: true, onChange: event => {
          add(event.target.files)
          event.target.value = ''
        }}),
        h('button', {type: 'button', title: '上传附件', 'aria-label': '上传附件', disabled: sending,
          onClick: () => picker.current.click()}, h('svg', {width: 17, height: 17, viewBox: '0 0 24 24',
            fill: 'none', stroke: 'currentColor', strokeWidth: 1.7, strokeLinecap: 'round', 'aria-hidden': true},
            h('path', {d: 'm20 11-8.8 8.8a5.6 5.6 0 0 1-8-8L13 2a4 4 0 0 1 5.6 5.6l-9.4 9.3a2 2 0 0 1-2.8-2.8L15 5.5'}))),
        h('small', null, '原对话会保留'),
        h('button', {type: 'button', disabled: sending, onClick: close}, sent ? '关闭' : '取消'),
        h('button', {type: 'button', disabled: sent || sending || empty, onClick: submit, className: 'primary'}, sent ? '已发送' : sending ? '发送中…' : '发送')))
    }

    let activeEditor
    function HistoryEditAction({sessionId, messageId}) {
      const [editing, setEditing] = useState(null)
      const [error, setError] = useState('')
      const [, update] = useState(0)
      const button = useRef(null)
      const close = () => {
        if (activeEditor?.button === button) activeEditor = null
        setEditing(null)
      }
      useEffect(() => {
        const refresh = () => update(n => n + 1)
        window.addEventListener(versionChanged, refresh)
        return track(() => {
          window.removeEventListener(versionChanged, refresh)
          if (activeEditor?.button === button) activeEditor = null
        })
      }, [sessionId, messageId])
      useLayoutEffect(() => {
        if (!editing) return
        editing.row.classList.add('hs-history-editing')
        return track(() => editing.row.classList.remove('hs-history-editing'))
      }, [editing])
      async function edit() {
        const row = button.current.closest('[class*="_userRow"]')
        const binding = runtime.sessions.binding(sessionId)
        setError('')
        try {
          if (!row || !binding) throw Error('无法定位原问题，请重新打开会话。')
          if (activeEditor && activeEditor.button !== button) throw Error('请先完成或取消上一次编辑。')
          const question = await readQuestion(binding, messageId)
          if (!row.isConnected || hostSession !== sessionId || activeEditor) return
          activeEditor = {button}
          setEditing({...question, binding, row})
        } catch (error) { setError(error.message) }
      }
      const versions = versionsFor(sessionId, messageId)
      const index = versions.findIndex(row => row.sessionId === sessionId)
      const step = delta => runtime.uiWorkspace.openSession(versions[index + delta].sessionId)
      return h(Fragment, null,
        h('button', {type: 'button', className: 'hs-history-edit', ref: button,
          'aria-label': '编辑并重发', title: '编辑并重发', onClick: edit},
          h('svg', {width: 16, height: 16, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor',
            strokeWidth: 1.7, strokeLinejoin: 'round', strokeLinecap: 'round', 'aria-hidden': true},
            h('path', {d: 'M12 5H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-7M16 5l3 3M10 17l-3 1 1-4L19 3a2.1 2.1 0 0 1 3 3L10 17Z'}))),
        error && h('span', {role: 'alert'}, error),
        index >= 0 && versions.length > 1 && h('span', {className: 'hs-history-versions', 'aria-label': '问题版本'},
          h('button', {type: 'button', 'aria-label': '上一版问题', disabled: index === 0, onClick: () => step(-1)}, '‹'),
          h('span', null, (index + 1) + ' / ' + versions.length),
          h('button', {type: 'button', 'aria-label': '下一版问题', disabled: index === versions.length - 1, onClick: () => step(1)}, '›')),
        editing && require('react-dom').createPortal(h(InlineEditor, {initial: editing, messageId, close}), editing.row))
    }

    function withoutQuotes(draft, selected) {
      const spans = draft.quotes.filter((_, index) => selected.has(index)).map(quote => ({
        ...quote, length: quote.length + Number(draft.text[quote.offset + quote.length] === ' '),
      }))
      const shift = item => ({ ...item, offset: item.offset - spans.reduce((n, span) =>
        span.offset < item.offset ? n + span.length : n, 0) })
      let text = draft.text
      for (const span of spans.reverse()) text = text.slice(0, span.offset) + text.slice(span.offset + span.length)
      return { ...draft, text, references: draft.references.map(shift),
        quotes: draft.quotes.filter((_, index) => !selected.has(index)).map(shift) }
    }

    // 标签仍是 Harness 的原子引用。删除时按语义草稿的偏移更新，不能把其余引用降级成纯文本。
    function useQuoteSelection(anchor, sessionId) {
      const [selection, setSelection] = useState(null)
      useEffect(() => {
        setSelection(null)
        const card = anchor.current?.closest('[data-composer-card]')
        const binding = runtime.sessions.binding(sessionId)
        if (!card || !binding) return
        const input = runtime.conversation.input.for(binding.ctx)
        const controller = new AbortController()
        const { signal } = controller
        const quotes = new Map()
        let selected = new Set(), drag, suppress = false, suppressTimer
        const box = document.createElement('div')
        box.className = 'hs-source-selection'
        function clearDrag() { drag = undefined; box.remove() }
        function select(indices) {
          selected = indices
          for (const [element, q] of quotes) element.toggleAttribute('data-hs-selected', selected.has(q.index))
          setSelection(indices.size ? { count: indices.size, remove, clear: () => select(new Set()) } : null)
        }
        function remove() {
          const draft = input.draftSnapshot
          if (draft !== snapshot || !draft?.quotes || !selected.size || input.state.getSnapshot().phase !== 'plain') return
          const next = withoutQuotes(draft, selected)
          select(new Set())
          input.setDraft(next)
          input.actions?.persistDraft?.()
          input.focus()
        }
        // 引用标签由 Harness 创建并复用。卸载或改成普通引用时还原宿主属性。
        const originals = []
        function mark(node, name, value) {
          if (!node) return
          originals.push([node, name, node.getAttribute(name)])
          node.setAttribute(name, value)
        }
        function restore() {
          for (const [node, name, value] of originals) {
            if (value === null) node.removeAttribute(name)
            else node.setAttribute(name, value)
          }
          originals.length = 0
          for (const node of quotes.keys()) node.removeAttribute('data-hs-selected')
          quotes.clear()
        }
        let snapshot
        function sync() {
          if (signal.aborted) return
          const draft = input.draftSnapshot
          if (draft !== snapshot) {
            snapshot = draft
            if (selected.size) select(new Set())
          }
          restore()
          card.querySelectorAll('[data-composer-quote]').forEach((node, index) => {
            const item = draft?.quotes?.[index]
            if (!item?.text?.startsWith(prefix)) return
            const label = item.summary?.body || item.summary?.title || '页面引用'
            mark(node, 'data-hs-quote', '')
            node.toggleAttribute('data-hs-selected', selected.has(index))
            mark(node, 'title', '点击预览 · 拖动框选多个引用')
            const text = node.querySelector('[data-quote-preview-text]')
            mark(text, 'aria-label', '预览引用 ' + label)
            mark(text, 'role', 'button')
            mark(text, 'tabindex', '0')
            mark(node.querySelector('button'), 'aria-label', '移除引用 ' + label)
            quotes.set(node, { index, item })
          })
        }
        const observer = new MutationObserver(sync)
        observer.observe(card, { childList: true, subtree: true })
        const unsubscribe = input.state.subscribe(() => queueMicrotask(sync))
        sync()
        const listen = (node, event, handler) => node.addEventListener(event, handler, { capture: true, signal })
        const stop = event => { event.preventDefault(); event.stopPropagation() }
        listen(card, 'pointerdown', event => {
          if (event.button !== 0 || !quotes.size || event.target.closest('button')) return
          const tag = event.target.closest('[data-hs-quote]')
          if (!tag && !event.target.closest('[contenteditable=true]')) return
          suppress = false
          drag = { id: event.pointerId, x: event.clientX, y: event.clientY, tag, base: event.ctrlKey || event.metaKey ? selected : new Set() }
          if (tag) stop(event)
          else if (selected.size) select(new Set())
        })
        listen(window, 'pointermove', event => {
          if (!drag || drag.id !== event.pointerId || Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 5) return
          const left = Math.min(drag.x, event.clientX), right = Math.max(drag.x, event.clientX)
          const top = Math.min(drag.y, event.clientY), bottom = Math.max(drag.y, event.clientY)
          const hits = new Set(drag.base)
          for (const [node, q] of quotes) {
            const rect = node.getBoundingClientRect()
            if (rect.bottom >= top && rect.top <= bottom && rect.right >= left && rect.left <= right) hits.add(q.index)
          }
          if (!drag.tag && !box.isConnected && !hits.size) return
          stop(event)
          suppress = true
          if (!box.isConnected) document.body.append(box)
          Object.assign(box.style, { left: left + 'px', top: top + 'px', width: (right - left) + 'px', height: (bottom - top) + 'px' })
          select(hits)
        })
        listen(window, 'pointerup', event => {
          if (!drag || drag.id !== event.pointerId) return
          if (box.isConnected) { stop(event); window.getSelection()?.removeAllRanges() }
          clearDrag()
          clearTimeout(suppressTimer)
          suppressTimer = setTimeout(() => { suppress = false }, 0)
        })
        listen(window, 'pointercancel', () => { clearDrag(); select(new Set()) })
        listen(window, 'blur', clearDrag)
        listen(card, 'click', event => {
          if (suppress) { stop(event); return }
          const q = quotes.get(event.target.closest('[data-hs-quote]'))
          if (!q || event.target.closest('button')) return
          stop(event)
          if (event.ctrlKey || event.metaKey) {
            const next = new Set(selected)
            if (!next.delete(q.index)) next.add(q.index)
            select(next)
          } else {
            const quote = decodeQuote(q.item.text)
            if (quote) {
              select(new Set())
              previewQuote(quote)
            }
          }
        })
        listen(window, 'keydown', event => {
          if (event.key === 'Escape' && (drag || selected.size)) { stop(event); clearDrag(); select(new Set()) }
          else if (selected.size && ['Delete', 'Backspace'].includes(event.key) && !event.target.closest('dialog,textarea,input')) {
            stop(event); remove()
          } else if (['Enter', ' '].includes(event.key) && event.target.closest('[data-hs-quote] [data-quote-preview-text]')) {
            stop(event); event.target.click()
          }
        })
        return track(() => {
          clearTimeout(suppressTimer)
          clearDrag()
          controller.abort()
          observer.disconnect()
          unsubscribe()
          restore()
        })
      }, [sessionId])
      return selection
    }


    function ContextActions({sessionId, inputActions}) {
      const anchor = useRef(null)
      const selection = useQuoteSelection(anchor, sessionId)
      const [pages, setPages] = useState(hasPages)
      const [tools, setTools] = useState(hasTools)
      function send(type, requestId) {
        if (disposed) return
        if (type === 'ready' && sessionId && origin && initialized) {
          if (hostSession !== sessionId) mention = undefined
          hostSession = sessionId
        }
        if (origin) parent.postMessage({channel, type, sessionId, requestId}, origin)
      }
      useEffect(() => {
        const connection = runtime.connection?.state
        // 连接切换期间仍可写草稿，但不能向已断开的地址提交。
        let lost = false, offlineCard
        function preventSend(event) {
          if (event.type === 'keydown') {
            if (event.key !== 'Enter' || event.isComposing || event.shiftKey ||
                !event.target.closest('[data-composer-input]')) return
          } else if (!event.target.closest('button[aria-busy]')) return
          event.preventDefault()
          event.stopPropagation()
        }
        function resumeSending() {
          if (!offlineCard) return
          offlineCard.toggleAttribute('data-hs-offline', false)
          offlineCard.removeEventListener('click', preventSend, true)
          offlineCard.removeEventListener('keydown', preventSend, true)
          offlineCard = null
        }
        function status() {
          if (!connection || !sessionId || sessionId !== hostSession || !initialized) return
          const state = connection.getSnapshot()
          if (!state || lost === (state !== 'connected')) return
          lost = state !== 'connected'
          if (lost) {
            offlineCard = anchor.current?.closest('[data-composer-card]')
            offlineCard?.toggleAttribute('data-hs-offline', true)
            offlineCard?.addEventListener('click', preventSend, true)
            offlineCard?.addEventListener('keydown', preventSend, true)
          } else resumeSending()
          send(lost ? 'connection-lost' : 'connection-restored')
        }
        function receive(event) {
          const message = event.data
          if (!trusted(event) || !anchor.current) return
          if (message.type === 'init') {
            initialize(message)
            setPages(hasPages)
            setTools(hasTools)
            send('ready')
            return status()
          }
          // 换端口前最后一次读取草稿。发送中的消息等待原生回执，不能自动重投。
          if (message.type === 'capture-draft' && sessionId && message.sessionId === sessionId &&
              hostSession === sessionId && message.requestId) {
            const binding = runtime.sessions.binding(sessionId)
            if (!binding) return
            const input = runtime.conversation.input.for(binding.ctx)
            const {phase, attachmentIds} = input.state.getSnapshot()
            if (['adjudicating', 'submitting', 'sending'].includes(phase)) return
            const files = runtime.conversation.resolveDraftAttachments(attachmentIds).map(item => item.file)
            if (files.length !== attachmentIds.length) return
            parent.postMessage({channel, type: 'draft-captured', requestId: message.requestId,
              sessionId, draft: input.draftSnapshot, files}, origin)
            return
          }
          if (message.type === 'resume' && message.sessionId === sessionId) {
            if (message.previous !== sessionId) runtime.uiWorkspace.openSession(message.previous)
            else if (message.draft?.text || message.files?.length) {
              const input = runtime.conversation.input.for(runtime.sessions.binding(sessionId).ctx)
              if (!input.draftSnapshot.text) {
                input.setDraft(message.draft)
                inputActions.persistDraft()
              }
              // 文件上传回执仅在原进程有效，按原顺序重新登记浏览器持有的文件。
              if (message.files?.length && !input.state.getSnapshot().attachmentIds.length) {
                const drafts = runtime.conversation.createDrafts(sessionId, message.files, true)
                if (!input.addAttachments(drafts.map(row => row.id))) runtime.conversation.releaseDraftAttachments(drafts)
              }
            }
            return
          }
          const {type, text, requestId, summary} = message
          if (!sessionId || message.sessionId !== sessionId || !['quote', 'suggest'].includes(type)) return
          if (typeof requestId !== 'string' || !requestId || typeof text !== 'string' || !text.trim()) return
          const key = JSON.stringify([sessionId, requestId])
          if (!consumed.has(key)) {
            if (message.mentionId !== undefined) {
              // 编辑器会核对草稿版本，再按原光标范围替换，避免慢请求覆盖后续输入。
              if (type !== 'quote' || mention?.sessionId !== sessionId || mention.id !== message.mentionId ||
                  !inputActions.insertText('', mention.span)) return send('stale', requestId)
              mention = undefined
            }
            const context = type === 'quote' && text.startsWith(prefix) && decodeQuote(text)
            const label = context ? context.label.slice(0, 120) : typeof summary === 'string' ? summary.trim().slice(0, 120) : ''
            const title = context?.title || (typeof message.title === 'string' && message.title) || label
            const accepted = type === 'quote'
              ? inputActions.insertQuote(text, label ? {label: '引用', title, body: label} : undefined)
              : insertPrompt(inputActions, text)
            if (!accepted) return
            consumed.add(key)
            if (consumed.size > 512) consumed.delete(consumed.values().next().value)
            inputActions.persistDraft()
          }
          send('consumed', requestId)
        }
        function shortcut(event) {
          if (!initialized || !origin || !sessionId || event.isComposing || event.altKey || event.shiftKey ||
              !(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== 'j') return
          event.preventDefault()
          event.stopPropagation()
          if (!event.repeat) send('toggle')
        }
        window.addEventListener('keydown', shortcut, true)
        window.addEventListener('message', receive)
        const unsubscribe = connection?.subscribe(status)
        if (initialized && sessionId) {
          setPages(hasPages)
          setTools(hasTools)
          send('ready')
          status()
        }
        return track(() => {
          unsubscribe?.()
          resumeSending()
          window.removeEventListener('message', receive)
          window.removeEventListener('keydown', shortcut, true)
        })
      }, [inputActions, sessionId])

      function button(type, label, path) {
        return h('button', {
          type: 'button', title: label, 'aria-label': label,
          className: 'hs-' + type, 'aria-haspopup': type === 'pick' ? undefined : 'dialog',
          onClick() {
            inputActions.persistDraft()
            send(type)
          },
        }, path && h('svg', {width: 16, height: 16, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor',
          strokeWidth: 1.7, strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true},
        h('path', {d: path})), path && h('span', null, label),
        (type === 'page' || type === 'pick-page') && h(IconChevronDownOutlineRegular, {size: 12}))
      }
      return h('div', {ref: anchor, className: 'hscredit-context-actions'},
        h('style', null, previewStyle + `
          .hscredit-context-actions {display:flex;align-items:center;gap:4px}
          .hscredit-context-actions > button {display:flex;align-items:center;gap:4px;white-space:nowrap;
            border:1px solid var(--dsw-alias-border-l1);border-radius:8px;height:28px;padding:0 7px;cursor:pointer;
            color:var(--dsw-alias-label-secondary);background:transparent;font:inherit;font-size:12px}
          .hscredit-context-actions .hs-pick:has(+.hs-pick-page) {border-radius:8px 0 0 8px}
          .hscredit-context-actions .hs-pick-page {margin-left:-4px;border-left:0;border-radius:0 8px 8px 0;padding-inline:5px}
          .hscredit-context-actions > button:hover {background:var(--dsw-alias-interactive-bg-hover);color:var(--dsw-alias-label-primary)}
          @media (max-width:850px) {.hscredit-context-actions > button > span {display:none}}
        `),
        ...(selection ? [h('span', {className: 'hs-selection-actions'},
          h('button', {type: 'button', onClick: selection.remove}, '删除选中 (' + selection.count + ')'),
          h('button', {type: 'button', onClick: selection.clear}, '取消选择'))] : [
          button('pick', '点选内容', 'M3 8V4h5m8 0h5v4m-18 8v4h5m3-10 1 11 3-4 4 4 2-2-4-4 4-2z'),
          ...(pages ? [button('pick-page', '点选内容页面列表')] : []),
          button('page', '引用页面', 'M5 3h10l4 4v14H5zM14 3v5h5M9 12h6m-6 4h4'),
          ...(tools ? [button('tools', '衡枢工具', 'M3 6a9 3 0 1 0 18 0a9 3 0 1 0-18 0v12a9 3 0 0 0 18 0V6M3 12a9 3 0 0 0 18 0')] : []),
        ]))
    }
    function mount(ctx) {
      if (parent !== window && (!document.referrer || origin)) {
        registerMentions(ctx)
        registerMessageTags(ctx)
        installTheme(ctx)
        registerConnector(ctx)
        installReasoningDefaults(ctx)
        installSessionActions(ctx)
        installHeaderControls(ctx)
        ctx.slots.inject('conversation.chat.user-actions', () => ctx.slots.register({
          name: 'conversation.chat.user-actions', id: 'hscredit-history-edit', order: 30,
        }, HistoryEditAction))
        ctx.slots.inject('conversation.input.left', () => ctx.slots.register({
          name: 'conversation.input.left', id: 'dsh-hscredit-context', order: 30,
        }, ContextActions))
        ctx.slots.inject('conversation.input.placeholder', () => ctx.slots.register({
          name: 'conversation.input.placeholder', id: 'hscredit-prompt', select: owner => owner.sessionId ? owner : null,
        }, () => '查数据集、分析风险、配置并执行任务，输入 / 选择技能，@ 引用数据集或页面…'))
        ctx.slots.inject('conversation.hero.options', () => ctx.slots.register({
          name: 'conversation.hero.options', id: 'hscredit-examples', order: 30,
        }, TaskMenu))
        installTerminalDiscovery(ctx)
        installLifecycle(ctx)
      }
    }
    mount(runtime)
  }}),
})
