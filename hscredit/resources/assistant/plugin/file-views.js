// Web 工作区文件窗口和 DSH 原生文件页共用同一套显示格式。
const clock = new Intl.DateTimeFormat('zh-CN',{year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23'})
function time(value){
  const date=Date.parse(value)
  return Number.isFinite(date)?clock.format(date).replaceAll('/','-'):'—'
}
export function fileDetails(row){
  const ext=/.+\.([a-z0-9]{1,10})$/i.exec(row.name)?.[1]
  const n=row.size
  const unit=n>=1073741824?3:n>=1048576?2:n>=1024?1:0
  return {
    type:row.folder?'文件夹':ext?ext.toUpperCase()+' 文件':'文件',
    size:row.folder||!Number.isFinite(n)?'—':(n/1024**unit).toFixed(unit?1:0)+' '+['B','KiB','MiB','GiB'][unit],
    created:time(row.created),modified:time(row.modified),
  }
}

const workspaceRoot = 'hscredit-ai-workspace'

// 仅显示平台工作区段。原生导航器使用 / 拼接子路径，Windows 工作区本身仍包含反斜杠。
export function workspacePath(path = '') {
  const parts = path.split(/[/\\]/).filter(Boolean)
  const absolute = /^(?:[a-z]:|[/\\]|~[/\\]|dsh-resource:)/i.test(path)
  const index = parts.indexOf(workspaceRoot)
  if (index < 0 && absolute) return workspaceRoot
  const children = index < 0 ? parts : parts.slice(index + 1)
  return children.includes('..') ? workspaceRoot : [workspaceRoot, ...children].join('/')
}

// 真实根目录来自原生文件页插槽，不放进按钮或提示属性。
export function nativeFilePath(root, path) {
  const prefix = workspacePath(root) + '/'
  return path.startsWith(prefix) ? root.replace(/[/\\]+$/, '') + '/' + path.slice(prefix.length) : path
}

function workspaceHint(value) {
  return value.split('\n').map(line => {
    if (line.startsWith(workspaceRoot + '/')) return line
    const index = line.search(/[/\\]hscredit-ai-workspace(?:[/\\]|$)/)
    return index < 0 ? line : workspacePath(line.slice(index + 1))
  }).join('\n')
}

const workspaceAttributes = ['data-files-path', 'data-files-root', 'data-textpreview-url', 'title', 'aria-label']
const workspaceElements = [
  '[data-path-label]', '[data-session-panel-project]', '[role="tooltip"]', '[class*="_hoverPath"]',
  ...workspaceAttributes.map(key => '[' + key + '*="hscredit-ai-workspace"]'),
].join(',')

// 原生 PathLabel 和环境栏把上级目录与名称放在不同的 span 内，保留结构及其右键菜单。
export function maskWorkspacePaths(node) {
  function text(target, value) {
    if (target && target.textContent !== value) target.textContent = value
  }
  for (const key of workspaceAttributes) {
    const raw = node.getAttribute(key)
    if (!raw?.includes(workspaceRoot)) continue
    const shown = workspaceHint(raw)
    if (shown !== raw) node.setAttribute(key, shown)
  }
  if (node.hasAttribute('data-path-label')) {
    const inner = node.firstElementChild
    const path = node.getAttribute('title')
    if (path?.startsWith(workspaceRoot) && inner?.children.length > 1) {
      text(inner.firstElementChild, path.slice(0, path.lastIndexOf('/') + 1))
    }
  } else if (node.hasAttribute('data-session-panel-project')) {
    const folder = node.querySelector('[data-row-part="content"] [tabindex]')
    if (folder?.children.length > 1) {
      const parent = folder.lastElementChild
      text(parent, parent.textContent.includes(workspaceRoot) ? workspacePath(parent.textContent) : '')
    }
  } else if (node.matches('[role="tooltip"]')) {
    const label = node.firstElementChild
    if (label && !label.children.length) text(label, workspaceHint(label.textContent))
  } else if (node.matches('[class*="_hoverPath"]')) {
    text(node, workspaceHint(node.textContent))
  }
}

function watchWorkspacePaths() {
  function scan(node) {
    if (node.nodeType !== 1) return
    if (node.matches(workspaceElements)) maskWorkspacePaths(node)
    node.querySelectorAll(workspaceElements).forEach(maskWorkspacePaths)
  }
  const observer = new MutationObserver(records => {
    for (const record of records) {
      if (record.type === 'attributes') {
        if (record.target.matches(workspaceElements)) maskWorkspacePaths(record.target)
      } else {
        record.addedNodes.forEach(scan)
        const target = record.target.nodeType === 1 ? record.target : record.target.parentElement
        const owner = target?.closest('[data-path-label],[data-session-panel-project],[role="tooltip"],[class*="_hoverPath"]')
        if (owner) maskWorkspacePaths(owner)
      }
    }
  })
  scan(document.body)
  observer.observe(document.body, {childList:true, subtree:true, characterData:true, attributeFilter:workspaceAttributes})
  return () => observer.disconnect()
}

// 每一栏对应一个已打开的目录。选中仅改变焦点，只有打开操作才能改变路径。
export function createNavigation(root) {
  const base = root.replace(/[/\\]+$/, '')
  return {
    selected: '', trail: [],
    select(row) { this.selected = row.path },
    open(row, depth) {
      this.select(row)
      if (!row.folder) return row.open()
      this.trail = [...this.trail.slice(0, depth), row.path]
    },
    reveal(path) {
      let parent = base
      this.trail = path.slice(base.length + 1).split('/').map(name => (parent += '/' + name))
      this.selected = path
    },
    back(depth = this.trail.length - 1) {
      this.selected = this.trail[depth] || ''
      this.trail = this.trail.slice(0, Math.max(0, depth))
    },
    list(directory, read) {
      const levels = []
      while (directory) {
        let level = read(directory)
        if (!level) {
          // 由原生入口加载目录，保留监视、隐藏文件规则和工作区限制。
          directory.open()
          level = read(directory)
          if (!level) break
        }
        const depth = levels.length
        levels.push({...level, path: directory.path, depth})
        const path = this.trail[depth]
        if (!path || level.loading) break
        directory = level.rows.find(row => row.folder && row.path === path)
        if (!directory) this.trail.length = depth
      }
      if (levels.length > this.trail.length && !levels.some(level =>
        level.loading || level.rows.some(row => row.path === this.selected))) this.selected = ''
      return levels
    },
  }
}

export async function readFileInfo(paths, signal, request = fetch, base = document.baseURI) {
  const result = new Map()
  const unique = [...new Set(paths)]
  for (let start = 0; start < unique.length; start += 128) {
    signal.throwIfAborted()
    const response = await request(new URL('api/hscredit/file-info', base), {
      method: 'POST', headers: {'Content-Type': 'application/json'}, signal,
      body: JSON.stringify({paths: unique.slice(start, start + 128)}),
    })
    if (!response.ok) throw Error('暂时无法读取文件属性')
    for (const item of (await response.json()).items) result.set(item.path, item)
  }
  return result
}

// 文件页仍由原生导航器管理。只映射当前页的可见目录，原生按钮负责真正的预览和右键菜单。
function nativeEntry(item, root) {
  const path = nativeFilePath(root, item.dataset.filesPath)
  const button = item.querySelector(':scope > div > button')
  return {
    path, name: path.slice(path.lastIndexOf('/') + 1),
    folder: item.dataset.filesEntry === 'directory', item,
    disabled: !button, open: () => button?.click(),
    menu(event) {
      if (!button) return
      event.preventDefault()
      button.dispatchEvent(new MouseEvent('contextmenu', {
        bubbles: true, cancelable: true, button: 2, clientX: event.clientX, clientY: event.clientY,
      }))
    },
  }
}

function nativeLevel(directory, root) {
  const level = directory.level || directory.item.querySelector(':scope > ul')
  if (!level) return null
  const rows = [], notes = []
  let loading = false
  for (const item of level.children) {
    if (item.dataset.filesEntry) rows.push(nativeEntry(item, root))
    else if (item.dataset.filesRow) {
      notes.push(item.textContent)
      loading ||= item.dataset.filesRow === 'loading'
    }
  }
  return {rows, notes, loading}
}

export function installFileViews(ctx, initial, require, track, persist) {
  if (typeof document !== 'undefined' && document.body) track(watchWorkspacePaths())
  const {createElement: h, useState, useLayoutEffect, useEffect, useRef} = require('react')
  const {createPortal} = require('react-dom')
  const {FileTypeIcon, classifyFileType, IconFolderCloseRegular, IconFolderOpenRegular} =
    require('@deepseek-ai/dsh-client-ui-primitives/client')
  const views = [
    ['list', '列表', 'M4 5h1m4 0h11M4 12h1m4 0h11M4 19h1m4 0h11'],
    ['icons', '图标', 'M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z'],
    ['columns', '分栏', 'M3 4h18v16H3zM9 4v16M15 4v16'],
  ]
  const fields = [['created', '创建时间'], ['modified', '修改时间'], ['size', '大小'], ['type', '类型']]
  // 切到预览标签时原生文件页会卸载。仅在本次插件生命周期内记住各文件标签的浏览位置。
  const locations = new Map()
  let preferred = views.some(([key]) => key === initial) ? initial : 'columns'
  const icon = d => h('svg', {width: 17, height: 17, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor',
    strokeWidth: 1.7, strokeLinejoin: 'round', strokeLinecap: 'round', 'aria-hidden': true}, h('path', {d}))
  function glyph(row, opened, size) {
    return row.folder ? h(opened ? IconFolderOpenRegular : IconFolderCloseRegular, {size})
      : h(FileTypeIcon, {kind: classifyFileType(row.name), size})
  }
  function FileViews({absolutePath, sessionId}) {
    const anchor = useRef(null), browser = useRef(null), actions = useRef(null)
    const [mode, setMode] = useState(preferred)
    const [snapshot, setSnapshot] = useState(null)
    const [selected, setSelected] = useState('')
    const [metadata, setMetadata] = useState(new Map())
    const [failed, setFailed] = useState(false)
    useLayoutEffect(() => {
      const page = anchor.current.closest('[data-files-page]')
      const content = page?.querySelector('[data-files-content]')
      if (!content) return
      const tab = page.closest('[data-sidebar-right-occurrence]')?.dataset.sidebarRightOccurrence
      const key = JSON.stringify([sessionId, absolutePath, tab])
      const nav = locations.get(key) || createNavigation(absolutePath)
      locations.delete(key)
      let body, searching = false, previous, active = true
      function sync() {
        if (!active) return
        body = content.querySelector('[data-files-body]')
        const level = body?.querySelector('ul')
        if (!level) return setSnapshot(null)
        const search = body.dataset.filesView === 'search'
        if (search !== searching) {
          if (search) { previous = nav.selected; nav.selected = '' }
          else nav.selected = previous
          searching = search
        }
        let levels
        if (search) {
          // 搜索结果平铺并保留相对位置，不把补出的父目录误列为搜索命中。
          const query = content.querySelector('[data-files-search]')?.value.trim().toLowerCase() || ''
          const rows = [...level.querySelectorAll('[data-files-entry]')].map(item => nativeEntry(item, absolutePath)).filter(row =>
            !row.folder || row.name.toLowerCase().includes(query) || !row.item.querySelector('[data-files-entry]') ||
            (query.includes('/') && row.path.slice(absolutePath.length).toLowerCase().includes(query)))
          const notes = [...body.querySelectorAll('[data-files-row]')].map(item => item.textContent)
          levels = [{depth: 0, rows, notes, path: absolutePath}]
        } else {
          levels = nav.list({path: absolutePath, level}, directory => nativeLevel(directory, absolutePath))
        }
        setSelected(nav.selected)
        setSnapshot({host: body.parentElement, levels, search})
      }
      function navigate(event) {
        if (event.key === 'ArrowDown' && event.target.matches('[data-files-search]')) {
          const first = browser.current?.querySelector('[data-hs-entry]')
          if (first) { event.preventDefault(); first.focus() }
        }
      }
      function reload(event) {
        if (event.target.closest('[data-files-reload]')) sync()
      }
      function collapseOld(depth, path) {
        const old = nav.trail[depth]
        if (!old || old === path) return
        const item = body.querySelector('[data-files-entry][data-files-path="' + CSS.escape(workspacePath(old)) + '"]')
        item?.querySelector(':scope > div > button[aria-expanded=true]')?.click()
      }
      actions.current = {
        select(row) { nav.select(row); setSelected(row.path) },
        open(row, depth) {
          if (row.disabled) return
          if (searching && row.folder) {
            previous = row.path
            nav.reveal(row.path)
            content.querySelector('[data-files-search-clear]')?.click()
            return
          }
          if (row.folder) collapseOld(depth, row.path)
          nav.open(row, depth)
          if (row.folder) sync()
        },
        back(depth = nav.trail.length - 1) {
          collapseOld(depth)
          nav.back(depth)
          sync()
        },
        sync,
      }
      // 只观察 DSH 的源列表，不将自绘栏和属性回填产生的变化再当成刷新。
      const observer = new MutationObserver(records => {
        if (body !== content.querySelector('[data-files-body]') || records.some(r => body?.contains(r.target))) sync()
      })
      observer.observe(content, {childList: true, subtree: true, attributeFilter: ['data-files-view','data-files-path']})
      page.addEventListener('click', reload, true)
      content.addEventListener('keydown', navigate, true)
      sync()
      return track(() => {
        active = false
        if (tab) {
          if (locations.size >= 32) locations.delete(locations.keys().next().value)
          locations.set(key, nav)
        }
        observer.disconnect()
        page.removeEventListener('click', reload, true)
        content.removeEventListener('keydown', navigate, true)
      })
    }, [absolutePath, sessionId])

    const search = snapshot?.search
    const display = search ? 'list' : mode
    const levels = snapshot?.levels || []
    const current = levels.at(-1)
    const columns = display === 'columns' ? levels : levels.slice(-1)
    const selection = columns.flatMap(col => col.rows).find(row => row.path === selected)
    const detailPath = display === 'list' ? '' : selection?.path
    useEffect(() => {
      const paths = display === 'list' ? current?.rows.map(row => row.path) : detailPath ? [detailPath] : []
      setFailed(false)
      if (!paths?.length) return
      const controller = new AbortController()
      readFileInfo(paths, controller.signal).then(result => {
        if (!controller.signal.aborted) setMetadata(result)
      }).catch(() => {
        if (!controller.signal.aborted) { setMetadata(new Map()); setFailed(true) }
      })
      return track(() => controller.abort())
    }, [current, display, detailPath])
    useLayoutEffect(() => {
      const panel = browser.current?.querySelector('.hs-file-panes')
      if (panel) panel.scrollLeft = display === 'columns' ? panel.scrollWidth : 0
    }, [current?.path, display])
    function choose(value) {
      preferred = value
      setMode(value)
      persist(sessionId, value)
    }
    function details(row) {
      return fileDetails({...metadata.get(row.path), name: row.name, folder: row.folder})
    }
    function keyboard(event) {
      if (event.isComposing || event.ctrlKey || event.metaKey || event.shiftKey) return
      const key = event.key
      if (!search && levels.length > 1 && (key === 'Backspace' || (event.altKey && key === 'ArrowUp'))) {
        event.preventDefault()
        actions.current.back()
        return
      }
      const column = event.target.closest('.hs-file-panel')
      if (!column || event.altKey) return
      const entries = [...column.querySelectorAll('[data-hs-entry]')]
      const index = entries.indexOf(event.target)
      const across = display === 'icons' ? getComputedStyle(column).gridTemplateColumns.split(' ').length : 1
      const step = key === 'ArrowDown' ? across : key === 'ArrowUp' ? -across
        : key === 'ArrowLeft' ? -1 : key === 'ArrowRight' ? 1 : 0
      if (!step) return
      event.preventDefault()
      let next = entries[index + step]
      if (display === 'columns' && (key === 'ArrowLeft' || key === 'ArrowRight')) {
        next = key === 'ArrowLeft' ? column.previousElementSibling?.querySelector('.is-open')
          : column.nextElementSibling?.querySelector('[data-hs-entry]')
      }
      if (next) { next.focus(); next.click() }
      else if (key === 'ArrowUp') snapshot.host.querySelector('[data-files-search]')?.focus()
    }
    function entry(row, depth) {
      const opened = levels[depth + 1]?.path === row.path
      const chosen = selected === row.path
      const info = display === 'list' && details(row)
      const open = () => actions.current.open(row, depth)
      return h('button', {
        type: 'button', key: row.path, title: workspacePath(row.path), 'aria-label': row.name, 'aria-pressed': chosen,
        'data-hs-entry': workspacePath(row.path), className: 'hs-file-entry' + (row.folder ? ' is-folder' : '') + (opened ? ' is-open' : '') + (chosen ? ' is-selected' : ''),
        onContextMenu: row.menu, onClick: () => actions.current.select(row), onDoubleClick: open,
        onKeyDown(event) {
          if (event.key === 'Enter' && !event.isComposing) { event.preventDefault(); if (!event.repeat) open() }
        },
      },
      h('span', {className:'hs-file-label'}, glyph(row, opened, display === 'icons' ? 36 : 17),
        h('span', null, row.name, search && h('small', null, row.path.slice(absolutePath.length + 1)))),
      info && fields.map(([field]) => h('span', {key:field, title:info[field]}, info[field])),
      display === 'columns' && row.folder && icon('M9 5l7 7-7 7'))
    }
    function directory(col) {
      const title = col.depth ? col.path.slice(col.path.lastIndexOf('/') + 1) : absolutePath.split(/[/\\]/).filter(Boolean).at(-1)
      return h('div', {className:'hs-file-panel', key:col.path, role:'group', 'aria-label':title},
        display === 'columns' && h('div', {className:'hs-file-heading', title:workspacePath(col.path)}, title),
        display === 'list' && h('div', {className:'hs-file-heading'}, h('span', null, '名称'),
          fields.map(([key, label]) => h('span', {key}, label))),
        col.rows.map(row => entry(row, col.depth)),
        col.notes.map((text,i) => h('div', {key:i, className:'hs-file-note'}, text)))
    }
    function status() {
      if (!selection) return h('span', null, current.rows.length + ' 项，单击查看信息，双击或按 Enter 打开')
      const values = details(selection)
      return h('div', {className:'hs-file-inspector', 'aria-label':'所选项信息', role:'group'},
        h('div', {className:'hs-file-summary'}, glyph(selection, false, 24),
          h('div', null, h('strong', {title:selection.name}, selection.name),
            h('span', {title:workspacePath(selection.path)}, workspacePath(selection.path)))),
        ...fields.map(([key,label]) => h('div', {key}, h('span', null, label), h('strong', null, values[key]))))
    }
    return h('div', {className:'hs-file-views', role:'group', 'aria-label':'文件显示方式', ref:anchor},
      ...views.map(([id, label, path]) => h('button', {type:'button', key:id, 'aria-label':label, title:label,
        disabled:search, 'aria-pressed':display === id, onClick:() => choose(id)}, icon(path))),
      current && createPortal(h('div', {className:'hs-file-browser', ref:browser, 'data-view':display, onKeyDown:keyboard},
        levels.length > 1 && h('button', {type:'button', className:'hs-file-up', 'aria-label':'返回上一级',
          onClick:() => actions.current.back()}, icon('M5 11l7-7 7 7M12 4v16'), '上一级',
          h('span', {title:workspacePath(current.path)}, levels.slice(1).map(col => col.path.slice(col.path.lastIndexOf('/') + 1)).join(' / '))),
        h('div', {className:'hs-file-panes'}, columns.map(directory)),
        h('div', {className:'hs-file-status','aria-live':'polite'},status(),
          failed && h('button', {type:'button', onClick:actions.current.sync}, '重试读取属性'))),
      snapshot.host))
  }
  const name = 'sidebar.right.tab.files.actions'
  ctx.slots.inject(name, () => ctx.slots.register({name, id:'hscredit-file-views', order:10}, FileViews))
}
