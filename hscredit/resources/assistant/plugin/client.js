window.__ModuleLoader__.load({
  id: 'dsh-hscredit-context',
  factory(require) {
    const {createElement: h, useEffect, useRef, useState} = require('react')
    const {Menu, IconChevronDownOutlineRegular} = require('@deepseek-ai/dsh-client-ui-primitives/client')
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

    const examples = [
      {id: 'concept', label: '为什么要看 KS 和 AUC？',
        prompt: 'KS 和 AUC 分别衡量什么？用一个简单例子说明为什么要对照测试集看。'},
      {id: 'web', label: '在 Web 上查看分箱坏率',
        prompt: '请演示在 HSCredit Web 上怎样查看分箱坏样本率。说明菜单、按钮和结果核对方法，只演示，不运行任务。'},
      {id: 'python', label: '用 Python 评估一条规则',
        prompt: '请用虚构数据给一个可运行的 HSCredit Python 示例，演示用 Rule.report 评估评分低于 600 的规则，解释命中占比和坏样本率。'},
      {id: 'flow', label: '搭建评分卡流程画布',
        prompt: '请演示评分卡流程画布需要哪些节点、如何连线，以及为什么要隔离训练集和测试集。只讲解，不保存或运行。'},
    ]
    function ExampleQuestions({inputActions, useInput}) {
      const [open, setOpen] = useState(false)
      const locked = useInput(state => state.phase !== 'plain')
      function choose(id) {
        setOpen(false)
        const item = examples.find(row => row.id === id)
        if (locked || !item) return
        // 在选区末尾插入，保留已有文字、引用和版本校验。发送仍由用户确认。
        const span = inputActions.captureInsertion()
        const text = (span.end ? '\n' : '') + item.prompt
        if (inputActions.insertText(text, {...span, start: span.end})) inputActions.persistDraft()
      }
      return h(Menu, {
        open, items: [{type: 'label', id: 'tip', text: '选择后填入草稿'}, ...examples], onSelect: choose,
        onClose: () => setOpen(false), side: 'bottom', align: 'end', portal: true, dense: true,
        anchor: h('button', {
          type: 'button', className: 'hscredit-examples', disabled: locked,
          'aria-label': '示例提问', title: '示例提问', 'aria-haspopup': 'menu', 'aria-expanded': open,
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
        '示例', h('span', null, '提问'), h(IconChevronDownOutlineRegular, {size: 12})),
      })
    }

    // DSH 原生引用会被序列化为 Markdown。只接管衡枢的页面和控件，普通引用仍由 DSH 渲染。
    const prefix = '衡枢业务上下文'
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

    function registerMessageTags(ctx) {
      ctx.inject(['uiConversation'], scope => {
        scope.effect(() => scope.uiConversation.userText.register({
          id: 'hscredit-context', order: -20,
          match(text, from) {
            const pattern = /^> 衡枢业务上下文[^\n]*\n> \x60{3}json\n(?:> [^\n]*\n)+?> \x60{3}(?=\s|$)/gm
            pattern.lastIndex = from
            for (let match; (match = pattern.exec(text));) {
              if (decodeQuote(match[0])) return {id: 'hscredit-context', start: match.index, end: pattern.lastIndex, data: {text: match[0]}}
            }
          },
        }), 'hscredit: message context')
      })
      ctx.slots.inject('conversation.user.text.node', () => ctx.slots.register({
        name: 'conversation.user.text.node', key: 'hscredit-context', priority: 100,
      }, ({node}) => {
        const quote = decodeQuote(node.data.text)
        return quote && h('span', {className: 'hs-context-tag'},
          h('button', {type: 'button', title: quote.title, 'aria-label': '预览引用 ' + quote.label,
            onClick: () => previewQuote(quote)}, quote.label))
      }))
    }

    // 历史消息可能是手工输入的。预览只保留快照格式允许的标签和类名，不执行引用中的脚本。
    function webPreview(block, fit) {
      const fragment = document.createElement('template')
      fragment.innerHTML = block.html
      for (const node of fragment.content.querySelectorAll('*')) {
        if (!/^(main|button|div|span|h[1-6])$/.test(node.localName) || node.namespaceURI !== 'http://www.w3.org/1999/xhtml') {
          node.remove()
          continue
        }
        for (const attr of [...node.attributes]) if (attr.name !== 'class') node.removeAttributeNode(attr)
      }
      const frame = document.createElement('iframe')
      frame.title = '网页预览'
      frame.setAttribute('sandbox', '')
      frame.referrerPolicy = 'no-referrer'
      const css = typeof block.css === 'string' ? block.css.replace(/<\/style/gi, '<\\/style') : ''
      const width = Number(block.width)
      const canFit = width > 0 && Number.isFinite(width) && CSS.supports('zoom', 'calc(1px / 1px)')
      const head = '<!doctype html><html><head><meta charset="utf-8">' +
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'">' +
        '<style>body{margin:0;padding:16px;box-sizing:border-box;display:grid;justify-items:safe center;align-items:safe center;min-height:100vh}' +
        css + '\n*{animation:none!important;transition:none!important}'
      const tail = '</style></head><body inert>' + fragment.innerHTML + '</body></html>'
      fit.hidden = !canFit
      function render(fitted) {
        fit.textContent = fitted ? '原始大小' : '适应宽度'
        fit.onclick = () => render(!fitted)
        const zoom = fitted ? 'body{zoom:min(1,calc((100vw - 16px) / ' + (width + 32) + 'px))}' : ''
        frame.srcdoc = head + zoom + tail
      }
      render(canFit)
      return frame
    }

    function previewQuote({data, block, title, label}) {
      const element = (tag, text) => {
        const node = document.createElement(tag)
        if (text) node.textContent = text
        if (tag === 'button') node.type = 'button'
        return node
      }
      const dialog = element('dialog')
      dialog.className = 'hs-source-preview'
      const header = element('header'), close = element('button', '×')
      const caption = label === title ? title : title + ' · ' + label
      dialog.setAttribute('aria-label', caption)
      close.setAttribute('aria-label', '关闭预览')
      close.onclick = () => dialog.close()
      header.append(element('strong', caption), close)
      dialog.addEventListener('close', () => dialog.remove(), {once: true})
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
        ['网页预览', block.html], ['HTML', block.html], ['CSS', block.css],
        ['JavaScript', block.javascript], ['完整上下文', JSON.stringify(data, null, 2)],
      ]) {
        if (typeof content !== 'string' || !content) continue
        const tab = element('button', name)
        tab.onclick = () => {
          for (const child of toolbar.children) child.setAttribute('aria-pressed', String(child === tab))
          const preview = name === '网页预览'
          fit.hidden = true
          fit.onclick = null
          const next = preview ? webPreview(block, fit) : element('pre', content)
          body.replaceWith(next)
          body = next
          status.textContent = (data.truncated ? '部分内容已截断 · ' : '') +
            (preview ? '静态预览 · 不运行脚本' : content.length.toLocaleString() + ' 字符')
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

    let runtime
    let hasPages = false
    let hasTools = false
    let currentSession

    // 读取当前原生会话的目录，和输入框 / 菜单共用 skills/list，避免展示其它模式的技能。
    function SkillsTab({skills}) {
      const [rows, setRows] = useState(null)
      const [search, setSearch] = useState('')
      const [feedback, setFeedback] = useState('')
      const [revision, setRevision] = useState(0)
      useEffect(() => {
        const controller = new AbortController()
        const {signal} = controller
        async function load() {
          setRows(null)
          setFeedback('')
          try {
            const sessionId = currentSession
            if (!sessionId) return setRows([])
            const response = await runtime.sessions.using(sessionId, {source: 'skillCatalog', signal},
              () => skills.list({sessionId}, signal))
            if (!signal.aborted) {
              const priority = item => /^hs(bin|flow|guide|rule|select)$/.test(item.name) ? 0 : 1
              setRows(response.ok ? [...response.value.skills].sort((a, b) => priority(a) - priority(b)) : false)
            }
          } catch {
            if (!signal.aborted) setRows(false)
          }
        }
        load()
        return () => controller.abort()
      }, [revision, skills])
      async function copy(name) {
        try {
          await navigator.clipboard.writeText('/' + name)
          setFeedback('已复制 /' + name)
        } catch { setFeedback('请在对话中输入 /' + name) }
      }
      const term = search.trim().toLowerCase()
      const items = rows && rows.filter(item => (item.name + ' ' + item.description).toLowerCase().includes(term))
      const message = rows === null ? '正在读取技能…' : !rows ? '技能读取失败，请刷新重试。' :
        !rows.length ? '当前会话没有可用技能，请在新会话中选择综合助手。' : !items.length ? '没有匹配的技能。' : feedback
      return h('section', {className: 'hs-skills', 'aria-label': '当前会话技能'},
        h('style', null, `
          .hs-skills {color:var(--dsw-alias-label-primary);font-size:14px;line-height:1.6}
          .hs-skills header,.hs-skills article {display:flex;align-items:center;gap:12px}
          .hs-skills header {margin-bottom:16px}
          .hs-skills article {padding:14px 0;border-bottom:1px solid var(--dsw-alias-border-l1)}
          .hs-skills p {color:var(--dsw-alias-label-secondary);margin:4px 0;font-size:13px}
          .hs-skills input,.hs-skills button {padding:6px 10px;border:1px solid var(--dsw-alias-border-l1);border-radius:8px;font:inherit;background:transparent;color:inherit}
          .hs-skills input,.hs-skills article div {flex:1;min-width:0;overflow-wrap:anywhere}
          .hs-skills button {cursor:pointer;font-size:13px}
          .hs-skills button:hover {background:var(--dsw-alias-interactive-bg-hover)}
        `),
        h('header', null,
          h('input', {type: 'search', 'aria-label': '搜索技能', placeholder: '搜索技能', value: search,
            onChange: event => {setSearch(event.target.value);setFeedback('')}}),
          h('button', {type: 'button', onClick: () => setRevision(value => value + 1)}, '刷新')),
        h('strong', null, '当前会话技能' + (rows ? ' · ' + rows.length : '')),
        h('p', null, '在会话中输入 / 选择技能。需要分析数据时，用「衡枢工具」引用数据。'),
        h('p', {role: 'status'}, message),
        ...(items || []).map(item => h('article', {key: item.name},
          h('div', null, h('code', null, '/' + item.name), h('p', null, item.description)),
          h('button', {type: 'button', onClick: () => copy(item.name), 'aria-label': '复制 /' + item.name}, '复制指令'))))
    }
    const previewStyle = `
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
        let selected = new Set(), drag, suppress = false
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
        let snapshot
        function sync() {
          const draft = input.draftSnapshot
          if (draft !== snapshot) {
            snapshot = draft
            if (selected.size) select(new Set())
          }
          quotes.clear()
          card.querySelectorAll('[data-composer-quote]').forEach((node, index) => {
            const item = draft?.quotes?.[index]
            if (!item?.text?.startsWith(prefix)) {
              node.removeAttribute('data-hs-quote')
              node.removeAttribute('data-hs-selected')
              return
            }
            const label = item.summary?.body || item.summary?.title || '页面引用'
            node.dataset.hsQuote = ''
            node.setAttribute('title', '点击预览 · 拖动框选多个引用')
            const text = node.querySelector('[data-quote-preview-text]')
            text?.setAttribute('aria-label', '预览引用 ' + label)
            text?.setAttribute('role', 'button')
            text?.setAttribute('tabindex', '0')
            node.querySelector('button')?.setAttribute('aria-label', '移除引用 ' + label)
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
          setTimeout(() => { suppress = false }, 0)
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
        return () => { clearDrag(); controller.abort(); observer.disconnect(); unsubscribe() }
      }, [sessionId])
      return selection
    }


    function ContextActions({sessionId, inputActions}) {
      const anchor = useRef(null)
      const selection = useQuoteSelection(anchor, sessionId)
      const [pages, setPages] = useState(hasPages)
      const [tools, setTools] = useState(hasTools)
      function send(type, requestId) {
        if (origin) parent.postMessage({channel, type, sessionId, requestId}, origin)
      }
      useEffect(() => {
        if (sessionId) currentSession = sessionId
        function receive(event) {
          const message = event.data
          if (event.source !== parent || message?.channel !== channel) return
          if (!origin && !document.referrer && message.type === 'init') origin = allowedOrigin(event.origin)
          if (!origin || event.origin !== origin || !anchor.current) return
          if (message.type === 'init') {
            hasPages = message.hasPages === true
            hasTools = message.hasTools === true
            setPages(hasPages)
            setTools(hasTools)
            return send('ready')
          }
          const {type, text, requestId, summary} = message
          if (!sessionId || message.sessionId !== sessionId || !['quote', 'suggest'].includes(type)) return
          if (typeof requestId !== 'string' || !requestId || typeof text !== 'string' || !text.trim()) return
          const key = JSON.stringify([sessionId, requestId])
          if (!consumed.has(key)) {
            const context = type === 'quote' && text.startsWith(prefix) && decodeQuote(text)
            const label = context ? context.label.slice(0, 120) : typeof summary === 'string' ? summary.trim().slice(0, 120) : ''
            const accepted = type === 'quote'
              ? inputActions.insertQuote(text, label ? {label: '引用', title: context?.title || label, body: label} : undefined)
              : inputActions.insertText(text, inputActions.captureInsertion())
            if (!accepted) return
            consumed.add(key)
            if (consumed.size > 512) consumed.delete(consumed.values().next().value)
            inputActions.persistDraft()
          }
          send('consumed', requestId)
        }
        function shortcut(event) {
          if (!origin || !sessionId || event.isComposing || event.altKey || event.shiftKey ||
              !(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== 'j') return
          event.preventDefault()
          event.stopPropagation()
          if (!event.repeat) send('toggle')
        }
        window.addEventListener('keydown', shortcut, true)
        window.addEventListener('message', receive)
        // 宿主等到 ready 后才显示 iframe，握手不可依赖元素的布局尺寸。
        if (sessionId) send('ready')
        return () => {
          window.removeEventListener('message', receive)
          window.removeEventListener('keydown', shortcut, true)
        }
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
    return {
      inject: ['slots', 'sessions', 'conversation'],
      apply(ctx) {
        if (parent === window || (document.referrer && !origin)) return
        runtime = ctx
        registerMessageTags(ctx)
        ctx.inject(['remote','remote.skills'], scope => {
          const skills = scope.remote.skills
          scope.slots.inject('plugins.tab', () => scope.slots.register({
            name: 'plugins.tab', id: 'hscredit-skills', label: () => 'Skills 技能',
          }, () => h(SkillsTab, {skills})))
        })
        ctx.slots.inject('conversation.input.left', () => ctx.slots.register({
          name: 'conversation.input.left', id: 'dsh-hscredit-context', order: 30,
        }, ContextActions))
        ctx.slots.inject('conversation.input.placeholder', () => ctx.slots.register({
          name: 'conversation.input.placeholder', id: 'hscredit-prompt', select: owner => owner.sessionId ? owner : null,
        }, () => '问 HSCredit 用法，或请我演示分箱、建模…'))
        ctx.slots.inject('conversation.hero.options', () => ctx.slots.register({
          name: 'conversation.hero.options', id: 'hscredit-examples', order: 30,
        }, ExampleQuestions))
      },
    }
  },
})
