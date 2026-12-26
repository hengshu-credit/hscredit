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

    function ContextActions({sessionId, inputActions}) {
      const anchor = useRef(null)
      function send(type, requestId) {
        if (origin) parent.postMessage({channel, type, sessionId, requestId}, origin)
      }
      useEffect(() => {
        function receive(event) {
          const message = event.data
          if (event.source !== parent || message?.channel !== channel) return
          if (!origin && !document.referrer && message.type === 'init') origin = allowedOrigin(event.origin)
          if (!origin || event.origin !== origin || !anchor.current) return
          if (message.type === 'init') return send('ready')
          const {type, text, requestId, summary} = message
          if (!sessionId || message.sessionId !== sessionId || !['quote', 'suggest'].includes(type)) return
          if (typeof requestId !== 'string' || !requestId || typeof text !== 'string' || !text.trim()) return
          const key = JSON.stringify([sessionId, requestId])
          if (!consumed.has(key)) {
            const label = typeof summary === 'string' ? summary.trim().slice(0, 120) : ''
            const accepted = type === 'quote'
              ? inputActions.insertQuote(text, label ? {label: '引用', title: label, body: label} : undefined)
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
          onClick() {
            inputActions.persistDraft()
            send(type)
          },
        }, h('svg', {width: 16, height: 16, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor',
          strokeWidth: 1.7, strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true},
        h('path', {d: path})), h('span', null, label))
      }
      return h('div', {ref: anchor, className: 'hscredit-context-actions'},
        h('style', null, `
          .hscredit-context-actions {display:flex;align-items:center;gap:4px}
          .hscredit-context-actions button {display:flex;align-items:center;gap:4px;white-space:nowrap;
            border:1px solid var(--dsw-alias-border-l1);border-radius:8px;height:28px;padding:0 7px;cursor:pointer;
            color:var(--dsw-alias-label-secondary);background:transparent;font:inherit;font-size:12px}
          .hscredit-context-actions button:hover {background:var(--dsw-alias-interactive-bg-hover);color:var(--dsw-alias-label-primary)}
          @media (max-width:600px) {.hscredit-context-actions button span {display:none}}
        `),
        button('pick', '点选内容', 'M3 8V4h5m8 0h5v4m-18 8v4h5m3-10 1 11 3-4 4 4 2-2-4-4 4-2z'),
        button('page', '引用页面', 'M5 3h10l4 4v14H5zM14 3v5h5M9 12h6m-6 4h4'))
    }
    return {
      inject: ['slots'],
      apply(ctx) {
        if (parent === window || (document.referrer && !origin)) return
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
