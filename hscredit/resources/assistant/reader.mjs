// 只参与会话选择与权限控制。对话节点、工具详情、页签和轨迹都由原生模块渲染。
window.__ModuleLoader__.load({id: 'hscredit-reader', factory: () => ({
  inject: ['uiWorkspace', 'sessions', 'uiConversation'],
  apply(ctx) {
    const sid = 'shared-session'
    let opened = false
    function select() {
      if (!ctx.sessions.list.getSnapshot().byId[sid]) return
      if (!opened) {
        opened = true
        ctx.uiWorkspace.openSession(sid)
      }
      ctx.sessions.scope(sid)?.get('conversation')?.blocks.set(sid, {reason: '只读分享'})
    }
    ctx.effect(() => ctx.sessions.list.subscribe(select), 'hscredit: shared session')
    select()
    const style = document.createElement('style')
    style.textContent = `
      [data-slot="root"] > [class*="_frame"] {grid-template-columns:0 minmax(0,1fr) 0!important}
      [data-slot="root"] > [class*="_frame"] > :not([class*="_centerCol"]),
      [data-sidebar-toggle], [data-conversation-header-corner], [data-slot-factory="contextMenu.button"],
      [data-slot="conversation.composer"], [data-slot="conversation.composer.bar"] {display:none!important}
    `
    document.head.append(style)
    function scheme() {
      const dark = document.documentElement.dataset.hsTheme === 'dark'
      document.body.toggleAttribute('data-ds-dark-theme', dark)
    }
    scheme()
    ctx.on('theme/change', () => queueMicrotask(scheme))
    // 文本中的外部链接和本地路径不得接管嵌入窗口。
    const blockLink = event => {
      if (event.target.closest?.('a[href]')) {
        event.preventDefault()
        event.stopImmediatePropagation()
      }
    }
    document.addEventListener('click', blockLink, true)
    document.addEventListener('auxclick', blockLink, true)
    window.parent.postMessage('hscredit:share-mounted', location.origin)
  },
})})
