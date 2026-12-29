// 运行在无同源权限的 iframe 中。DSH Web 的客户端照常启动，但只能读取当前分享的内存快照。
;(() => {
  const sid = 'shared-session'
  const access = {
    type: 'baseline', owner: false,
    grants: [{resource: {kind: 'session', id: sid}, actions: ['session/follow', 'session/page']}],
  }
  // DSH 用此偏好恢复当前会话。匿名窗口的偏好和草稿都不读写浏览器存储。
  for (const key of ['localStorage', 'sessionStorage']) {
    const entries = new Map()
    Object.defineProperty(window, key, {value: {
      get length() { return entries.size },
      key: i => [...entries.keys()][i] ?? null,
      getItem: k => entries.get(String(k)) ?? null,
      setItem: (k, v) => entries.set(String(k), String(v)),
      removeItem: k => entries.delete(String(k)),
      clear: () => entries.clear(),
    }})
  }
  window.localStorage.setItem('dsh.sessions.current', JSON.stringify({sessionId: sid}))

  // 使用 ui-settings 的只读描述启用 DSH 自带的轨迹页签。
  const schema = {uid: 2, refs: {
    1: {type: 'boolean', meta: {default: true}},
    2: {type: 'object', meta: {default: {}}, dict: {enabled: 1}},
  }}
  function transport(events, title) {
    const time = events[0].time
    const cursor = events.length - 1
    const projections = {asOfSeq: cursor, values: {title, sessionListMetadata: {blank: false, lastPromptAt: time}}}
    const header = {version: 4, id: sid, createdAt: time, isSeeded: false, agentPreset: 'standard'}
    const records = events.map(event => ({type: 'event', event}))
    const streams = new Map([
      ['$events', {type: 'ready', clientId: 'guest', host: {home: ''}}],
      ['remoteAccess/follow', access],
      ['workspace/follow', {type: 'baseline', value: {items: [], archivedSessionIds: [], pinnedSessionIds: []}}],
      ['session/control', {type: 'baseline', value: {projections: {[sid]: projections}}}],
      ['session/follow', {type: 'snapshot', header, cursor, records, hasMore: false, projections, assistantStream: {revision: 0}}],
    ])
    const reads = new Map([
      ['settings/describe', {writable: false, hasDocument: false, namespaces: [
        {ns: 'ui-settings', schema, value: {enabled: true}, applies: 'live', secrets: [], revision: 1, autoGenerate: false},
      ]}],
      ['session/list', {items: [{
        sessionId: sid, updatedAt: time, running: false, blank: false, agentAvailable: false,
        projections: {kind: 'sequenced', ...projections},
      }]}],
      ['session/projections', {kind: 'sequenced', ...projections}],
      ['session/page', {records, hasMore: false}],
    ])
    // 没有网络回退路径。即使通过快捷键或脚本触发写操作，也不会到达发布者的 Harness。
    return {rpc: {
      async call(path, method) {
        if (reads.has(method)) return {ok: true, value: reads.get(method)}
        return {ok: false, error: {code: 'forbidden', message: '会话分享仅供查看', details: {}}}
      },
      async *open(path, method, payload, signal) {
        if (!streams.has(method)) throw Error('会话分享仅供查看')
        yield streams.get(method)
        if (!signal.aborted) await new Promise(resolve => signal.addEventListener('abort', resolve, {once: true}))
      },
    }}
  }

  function applyTheme({dark, vars, variation}) {
    const root = document.documentElement
    root.dataset.hsTheme = dark ? 'dark' : 'light'
    root.style.colorScheme = root.dataset.hsTheme
    document.body?.toggleAttribute('data-ds-dark-theme', dark)
    for (const [key, value] of Object.entries({...vars, variation})) root.style.setProperty('--hs-' + key, value)
  }

  // 由子窗创建专用通道，只有嵌入它的同站平台能收到端口。链接令牌和所有者凭据均留在窗外。
  if (window.parent === window) return
  const {port1, port2} = new MessageChannel()
  const ready = window.__DSH_BOOT_READY__
  window.__DSH_REMOTE_ACCESS__ = access
  port1.onmessage = ({data}) => {
    if (data.theme) applyTheme(data.theme)
    if (data.font) {
      const face = new FontFace('AlimamaFangYuanTiVF', data.font, {weight: '100 900'})
      face.load().then(font => document.fonts.add(font)).catch(() => {})
    }
    if (!data.events?.length || window.__DSH_TRANSPORT__) return
    window.__DSH_TRANSPORT__ = transport(data.events, data.title)
    ready.resolve()
  }
  window.parent.postMessage('hscredit:share-viewer', location.origin, [port2])
})()
