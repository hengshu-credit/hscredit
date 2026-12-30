// 时间快照留在原生会话和轨迹里，只有发给模型的副本需要排除它。
export const inject = ['llm']

export function apply(ctx) {
  ctx.effect(() => {
    // DSH 0.3.0-rc.3 的 llm/stream 使用冻结请求，不能通过 next() 替换。
    // forAdapter 是普通请求和预备请求共用的最后一步，升级 DSH 时需复验此内部接口。
    const llm = ctx.llm
    const original = llm.forAdapter
    if (typeof original !== 'function') throw Error('当前 DSH 版本不支持模型上下文过滤')
    const previous = Object.getOwnPropertyDescriptor(llm, 'forAdapter')
    function forAdapter(...args) {
      const request = original.apply(this, args)
      const messages = request.messages.filter(message =>
        message.role !== 'user' || message.source?.kind !== 'time-context')
      if (messages.length === request.messages.length) return request
      if (Object.isFrozen(request)) return Object.freeze({...request, messages: Object.freeze(messages)})
      return {...request, messages}
    }
    llm.forAdapter = forAdapter
    return () => {
      // Cordis 代理会包装读取到的方法，按实例上的原始描述符判断是否仍由本插件接管。
      if (Object.getOwnPropertyDescriptor(llm, 'forAdapter')?.value !== forAdapter) return
      if (previous) Object.defineProperty(llm, 'forAdapter', previous)
      else delete llm.forAdapter
    }
  }, 'hscredit: model context')
}
