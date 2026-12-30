// 只调整模型请求的恢复策略。计数、倒计时、取消和重发仍由 DSH 的 llm-retry 负责。
const messages = new Map([
  ['RATE_LIMIT', '模型服务限流，当前请求过于频繁或令牌用量已达上限。'],
  ['TIMEOUT', '模型响应超时。'],
  ['TRANSPORT', '与模型服务的连接中断。'],
  ['SERVER', '模型服务暂时不可用。'],
])

export function installRecovery(ctx, {resolveRetryPolicy, LlmError}) {
  const defaults = resolveRetryPolicy(undefined, 'hscredit')
  // 原生 5 次重试约 15.5 秒就用完。限流时改为约 5、10、20、40 秒，覆盖一分钟的配额窗口。
  // 服务端返回 Retry-After 时原生优先采用该值，超过一分钟则停止，不提前重发。
  const limited = resolveRetryPolicy({
    mode: 'normal', maxRetries: 4, backoff: {initialDelayMs: 5000, maxDelayMs: 60000},
  }, 'hscredit')
  const steps = new WeakMap()
  ctx.on('agent/request-error', async (request, next) => {
    const {agent, turn, step, provider, retryPolicy, failure, signal} = request
    // 锁定的 DSH 版本仅在未配置策略时共享默认错误码数组。显式配置（包括关闭重试）原样交回。
    if (signal.aborted || retryPolicy?.mode !== 'normal' || retryPolicy.retryableCodes !== defaults.retryableCodes ||
        !retryPolicy.retryableCodes.includes(failure.code)) return next()

    // DSH 按服务商和完整策略分别计数。同一步交替出现 429 / 5xx 时不能换策略重置预算。
    let current = steps.get(agent)
    if (current?.turn !== turn || current.step !== step) {
      current = {turn, step, providers: new Map()}
      steps.set(agent, current)
    }
    if (!current.providers.has(provider)) {
      current.providers.set(provider, failure.code === 'RATE_LIMIT' ? limited : retryPolicy)
    }
    request.retryPolicy = current.providers.get(provider)
    const message = messages.get(failure.code)
    if (!message) return next()

    // 仅替换重试和结束提示，保留原始尝试、错误码、HTTP 状态及服务端请求编号。
    request.failure = {...failure, message}
    const action = await next()
    if (action?.kind === 'retry' || signal.aborted) return action
    const delay = failure.providerRetryAfterMs
    const hint = delay > 0 ? '请至少等待 ' + Math.ceil(delay / 1000) + ' 秒后重试。' : '请稍后重试。'
    throw LlmError.fromFailure({...failure, message: message + hint})
  }, {prepend: true})
}
