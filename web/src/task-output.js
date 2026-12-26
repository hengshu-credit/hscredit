import {runningStatuses} from './exploration.js'

const maxCharacters = 32000

export function filterOutput(text, value) {
  const keyword=value.trim().toLowerCase()
  return keyword?text.split('\n').filter(line=>line.toLowerCase().includes(keyword)).join('\n'):text
}

export function appendOutput(previous, output) {
  if (!output?.text && !output?.reset) return previous
  const text = (output.reset ? '' : previous) + output.text
    .replace(/\x1b\[[0-9;?]*[a-zA-Z]/g, '').replace(/\r\n?/g, '\n')
  return output.reset || text.length > maxCharacters ? '… 仅显示最近输出 …\n' + text.slice(-maxCharacters) : text
}

// 同一任务最多一个在途请求。浏览器回到前台时从上次读到的位置接续。
export function followOutput(id, request, signal, update, reportError) {
  let timer, busy = false, finished = false, offset = 0, version = ''
  function stop() {
    clearTimeout(timer)
    document.removeEventListener('visibilitychange', poll)
  }
  async function poll() {
    clearTimeout(timer)
    if (signal.aborted || busy || document.hidden || finished) return
    busy = true
    let delay = 750
    try {
      const query = new URLSearchParams({offset, preview_version:version})
      const {output = {}, ...state} = await request('/jobs/' + id + '/progress?' + query, {signal})
      if (signal.aborted) return
      // 终态可能还需要读取完整分析结果。处理成功后再提交游标，失败时保留重试机会。
      await update(state, output)
      if (signal.aborted) return
      offset = output.offset ?? offset
      version = output.preview_version ?? version
      finished = !runningStatuses.includes(state.status)
      reportError('')
    } catch (error) {
      if (!signal.aborted) reportError(error.message)
      delay = 2500
    } finally {
      busy = false
      if (finished || signal.aborted) stop()
      else if (!document.hidden) timer = setTimeout(poll, delay)
    }
  }
  signal.addEventListener('abort', stop, {once:true})
  document.addEventListener('visibilitychange', poll)
  poll()
}
