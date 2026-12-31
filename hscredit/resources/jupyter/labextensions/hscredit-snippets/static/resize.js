// 高度保存在平台所属的同源窗口，表单内的两个手柄各用自己的存储键。
export function bindHeight(target, handle, {key, min, max, onResize}) {
  const view = handle.ownerDocument.defaultView
  const form = handle.closest('.hs-form')
  const controller = new AbortController()
  const {signal} = controller
  const clamp = value => Math.max(min, Math.min(max, Math.round(value)))
  let drag, frame

  function describe() {
    const height = target.offsetHeight || parseFloat(target.style.height)
    if (!height) return
    handle.setAttribute('aria-valuenow', height)
    handle.setAttribute('aria-valuetext', height + ' 像素')
    if (drag?.active) handle.dataset.height = height + ' px'
  }

  function resize(value) {
    const css = value == null ? '' : clamp(value) + 'px'
    if (css === target.style.height) return
    target.style.height = css
    describe()
    onResize?.()
  }

  function save() {
    try {
      if (target.style.height) view.localStorage.setItem(key, String(parseFloat(target.style.height)))
      else view.localStorage.removeItem(key)
    } catch { /* 浏览器禁用存储时仍保留本次调整。 */ }
  }

  function reset() {
    resize(null)
    save()
  }

  function update() {
    resize(drag.height + drag.y - drag.startY + drag.scrolled)
  }

  function scroll(time) {
    frame = null
    const {top, bottom} = form.getBoundingClientRect()
    const edge = Math.min(48, (bottom - top) / 4)
    const down = drag.direction > 0
    const distance = down ? bottom - drag.y : drag.y - top
    const room = down ? max - target.offsetHeight : target.offsetHeight - min
    if (room <= 0 || edge <= 0 || distance >= edge) return
    // 按经过的时间限速，避免高刷新率屏幕在边缘停留片刻就拉伸几百像素。
    const elapsed = drag.lastFrame == null ? 16 : Math.min(32, time - drag.lastFrame)
    drag.lastFrame = time
    const speed = Math.ceil(0.3 * elapsed * (1 - Math.max(0, distance) / edge) ** 2)
    const before = form.scrollTop
    form.scrollTop += drag.direction * Math.min(speed, room)
    // 只补偿手柄实际滚动的距离，不把缩小时浏览器自动回卷的部分再减一次。
    if (form.scrollTop === before) return
    drag.scrolled += form.scrollTop - before
    update()
    frame = view.requestAnimationFrame(scroll)
  }

  function start(event) {
    if (drag || !event.isPrimary || event.button !== 0) return
    handle.setPointerCapture(event.pointerId)
    handle.focus({preventScroll:true})
    event.preventDefault()
    drag = {
      id:event.pointerId, startY:event.clientY, y:event.clientY, height:target.offsetHeight,
      previous:parseFloat(target.style.height) || null, top:form?.scrollTop, scrolled:0,
    }
  }

  function move(event) {
    if (!drag || drag.id !== event.pointerId || event.clientY === drag.y) return
    if (!drag.active) {
      if (Math.abs(event.clientY - drag.startY) < 3) return
      drag.active = true
      handle.classList.add('is-dragging')
    }
    drag.direction = Math.sign(event.clientY - drag.y)
    drag.y = event.clientY
    update()
    if (form && frame == null) frame = view.requestAnimationFrame(scroll)
  }

  function finish(event) {
    if (!drag || (event && event.pointerId !== drag.id)) return
    const commit = event?.type === 'pointerup'
    if (commit) move(event)
    const {id, active, previous, top} = drag
    drag = null
    if (frame != null) view.cancelAnimationFrame(frame)
    frame = null
    if (handle.hasPointerCapture(id)) handle.releasePointerCapture(id)
    handle.classList.remove('is-dragging')
    delete handle.dataset.height
    if (!active) return
    if (commit) save()
    else {
      resize(previous)
      if (form) form.scrollTop = top
    }
  }

  function keyboard(event) {
    if (drag && event.key === 'Escape') finish()
    else if (drag) return
    else if (event.key === 'Home') reset()
    else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      const step = event.shiftKey ? 48 : 16
      resize(target.offsetHeight + (event.key === 'ArrowDown' ? step : -step))
      save()
    } else return
    event.preventDefault()
    event.stopPropagation()
    handle.scrollIntoView({block:'nearest'})
  }

  handle.setAttribute('aria-valuemin', min)
  handle.setAttribute('aria-valuemax', max)
  handle.setAttribute('aria-keyshortcuts', 'ArrowUp ArrowDown Home Escape')
  let saved
  try { saved = Number(view.localStorage.getItem(key)) } catch { /* 使用默认高度。 */ }
  if (Number.isFinite(saved) && saved > 0) resize(saved)
  describe()
  // 初次绑定时右栏或字段组可能仍隐藏，显示时再读取 CSS 默认高度。
  const observer = view.ResizeObserver && new view.ResizeObserver(describe)
  observer?.observe(target)
  handle.addEventListener('pointerdown', start, {signal})
  handle.addEventListener('pointermove', move, {signal})
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    handle.addEventListener(type, finish, {signal})
  }
  handle.addEventListener('keydown', keyboard, {signal})
  handle.addEventListener('dblclick', reset, {signal})
  view.addEventListener('blur', () => finish(), {signal})
  return () => {
    finish()
    observer?.disconnect()
    controller.abort()
  }
}
