// 列宽拖动时滚动表格本身；高度拖动时只滚动外层输出区或笔记本。
function scrollHost(handle, vertical, view) {
  if (!vertical) return handle.closest('.hs-table-scroll')
  let notebook
  for (let el = handle.parentElement; el; el = el.parentElement) {
    if (!/^(auto|scroll|overlay)$/.test(view.getComputedStyle(el).overflowY)) continue
    if (el.scrollHeight > el.clientHeight) return el
    // 起拖时笔记本内容恰好未溢出，表格拉高后才会出现滚动条。
    if (!notebook && el.matches?.('.jp-Notebook,.jp-WindowedPanel-outer')) notebook = el
  }
  return notebook || handle.ownerDocument.scrollingElement
}

function grip(event) {
  return event.target.closest?.('[data-hs-resize]')
}

function apply(handle, control, value) {
  const px = Math.max(control.min, Math.min(control.max, Math.round(value)))
  control.set(px)
  handle.setAttribute('aria-valuenow', px)
  return px
}

// 宽表只注册一组事件。第一次沿手柄方向发生位移时才开始调整，避免单击改变布局。
export function bindDrag(frame, resolve) {
  const view = frame.ownerDocument.defaultView
  const lifetime = new AbortController()
  const options = {signal:lifetime.signal}
  let drag, animation

  function update() {
    const {control, handle, pos, start, scrolled} = drag
    drag.value = apply(handle, control, control.value + pos - start + scrolled)
    handle.dataset.size = drag.value + ' px'
    if (drag.vertical) handle.dataset.height = handle.dataset.size
  }

  function scroll(time) {
    animation = null
    const {host, pos, vertical, direction, control, value} = drag
    const rect = host.getBoundingClientRect()
    const top = Math.max(0, vertical ? rect.top : rect.left)
    const bottom = vertical ? Math.min(view.innerHeight, rect.bottom) : Math.min(view.innerWidth, rect.right)
    const edge = Math.min(44, (bottom - top) / 4)
    const distance = direction > 0 ? bottom - pos : pos - top
    const room = direction > 0 ? control.max - value : value - control.min
    if (edge <= 0 || distance >= edge || room <= 0) return
    const elapsed = drag.time == null ? 16 : Math.min(32, time - drag.time)
    drag.time = time
    const speed = Math.ceil(0.3 * elapsed * (1 - Math.max(0, distance) / edge) ** 2)
    const before = host[drag.axis]
    host[drag.axis] += direction * Math.min(speed, room)
    // 只补偿本次自动滚动产生的位移，避免缩小时浏览器自动回卷被重复计算。
    if (host[drag.axis] === before) return
    drag.scrolled += host[drag.axis] - before
    update()
    animation = view.requestAnimationFrame(scroll)
  }

  function move(event) {
    if (!drag || event.pointerId !== drag.id) return
    const pos = drag.vertical ? event.clientY : event.clientX
    if (pos === drag.pos || (!drag.active && Math.abs(pos - drag.start) < 3)) return
    if (!drag.active) {
      drag.active = true
      drag.handle.classList.add('is-dragging')
    }
    drag.direction = Math.sign(pos - drag.pos)
    drag.pos = pos
    update()
    if (drag.host && animation == null) animation = view.requestAnimationFrame(scroll)
  }

  function finish(event) {
    if (!drag || (event?.pointerId != null && event.pointerId !== drag.id)) return
    const commit = event?.type === 'pointerup'
    if (commit) move(event)
    const {handle, control, id, host, axis, offset, active, session} = drag
    drag = null
    session.abort()
    if (animation != null) view.cancelAnimationFrame(animation)
    animation = null
    if (handle.hasPointerCapture(id)) handle.releasePointerCapture(id)
    handle.classList.remove('is-dragging')
    delete handle.dataset.size
    delete handle.dataset.height
    if (!commit && active) {
      if (control.cancel) control.cancel()
      else control.set(control.value)
      handle.setAttribute('aria-valuenow', control.value)
      if (host) host[axis] = offset
    }
  }

  frame.addEventListener('pointerdown', event => {
    const handle = grip(event)
    if (!handle || drag || !event.isPrimary || event.button !== 0) return
    event.preventDefault()
    event.stopPropagation()
    const control = resolve(handle)
    if (!control) return
    const vertical = handle.dataset.hsResize === 'height'
    const host = scrollHost(handle, vertical, view)
    const axis = vertical ? 'scrollTop' : 'scrollLeft'
    const start = vertical ? event.clientY : event.clientX
    const session = new AbortController()
    drag = {handle, control, vertical, id:event.pointerId, start, pos:start, host, axis, offset:host?.[axis], scrolled:0, session}
    handle.setPointerCapture(event.pointerId)
    handle.focus({preventScroll:true})
    const {signal} = session
    view.addEventListener('blur', finish, {signal})
    view.addEventListener('keydown', e => {
      if (e.key !== 'Escape') return
      e.preventDefault()
      e.stopPropagation()
      finish()
    }, {capture:true, signal})
  }, options)
  frame.addEventListener('pointermove', move, options)
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) frame.addEventListener(type, finish, options)

  function adjust(event) {
    const handle = grip(event)
    if (!handle || drag) return
    const vertical = handle.dataset.hsResize === 'height'
    const reset = event.type === 'dblclick' || event.key === 'Home'
    const direction = vertical ? {ArrowUp:-1,ArrowDown:1} : {ArrowLeft:-1,ArrowRight:1}
    if (!reset && !direction[event.key]) return
    event.preventDefault()
    event.stopPropagation()
    const control = resolve(handle)
    if (!control) return
    if (reset) {
      control.reset()
      handle.removeAttribute('aria-valuenow')
    } else {
      const step = (vertical ? 16 : 8) * (event.shiftKey ? 3 : 1)
      apply(handle, control, control.value + step * direction[event.key])
    }
    handle.scrollIntoView({block:'nearest', inline:'nearest'})
  }
  frame.addEventListener('keydown', adjust, options)
  frame.addEventListener('dblclick', adjust, options)
  frame.addEventListener('click', e => { if (grip(e)) e.stopPropagation() }, options)
  return () => {
    finish()
    lifetime.abort()
  }
}
