// 平台的方案标题与可取数的中间节点均可展开，只有前者不能选中。
export function datasetRows(roots, collapsed) {
  const rows = []
  function visit(items, parent) {
    items.forEach((item, index) => {
      const row = {
        item, parent, level:parent ? parent.level + 1 : 1,
        path:parent ? parent.path + ' / ' + item.name : item.name,
        position:index + 1, size:items.length,
      }
      rows.push(row)
      if (item.children?.length && !collapsed.has(item.id)) visit(item.children, row)
    })
  }
  visit(roots, null)
  return rows
}

export function datasetPicker(trigger, menu, select) {
  const collapsed = new Set()
  let roots = [], selected, rows = [], active = -1
  const opened = () => trigger.getAttribute('aria-expanded') === 'true'

  function highlight(index) {
    if (!rows[index]) return
    menu.children[active]?.classList.remove('hs-active')
    active = index
    const row = menu.children[index]
    row.classList.add('hs-active')
    trigger.setAttribute('aria-activedescendant', row.id)
    row.scrollIntoView({block:'nearest'})
  }

  function render() {
    rows = datasetRows(roots, collapsed)
    menu.replaceChildren(...rows.map(({item, level, path, position, size}, index) => {
      const row = document.createElement('div')
      row.id = menu.id + '-' + index
      row.title = path
      row.setAttribute('role','treeitem')
      row.setAttribute('aria-label', item.name)
      row.setAttribute('aria-level', level)
      row.setAttribute('aria-posinset', position)
      row.setAttribute('aria-setsize', size)
      row.style.setProperty('--hs-depth', level - 1)
      if (item.children?.length) row.setAttribute('aria-expanded', !collapsed.has(item.id))
      if (item.isGroup) row.classList.add('hs-group')
      else row.setAttribute('aria-selected', item.id === selected)
      const arrow = document.createElement('span')
      arrow.className = 'hs-toggle'
      arrow.setAttribute('aria-hidden','true')
      const name = document.createElement('span')
      name.className = 'hs-label'
      name.textContent = item.name
      row.append(arrow, name)
      row.onclick = event => {
        if (item.isGroup || (event.target === arrow && item.children?.length)) toggle(index)
        else choose(item)
      }
      return row
    }))
  }

  function toggle(index) {
    const {id, children} = rows[index].item
    if (!children?.length) return
    if (collapsed.has(id)) collapsed.delete(id)
    else collapsed.add(id)
    render()
    highlight(index)
  }

  function close() {
    if (!opened()) return
    trigger.setAttribute('aria-expanded', 'false')
    trigger.removeAttribute('aria-activedescendant')
    menu.hidePopover?.()
    menu.hidden = true
  }

  function choose(item) {
    if (item.isGroup) return toggle(active)
    close()
    select(item.id)
  }

  function open() {
    if (!roots.length) return
    render()
    const rect = trigger.getBoundingClientRect()
    const below = window.innerHeight - rect.bottom - 10
    const above = rect.top - 10
    const up = below < 220 && above > below
    const width = Math.min(rect.width, window.innerWidth - 12)
    Object.assign(menu.style, {
      width:width + 'px', maxHeight:Math.min(330, up ? above : below) + 'px',
      left:Math.max(6, Math.min(rect.left, window.innerWidth - width - 6)) + 'px',
      top:up ? 'auto' : rect.bottom + 4 + 'px',
      bottom:up ? window.innerHeight - rect.top + 4 + 'px' : 'auto',
    })
    menu.hidden = false
    menu.showPopover?.()
    trigger.setAttribute('aria-expanded', 'true')
    highlight(Math.max(0, rows.findIndex(row => row.item.id === selected)))
  }

  trigger.onclick = () => opened() ? close() : open()
  trigger.onblur = close
  menu.onmousedown = event => event.preventDefault()
  trigger.onkeydown = event => {
    const key = event.key
    if (key === 'Tab') return close()
    if (!opened() && !['ArrowDown','ArrowUp'].includes(key)) return
    if (!['ArrowDown','ArrowUp','ArrowLeft','ArrowRight','Home','End','Enter',' ','Escape'].includes(key)) return
    event.preventDefault()
    event.stopPropagation()
    if (!opened()) return open()
    const {item, parent} = rows[active]
    if (key === 'Escape') close()
    else if (key === 'Enter' || key === ' ') choose(item)
    else if (key === 'ArrowLeft') {
      if (item.children?.length && !collapsed.has(item.id)) toggle(active)
      else if (parent) highlight(rows.indexOf(parent))
    } else if (key === 'ArrowRight') {
      if (collapsed.has(item.id)) toggle(active)
      else if (item.children?.length) highlight(active + 1)
    } else if (key === 'Home') highlight(0)
    else if (key === 'End') highlight(rows.length - 1)
    else highlight(active + (key === 'ArrowDown' ? 1 : -1))
  }
  const form = trigger.closest('.hs-form')
  form.addEventListener('scroll', close)
  window.addEventListener('resize', close)
  return {
    close,
    update(items, id) {
      close()
      roots = items
      const current = datasetRows(roots, new Set()).find(row => row.item.id === id)
      if (id !== selected) {
        for (let node = current?.parent; node; node = node.parent) collapsed.delete(node.item.id)
      }
      selected = id
      trigger.disabled = !roots.length
      trigger.title = current?.path || ''
      trigger.firstElementChild.textContent = current?.item.name || (roots.length ? '请选择数据集' : '暂无数据集')
    },
    dispose() {
      close()
      form.removeEventListener('scroll', close)
      window.removeEventListener('resize', close)
    }
  }
}
