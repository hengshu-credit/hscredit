// 只对点选的统计结果开放。数据加工、样本预览也用 DataTable，不能根据组件类型推定可引用。
const scope='[data-assistant-stats]'
const body='.el-table__body-wrapper'
const skip='[hidden],[inert],[aria-hidden="true"],.sr-only,.is-hidden,.el-popper,svg,button,style,script,template'
const restricted='[data-sensitive],[contenteditable],input,select,textarea,a,code,pre,iframe,.monaco-editor'
const masked='（已隐藏）'
const maxCells=50000

export function statisticsOwner(element){
  const owner=element.closest(scope)
  if(!owner)return null
  const table=owner.matches('.data-table')?owner.querySelector('.el-table'):owner
  return table?.contains(element)?table:null
}

// 只读展示文本，不读 title、表单值、业务对象或事件。不因滚动区裁剪而丢失已渲染的行列。
export function cellText(cell,clean){
  if(cell.closest(restricted)||cell.querySelector(restricted))return masked
  let value=''
  function collect(element){
    if(element.matches(skip)||element.checkVisibility&&!element.checkVisibility({checkOpacity:true,checkVisibilityCSS:true}))return
    for(const node of element.childNodes){
      if(node.nodeType===3)value+=node.textContent
      else if(node.nodeType===1)collect(node)
    }
  }
  collect(cell)
  return clean(value,4096,true)||(value.trim()?masked:'')
}

// Element Plus 分别渲染表头和表体，直接读取当前排序、筛选、分页后的结果。
export function statisticsTable(root,clean){
  const table=statisticsOwner(root)
  if(!table||table.closest(restricted))return
  const head=table.querySelector('thead')
  const list=table.querySelector('tbody')
  if(!list||!root.contains(list)&&!list.contains(root))return
  const full=root.contains(head)
  const selected=root.matches('tr')?[root]:Array.from(list?.rows||[])
  const rows=selected.filter(row=>root.contains(row)&&row.getClientRects().length&&!row.closest(skip))
  if(!rows.length||!rows[0].cells.length)return
  const cells=Array.from(rows[0].cells)
  const widths=cells.map(cell=>Math.round(cell.getBoundingClientRect().width))
  const aligns=cells.map(cell=>getComputedStyle(cell).textAlign)
  const header=full?Array.from(head?.rows||[],row=>Array.from(row.cells,cell=>({
    text:cellText(cell,clean),cols:cell.colSpan,rows:cell.rowSpan,
  }))):[]
  const scroll=full&&(table.querySelector(body+' .el-scrollbar__wrap')||table)
  const height=Math.round(rows[0].getBoundingClientRect().height)
  const count=Math.floor(maxCells/cells.length)
  const values=rows.slice(0,count).map(row=>Array.from(row.cells,cell=>cellText(cell,clean)))
  const wide=scroll&&scroll.scrollWidth>scroll.clientWidth+1
  return {kind:'stats',header,widths,aligns,height,wide:!!wide,rows:values,total:rows.length,
    left:Math.round(scroll?.scrollLeft||0),top:Math.round(scroll?.scrollTop||0)}
}
