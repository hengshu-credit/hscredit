import {snapshot} from './assistant-snapshot.js'
import {cellText,statisticsOwner,statisticsTable} from './assistant-tables.js'
import {elementInfo,elementName,inspectable,inspectCaption,inspectChain,omitted} from './assistant-inspector.js'

// 只读取可见的界面标题及控件文案。表单仅允许重建外框，禁止采集选中项、输入值或占位符。
const privateNodes=[
  '.assistant-host','.assistant-drawer','.assistant-workbench','.assistant-picker','.page-footer',
  '[hidden]','[inert]','[aria-hidden="true"]','[data-sensitive]','[contenteditable]','.sr-only','.is-hidden',
  'script','style','noscript','template','iframe','object','embed','svg','canvas','pre','code','.monaco-editor',
  '.selected-names','.el-popper','.el-alert','.el-message','input[type="password"]','input[type="hidden"]','input[type="file"]',
  '.report-paper','.service-item',
].join(',')
const cells='td,[role="cell"],[role="gridcell"]'
const excluded=privateNodes+',tbody,.el-table__body-wrapper,'+cells
const fields='.el-select,.el-input,.el-textarea,.el-input-number,.field-trigger'
const inputs=fields+',input,select,textarea,option,[role="textbox"],[role="combobox"]'
const blocked=excluded+','+inputs
const assetBlocked=privateNodes+','+inputs
// 这些区域可以命中，但不能把内部数据作为普通界面文案拼进父级引用。
const protectedContent='[data-sensitive],[contenteditable],.monaco-editor,.code-editor,pre,code,.selected-names,.token-field,.service-item,.job-message,.file-picker-button .muted,.el-message,.el-alert--error,.el-popper[role="tooltip"],.el-loading-mask'
const privateText=[omitted,protectedContent,inputs,cells,'tbody','[aria-hidden="true"]','[inert]','.sr-only','.is-hidden','iframe','object','embed','canvas'].join(',')
const manualBlocked=privateText+',svg'
const structural='h1,h2,h3,h4,h5,h6,[role="heading"],.el-dialog__title,.el-form-item__label,summary,th,[role="columnheader"],[role="tab"],button,[role="button"],.stat-card'
const selectable=structural+',label,.form-help,.chart-title,.panel-heading,.el-empty__description'
const sensitive=/密码|口令|令牌|密钥|秘钥|凭据|验证码|身份证|银行卡|手机号|电子邮箱|password|passwd|credential|cookie|token|secret|api[_ -]?key|bearer|authorization|private[_ -]?key|sk-[\w-]{8,}/i
const address=/(?:https?|ftp|file|javascript|data|mailto):|\/\/|www\.|[\w.-]+@[\w.-]+|[a-z]:[\\/]|(?:^|\s)[/#?][\w./?&=-]+|[\w-]+\.(?:com|cn|net|org|io)(?:\b|\/)|\b(?:\d+\.){3}\d+\b/i
function clean(text,limit=180,plain=false){
  const value=text.replace(/[\u0000-\u001f\u007f\u200b-\u200f\u202a-\u202e\u2066-\u2069]/g,' ').replace(/\s+/g,' ').trim()
  if(sensitive.test(value)||address.test(value)||(plain?/<\/?[a-z][^>]*>/i:/[<>]/).test(value))return ''
  return value.replace(/[\w-]{24,}|\d{7,}/g,'•••').slice(0,limit)
}
function allowed(element,deny=blocked){
  if(!element||element.closest(deny)||!element.getClientRects().length)return false
  if(element.checkVisibility&&!element.checkVisibility({checkOpacity:true,checkVisibilityCSS:true}))return false
  const field=element.closest('.el-form-item,label')
  if(field?.querySelector('input[type="password"],[autocomplete*="password"],[data-sensitive]'))return false
  for(let node=element;node;node=node.parentElement){
    if(sensitive.test([node.id,node.getAttribute('name'),node.getAttribute('aria-label')].join(' ')))return false
    const style=getComputedStyle(node)
    if(style.display==='none'||style.visibility!=='visible'||style.opacity==='0'||style.contentVisibility==='hidden')return false
  }
  return true
}
function label(element,deny=blocked,icon=false){
  if(!allowed(element,deny))return ''
  // 禁止直接取父节点的 textContent，防止嵌套的隐藏控件或子表格值进入引用。
  let text='',visited=0
  function read(node){
    for(const child of node.childNodes){
      if(++visited>100||text.length>500)return
      if(child.nodeType===3)text+=child.textContent
      else if(child.nodeType===1&&allowed(child,deny))read(child)
    }
  }
  read(element)
  if(icon&&!text.trim())return clean(element.getAttribute('aria-label')||element.getAttribute('title')||'')
  return clean(text)
}
function pageTitle(){
  const page=label(document.querySelector('.header-breadcrumb h1'))||'风控平台'
  const current=document.querySelectorAll('.sidebar [aria-current="page"],main [role="tab"][aria-selected="true"],.el-dialog .el-dialog__title')
  const trail=[...new Set([page,...Array.from(current,node=>label(node)).filter(Boolean)])]
  return trail.join(' / ').slice(0,400)
}
function context(title,items){
  const lines=['当前页面 · '+pageTitle(),title]
  const seen=new Set()
  let length=lines.join('\n').length
  for(const item of items){
    const text=label(item)
    if(!text||seen.has(text))continue
    if(length+text.length+1>3000)break
    lines.push(text)
    seen.add(text)
    length+=text.length+1
  }
  return seen.size?lines.join('\n'):lines[0]
}
export function pageContext(){
  const main=document.querySelector('.workspace main')||document.querySelector('main')
  const nodes=main?Array.from(main.querySelectorAll(structural)).slice(0,400):[]
  return context('页面结构',nodes)
}

const maxSelections=24
const snapshotLimit=30000
const fieldSelector=fields+',input,select,textarea'
const quoteSelector=selectable+','+fieldSelector
const buttons='button,[role="button"]'
const graphics='.chart[role="img"],.flow-surface[aria-label]'
const hints='.panel-heading .muted,p.muted,small.muted,.field-hint,.picker-hint,.filter-title,.sample-help,legend,.el-pagination__total,.el-pager li,.workspace-status'
const manualSelector=[quoteSelector,hints,graphics,'[role="switch"]','a'].join(',')
const assets='[data-assistant-assets]'
const assetControls='.dataset-name,'+buttons
const tables='.el-table,.wide-preview'
const surfaces='.panel,.el-empty__image,'+tables
const headings='th,[role="columnheader"]'
const privateInput='input[type="password"],[autocomplete*="password"],[data-sensitive],.el-input--password'
// 数据资产是目录，只有主动选择才读取命中的目录项。样本表只记录位置，绝不读取值或 title。
function tableTarget(node,cell){
  if(!cell.closest(assets))return cell
  const control=node.closest(assetControls)
  if(control)return control
  // 行操作按钮间的空白不能误选成第一个操作。
  if(cell.querySelector(buttons))return null
  return cell.querySelector('.dataset-name')||cell
}
function cellDescription(cell,element){
  if(!allowed(element,assetBlocked))return null
  const header=cell.closest(tables)?.querySelector('thead tr')?.cells[cell.cellIndex]
  const heading=label(header)
  if(cell.closest(assets)){
    const text=label(element,assetBlocked)
    if(text){
      const caption=heading&&(element===cell||heading==='数据字典')?heading+' · '+text:text
      return {element,text,label:caption.slice(0,48)}
    }
  }
  const row=cell.closest('tr')
  const index=row?.sectionRowIndex+1
  const column=Number(cell.getAttribute('aria-colindex'))||cell.cellIndex+1
  if(!index||!Number.isSafeInteger(column)||column<1)return null
  const name=heading||'第 '+column+' 列'
  const text='第 '+index+' 行 · '+name+'（明细已隐藏）'
  return {element,text,label:text}
}
function targetOf(node){
  const cell=node.closest(cells)
  if(cell)return tableTarget(node,cell)
  return node.closest(headings)||node.closest('.el-input-number')||node.closest(fields)||node.closest(manualSelector)
}
function describe(element,manual=false){
  if(!element)return null
  const cell=manual&&element.closest(cells)
  if(cell)return cellDescription(cell,element)
  if(element.matches('.panel-heading,.el-form-item__label,label')&&element.querySelector(structural))return null
  const masked=element.matches(fieldSelector)
  if(masked){
    if(!allowed(element,excluded)||element.querySelector(privateInput)||element.parentElement?.closest(fieldSelector))return null
    const item=element.closest('.el-form-item,label')
    const prompt=item?.querySelector('.el-form-item__label')||element.closest('label')
    const name=prompt&&prompt!==element?label(prompt):''
    const type=element.matches('.el-select,select,.field-trigger')?'下拉选择':'输入框'
    return {element,text:type,masked,label:name?name+' · '+type:type}
  }
  if(manual&&element.matches(graphics+',[role="switch"]')){
    const text=allowed(element)&&clean(element.getAttribute('aria-label')||'')
    return text?{element,text,label:text}:null
  }
  const text=label(element,blocked,manual&&element.matches(buttons))
    .replace(/^.*?\/\s*(数据预览 · 版本 \d+)$/,'$1').replace(/^字段相关性\s*\/.*$/,'字段相关性')
  return text?{element,text,label:text.slice(0,48)}:null
}

// 仅在单击或确认时遍历所选区域。悬停时只读短摘要，表格、编辑器等子树整体跳过。
function regionText(element,limit){
  if(!allowed(element,manualBlocked))return {text:''}
  const parts=[]
  let visited=0,length=0,truncated=false
  function read(node){
    for(const child of node.childNodes){
      if(++visited>limit||length>=limit){truncated=true;return}
      if(child.nodeType===3){
        // 比较表达式中的大于号和小于号不应使整条说明消失。
        const text=clean(child.textContent,limit+1,true)
        if(text){parts.push(text);length+=text.length+1}
      }else if(child.nodeType===1&&allowed(child,manualBlocked))read(child)
    }
  }
  read(element)
  const text=parts.join(' ')
  return {text:text.slice(0,limit),truncated:truncated||text.length>limit}
}

// 控件仅用于补充语义，绝不改变鼠标实际命中的 DOM 边界。
function inspect(element,full=false){
  if(!inspectable(element))return null
  const name=elementName(element)
  const fallback=(text=name)=>({element,text,label:text.slice(0,48)})
  if(element.closest(protectedContent+','+privateInput))return fallback(name+'（内容已隐藏）')
  const cell=element.closest(cells)
  if(cell){
    const table=statisticsOwner(cell)
    if(table&&allowed(cell,assetBlocked)){
      const text=cellText(cell,clean)
      const heading=table.querySelector('thead tr:only-child')?.cells[cell.cellIndex]
      const name=heading&&cellText(heading,clean)
      return fallback(name?name+' · '+text:text||'统计单元格')
    }
    const owner=tableTarget(element,cell)
    const row=cellDescription(cell,owner||cell)
    return row?{...row,element}:fallback('表格单元格（明细已隐藏）')
  }
  const owner=targetOf(element)
  if(element.closest(inputs)){
    const row=describe(owner,true)
    return row?.masked?{...row,element}:fallback('输入控件（内容已隐藏）')
  }
  if(element.closest('iframe,object,embed'))return fallback()
  const flowNode=element.closest('[data-flow-node]')
  if(flowNode){
    const title=flowNode.querySelector('.flow-node-name')
    const text=title&&label(title,privateText)
    return fallback(text?'流程节点 · '+text:'流程节点')
  }
  if(element.closest('.lf-node,.lf-edge'))return fallback()
  if(owner?.matches(graphics+',[role="switch"]')){
    const row=describe(owner,true)
    return row?{...row,element}:fallback()
  }
  if(!element.closest('svg,canvas')){
    const region=regionText(element,full?1600:150)
    const text=region.text.trim()
      .replace(/^.*?\/\s*(数据预览 · 版本 \d+)$/,'$1').replace(/^字段相关性\s*\/.*$/,'字段相关性')
    if(text)return {...fallback(text),truncated:region.truncated}
    if(allowed(element,manualBlocked)){
      const alt=clean(element.getAttribute('aria-label')||element.getAttribute('alt')||'')
      if(alt)return fallback(alt)
    }
  }
  const row=owner&&owner.matches(buttons+',.stat-card,'+headings+',.filter-title')&&describe(owner,true)
  return row?{...row,element}:fallback()
}

// 整页引用不扩展点选范围，跳过所有表格明细与代码编辑器。
function pageCandidates(root){
  const walk=document.createTreeWalker(root,NodeFilter.SHOW_ELEMENT,{
    acceptNode(node){
      if(node.matches(excluded))return NodeFilter.FILTER_REJECT
      return node.matches(quoteSelector)||node.matches(surfaces)?NodeFilter.FILTER_ACCEPT:NodeFilter.FILTER_SKIP
    },
  })
  const rows=[]
  for(let node=walk.nextNode();node;node=walk.nextNode()){
    if(node.matches(surfaces)){
      if(allowed(node))rows.push({element:node,surface:true,text:node.matches(tables)?'表格明细已隐藏':''})
      continue
    }
    // 字段概况按钮嵌在表头内，取整个表头一次，排除横向滚动容器外的列。
    if(node.parentElement?.closest(headings))continue
    const clip=node.matches(headings)&&node.closest(tables)?.getBoundingClientRect()
    if(clip){
      const rect=node.getBoundingClientRect()
      if(rect.right<=clip.left||rect.left>=clip.right)continue
    }
    const row=describe(node)
    if(!row)continue
    if(clip)row.clip=clip
    rows.push(row)
    if(rows.length>=400)break
  }
  return rows
}

export function pageQuotes(){
  const root=document.querySelector('.workspace main')||document.querySelector('main')
  if(!root)return []
  const rows=pageCandidates(root)
  const {content,truncated}=snapshot(rows,root,snapshotLimit,true)
  return [{application:'hscredit',page:{title:pageTitle(),actualData:content},selection:[],truncated:truncated||rows.length>=400}]
}

// 面板按选中瞬间的相对坐标重建，文本和图表分层，不能把所有后代压成一行文字。
function selectionSnapshot(row,limit){
  const root=row.element
  const simple=()=>snapshot([row],root,limit)
  if(root.matches('.decision-tree .tree-viewport svg')&&!root.closest(protectedContent)){
    return snapshot([{element:root,tree:root,chart:true,text:'拟合决策树'}],root,limit,false,true)
  }
  const container=root.childElementCount>1&&!Array.from(root.childNodes).some(n=>n.nodeType===3&&n.textContent.trim())
  if(root.closest(protectedContent+','+cells+','+inputs+','+buttons+',svg,.stat-card')||
    !container&&!root.matches('canvas,.decision-tree .tree-viewport')&&!statisticsOwner(root)&&!root.querySelector('canvas,header,section,article,h1,h2,h3,h4,.panel-heading,.chart,'+tables))return simple()
  const rows=[]
  const frame=root.getBoundingClientRect()
  let visited=0
  function collect(element){
    if(++visited>800||rows.length>=120||!inspectable(element)||element.closest(protectedContent+',[aria-hidden="true"],.is-hidden,.sr-only'))return
    const rect=element.getBoundingClientRect()
    if(rect.bottom<=frame.top||rect.top>=frame.bottom||rect.right<=frame.left||rect.left>=frame.right)return
    if(element.matches('.decision-tree .tree-viewport')){
      const tree=element.querySelector('svg')
      if(tree)rows.push({element,tree,chart:true,text:'拟合决策树'})
      return
    }
    if(element.matches('.chart,canvas')&&element.closest('.chart')){
      const text=clean(element.closest('.chart').getAttribute('aria-label')||'')||'分析图表'
      rows.push({element,text,chart:true})
      return
    }
    if(element===root||element.matches(tables+',table,.matrix-scroll')){
      const stats=statisticsTable(element,clean)
      if(stats){
        const name=clean(element.closest('[data-assistant-stats]')?.getAttribute('aria-label')||'')||'统计表'
        const count=stats.rows.length<stats.total?stats.rows.length+' / '+stats.total:stats.total
        rows.push({element,stats,text:name+' · '+count+' 行 × '+stats.widths.length+' 列'})
        return
      }
    }
    if(element.matches(tables+',table')){
      rows.push({element,surface:true,text:'表格明细已隐藏'})
      return
    }
    if(element.matches(fieldSelector)){
      const field=describe(element,true)
      if(field){
        const format=element.getAttribute('data-assistant-format')
        if(format)field.text=clean(format)||field.text
        rows.push(field)
      }
      return
    }
    if(element.matches('iframe,object,embed,svg,canvas')||element.closest(manualBlocked))return
    if(element.matches('.height-resize-handle,.chart-resize-handle,[role="separator"]')){
      rows.push({element,box:true,text:''})
      return
    }
    const direct=Array.from(element.childNodes).some(child=>child.nodeType===3&&child.textContent.trim())
    if(element!==root&&(element.matches(buttons+','+headings+',.stat-card')||direct&&!element.querySelector('canvas,section,header,'+buttons))){
      const item=inspect(element,true)
      if(item)rows.push(item)
      return
    }
    const style=getComputedStyle(element)
    if(element===root||parseFloat(style.borderTopWidth)||parseFloat(style.borderLeftWidth)||
       style.backgroundColor&&style.backgroundColor!=='rgba(0, 0, 0, 0)'&&style.backgroundColor!=='transparent'){
      rows.push({element,box:true,text:''})
    }
    for(const child of element.children){
      if(visited>=800||rows.length>=120)break
      collect(child)
    }
  }
  collect(root)
  if(!rows.some(item=>item.text))return simple()
  const result=snapshot(rows,root,limit,false,true)
  result.truncated||=visited>=800||rows.length>=120
  return result
}

function selections(items){
  const title=pageTitle()
  const quotes=[]
  let remaining=snapshotLimit
  for(const item of items){
    const row=inspect(item,true)
    if(!row)continue
    const {content,truncated}=selectionSnapshot(row,remaining)
    // 预览标签取完整的面板标题，避免把长字段名或下一项统计截在中间。
    const label=content.tables||content.localTables?content.text.split('\n')[0].split(' / ')[0]:row.label
    const quote={application:'hscredit',page:{title},selection:[{label:label||row.label,element:elementInfo(item),...content}],truncated:!!row.truncated||truncated}
    remaining-=JSON.stringify(quote).length
    if(remaining<0)throw new Error('选中的控件内容过长，请缩小选区。')
    quotes.push(quote)
  }
  return quotes
}

function rectangle(a,b){
  return {left:Math.min(a.x,b.x),top:Math.min(a.y,b.y),right:Math.max(a.x,b.x),bottom:Math.max(a.y,b.y)}
}
// 框选只在拖动开始时收集当前视口中的候选项，不受整页快照的数量上限影响。
function visibleTargets(){
  function inView(node){
    const r=node.getBoundingClientRect()
    return r.width&&r.height&&r.bottom>0&&r.top<window.innerHeight&&r.right>0&&r.left<window.innerWidth
  }
  const walk=document.createTreeWalker(document.body,NodeFilter.SHOW_ELEMENT,{
    acceptNode(node){
      if(node.matches(omitted+',[data-sensitive],.sr-only,.is-hidden'))return NodeFilter.FILTER_REJECT
      if(node.matches('tr,tbody,'+tables)&&!inView(node))return NodeFilter.FILTER_REJECT
      if(node.parentElement?.matches(cells)&&!node.closest(assets))return NodeFilter.FILTER_REJECT
      // 框选仍将同一个按钮、表头或图表算作一项，普通文本和独立图像也可以被圈选。
      if(node.parentElement?.matches(buttons+',.stat-card,'+headings+','+graphics+',svg,.monaco-editor'))return NodeFilter.FILTER_REJECT
      const semantic=node.matches(manualSelector+','+cells+',.dataset-name')
      if(semantic&&targetOf(node)!==node)return NodeFilter.FILTER_SKIP
      if(!semantic&&!node.matches('canvas,svg,img,iframe,.monaco-editor,pre,code')&&
        !Array.from(node.childNodes).some(child=>child.nodeType===3&&child.textContent.trim()))return NodeFilter.FILTER_SKIP
      if(!semantic&&node.closest(cells+','+inputs+','+buttons+',.dataset-name,'+headings))return NodeFilter.FILTER_SKIP
      return inView(node)?NodeFilter.FILTER_ACCEPT:NodeFilter.FILTER_SKIP
    },
  })
  const items=[]
  for(let node=walk.nextNode();node;node=walk.nextNode())items.push(node)
  return items
}
function paint(box,rect){
  box.hidden=!rect
  if(rect)Object.assign(box.style,{left:rect.left+'px',top:rect.top+'px',width:rect.right-rect.left+'px',height:rect.bottom-rect.top+'px'})
}
let cancelPrevious
export function pickContext(){
  return beginPick(false)
}
export async function pickQuotes(signal){
  if(signal?.aborted)return []
  return await beginPick(true,signal)||[]
}
function beginPick(rich,signal){
  cancelPrevious?.()
  return new Promise((resolve,reject)=>{
    const overlay=document.createElement('div'),box=document.createElement('div')
    const marks=document.createElement('div'),tip=document.createElement('div')
    const bar=document.createElement('div'),hint=document.createElement('span'),cancel=document.createElement('button')
    const cleanup=new AbortController(),capture={capture:true,signal:cleanup.signal}
    const previous=document.activeElement
    let start,frame,cursor,scrollFrame,leaf,selected
    const guide=rich?'单击或框选 · ↑ 父级 ↓ 子级 · Enter 引用':'点击或框选要引用的内容'
    overlay.className='assistant-picker'
    box.className='assistant-picker-box'
    marks.className='assistant-picker-marks'
    tip.className='assistant-picker-tip'
    bar.className='assistant-picker-toolbar'
    box.hidden=tip.hidden=true
    hint.setAttribute('role','status')
    hint.textContent=guide
    cancel.type='button'
    cancel.textContent='取消点选'
    cancel.setAttribute('aria-label','取消点选')
    bar.append(hint,cancel)
    overlay.append(marks,box,tip,bar)
    document.body.append(overlay)
    function finish(result=null,error){
      cleanup.abort()
      if(frame)cancelAnimationFrame(frame)
      if(scrollFrame)cancelAnimationFrame(scrollFrame)
      overlay.remove()
      cancelPrevious=null
      previous?.focus({preventScroll:true})
      if(error)reject(error)
      else resolve(result)
    }
    const abort=()=>finish()
    cancelPrevious=abort
    signal?.addEventListener('abort',abort,{signal:cleanup.signal})
    cancel.addEventListener('click',abort)
    cancel.focus({preventScroll:true})
    window.addEventListener('keydown',event=>{
      if(event.key==='Enter'&&event.target===cancel&&!selected)return
      event.preventDefault()
      event.stopImmediatePropagation()
      if(event.key==='Escape')abort()
      else if(rich&&!start&&cursor){
        if(event.key==='ArrowUp'||event.key==='ArrowDown')changeLevel(event.key==='ArrowUp'?1:-1)
        else if(event.key==='Enter'&&selected&&!event.repeat)confirm([selected],false)
      }
    },capture)
    for(const name of ['blur','hashchange','pagehide'])window.addEventListener(name,abort,{signal:cleanup.signal})
    overlay.addEventListener('pointercancel',abort)
    function hit(x,y){
      return document.elementsFromPoint(x,y).find(node=>!overlay.contains(node))
    }
    function point(x,y){
      const raw=hit(x,y)
      if(rich){
        if(raw!==leaf||!selected?.contains(raw)){
          leaf=raw
          selected=raw
        }
        return inspect(selected)
      }
      const node=raw?.closest('svg')?.parentElement||raw
      if(!node)return null
      if(node.closest(blocked))return null
      const target=node.closest(selectable)
      const text=label(target)
      return text?{element:target,label:text}:null
    }
    function range(bounds){
      const nodes=[]
      if(!start.items)start.items=rich?visibleTargets():document.querySelectorAll(selectable)
      for(const element of start.items){
        const r=element.getBoundingClientRect()
        if(!r.width||!r.height||r.left<bounds.left||r.right>bounds.right||r.top<bounds.top||r.bottom>bounds.bottom)continue
        if(!element.contains(hit((r.left+r.right)/2,(r.top+r.bottom)/2)))continue
        if(rich){
          if(element.matches(buttons)&&!describe(element,true))continue
          if(!inspect(element))continue
        }else if(!label(element))continue
        nodes.push(element)
        if(nodes.length>=(rich?maxSelections+1:120))break
      }
      return nodes
    }
    function tooltip(text,x,y,element){
      tip.hidden=false
      tip.textContent=text
      tip.setAttribute('data-element',element?inspectCaption(element,element.getBoundingClientRect()):'')
      tip.style.left=Math.max(4,Math.min(x+13,window.innerWidth-tip.offsetWidth-6))+'px'
      tip.style.top=Math.max(4,y+tip.offsetHeight+24<window.innerHeight?y+16:y-tip.offsetHeight-16)+'px'
    }
    function changeLevel(step){
      if(!leaf||!cursor||start)return
      const chain=inspectChain(leaf)
      selected=chain[chain.indexOf(selected)+step]||selected
      highlight(cursor)
    }
    function draw(){
      frame=0
      if(!start?.area)return
      const chosen=range(start.area)
      marks.replaceChildren(...chosen.slice(0,maxSelections).map(node=>{
        const mark=document.createElement('i')
        paint(mark,node.getBoundingClientRect())
        return mark
      }))
      const count=chosen.length
      const note=count>maxSelections?'超过 '+maxSelections+' 个控件，请缩小选区':'已框选 '+count+' 个控件 · 松开鼠标引用'
      tooltip(note,start.end.x,start.end.y)
    }
    overlay.addEventListener('pointerdown',event=>{
      if(event.target===cancel||event.button!==0||event.isPrimary===false)return
      event.preventDefault()
      start={x:event.clientX,y:event.clientY,id:event.pointerId}
      overlay.setPointerCapture(event.pointerId)
    })
    const dragged=(x,y)=>start&&Math.hypot(x-start.x,y-start.y)>=5
    function highlight({x,y}){
      const drag=dragged(x,y)
      const item=drag?null:point(x,y)
      const rect=drag?rectangle(start,{x,y}):item?.element.getBoundingClientRect()
      box.className='assistant-picker-box'+(drag?' is-range':'')
      paint(box,rect)
      if(drag){
        if(!rich)return
        start.area=rect
        start.end={x,y}
        if(!frame)frame=requestAnimationFrame(draw)
      }else{
        if(start?.area){start.area=null;marks.replaceChildren()}
        tooltip(item?.label||'请指向页面内的可见元素',x,y,rich&&item?.element)
      }
    }
    overlay.addEventListener('pointermove',event=>{
      if(event.isPrimary===false||start&&start.id!==event.pointerId)return
      if(event.target===cancel){cursor=leaf=selected=null;box.hidden=tip.hidden=true;return}
      cursor={x:event.clientX,y:event.clientY}
      highlight(cursor)
    })
    // 遮罩挡住了内层滚动区。仅转动指针下方能继续滚动的容器，不向业务控件派发事件。
    overlay.addEventListener('wheel',event=>{
      if(event.ctrlKey||event.target===cancel)return
      if(rich&&event.altKey&&event.deltaY){
        event.preventDefault()
        changeLevel(event.deltaY<0?1:-1)
        return
      }
      const unit=event.deltaMode===1?16:event.deltaMode===2?window.innerHeight:1
      const sideways=event.shiftKey&&!event.deltaX
      const dx=unit*(sideways?event.deltaY:event.deltaX),dy=sideways?0:unit*event.deltaY
      cursor={x:event.clientX,y:event.clientY}
      for(let node=hit(cursor.x,cursor.y);node&&node!==document.body;node=node.parentElement){
        const style=getComputedStyle(node)
        const left=/auto|scroll/.test(style.overflowX)?dx:0,top=/auto|scroll/.test(style.overflowY)?dy:0
        const canX=left<0?node.scrollLeft>0:left>0&&node.scrollLeft+node.clientWidth<node.scrollWidth
        const canY=top<0?node.scrollTop>0:top>0&&node.scrollTop+node.clientHeight<node.scrollHeight
        if(!canX&&!canY)continue
        event.preventDefault()
        node.scrollBy(left,top)
        break
      }
    },{passive:false})
    window.addEventListener('scroll',()=>{
      if(start)start.items=null
      if(!cursor||scrollFrame)return
      // 宽表在下一帧替换虚拟列，挂载完成后再重新命中。
      scrollFrame=requestAnimationFrame(()=>{
        scrollFrame=requestAnimationFrame(()=>{scrollFrame=0;if(cursor)highlight(cursor)})
      })
    },capture)
    function confirm(items,drag){
      if(items.length&&(!rich||items.length<=maxSelections)){
        try{
          if(!rich)return finish(context(drag?'框选内容':'点选内容',items))
          const quotes=selections(items)
          if(quotes.length)return finish(quotes)
        }
        catch(error){return finish(null,error)}
      }
      paint(box,null)
      if(rich)marks.replaceChildren()
      tooltip(items.length>maxSelections?'超过 '+maxSelections+' 个控件，请缩小选区':'请点击可见元素，或拖框完整圈住它们',cursor.x,cursor.y)
    }
    overlay.addEventListener('pointerup',event=>{
      if(!start||start.id!==event.pointerId)return
      event.preventDefault()
      const x=event.clientX,y=event.clientY,drag=dragged(x,y)
      const items=drag?range(rectangle(start,{x,y})):[point(x,y)?.element].filter(Boolean)
      start=null
      cursor={x,y}
      confirm(items,drag)
    })
  })
}
