import {snapshot} from './assistant-snapshot.js'

// 只读取可见的界面标题及控件文案。表单仅允许重建外框，禁止采集选中项、输入值或占位符。
const excluded=[
  '.assistant-host','.assistant-drawer','.assistant-workbench','.assistant-picker','.page-footer',
  '[hidden]','[inert]','[aria-hidden="true"]','[data-sensitive]','[contenteditable]','.sr-only','.is-hidden',
  'script','style','noscript','template','iframe','object','embed','svg','canvas','pre','code','.monaco-editor',
  '.selected-names','.el-popper','.el-alert','.el-message','input[type="password"]','input[type="hidden"]','input[type="file"]',
  'tbody','td','[role="cell"]','[role="gridcell"]','.el-table__body-wrapper','.report-paper','.service-item',
].join(',')
const fields='.el-select,.el-input,.el-textarea,.el-input-number,.field-trigger'
const blocked=[excluded,fields,'input','select','textarea','option','[role="textbox"]','[role="combobox"]'].join(',')
const structural='h1,h2,h3,h4,h5,h6,[role="heading"],.el-dialog__title,.el-form-item__label,summary,th,[role="columnheader"],[role="tab"],button,[role="button"],.stat-card'
const selectable=structural+',label,.form-help,.chart-title,.panel-heading,.el-empty__description'
const sensitive=/密码|口令|令牌|密钥|秘钥|凭据|验证码|身份证|银行卡|手机号|电子邮箱|password|passwd|credential|cookie|token|secret|api[_ -]?key|bearer|authorization|private[_ -]?key|sk-[\w-]{8,}/i
const address=/(?:https?|ftp|file|javascript|data|mailto):|\/\/|www\.|[\w.-]+@[\w.-]+|[a-z]:[\\/]|(?:^|\s)[/#?][\w./?&=-]+|[\w-]+\.(?:com|cn|net|org|io)(?:\b|\/)|\b(?:\d+\.){3}\d+\b/i
function clean(text){
  const value=text.replace(/[\u0000-\u001f\u007f\u200b-\u200f\u202a-\u202e\u2066-\u2069]/g,' ').replace(/\s+/g,' ').trim()
  if(sensitive.test(value)||address.test(value)||/[<>]/.test(value))return ''
  return value.replace(/[\w-]{24,}|\d{7,}/g,'•••').slice(0,180)
}
function allowed(element,masked=false){
  if(!element||element.closest(masked?excluded:blocked)||!element.getClientRects().length)return false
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
function label(element){
  if(!allowed(element))return ''
  // 禁止直接取父节点的 textContent，防止嵌套的隐藏控件或子表格值进入引用。
  let text='',visited=0
  function read(node){
    for(const child of node.childNodes){
      if(++visited>100||text.length>500)return
      if(child.nodeType===3)text+=child.textContent
      else if(child.nodeType===1&&allowed(child))read(child)
    }
  }
  read(element)
  return clean(text)
}
function pageTitle(){
  const page=label(document.querySelector('.header-breadcrumb h1'))||'风控平台'
  const current=document.querySelectorAll('.sidebar [aria-current="page"],main [role="tab"][aria-selected="true"],.el-dialog .el-dialog__title')
  const trail=[...new Set([page,...Array.from(current,label).filter(Boolean)])]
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
const tables='.el-table,.wide-preview'
const surfaces='.panel,.el-empty__image,'+tables
const headings='th,[role="columnheader"]'
const privateInput='input[type="password"],[autocomplete*="password"],[data-sensitive],.el-input--password'
function describe(element){
  if(!element)return null
  if(element.matches('.panel-heading,.el-form-item__label,label')&&element.querySelector(structural))return null
  const masked=element.matches(fieldSelector)
  if(masked){
    if(!allowed(element,true)||element.querySelector(privateInput)||element.parentElement?.closest(fieldSelector))return null
    const item=element.closest('.el-form-item,label')
    const prompt=item?.querySelector('.el-form-item__label')||element.closest('label')
    const name=prompt&&prompt!==element?label(prompt):''
    const type=element.matches('.el-select,select,.field-trigger')?'下拉选择':'输入框'
    return {element,text:type,masked,label:name?name+' · '+type:type}
  }
  const text=label(element).replace(/^.*?\/\s*(数据预览 · 版本 \d+)$/,'$1').replace(/^字段相关性\s*\/.*$/,'字段相关性')
  return text?{element,text,label:text.slice(0,48)}:null
}

// 大表格和代码编辑器直接跳过整个子树，避免逐行测量布局。
function candidates(root,page=false){
  const walk=document.createTreeWalker(root,NodeFilter.SHOW_ELEMENT,{
    acceptNode(node){
      if(node.matches(excluded))return NodeFilter.FILTER_REJECT
      return node.matches(quoteSelector)||page&&node.matches(surfaces)?NodeFilter.FILTER_ACCEPT:NodeFilter.FILTER_SKIP
    },
  })
  const rows=[]
  for(let node=walk.nextNode();node;node=walk.nextNode()){
    if(page&&node.matches(surfaces)){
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
    if(page&&clip)row.clip=clip
    rows.push(row)
    if(rows.length>=400)break
  }
  return rows
}

export function pageQuotes(){
  const root=document.querySelector('.workspace main')||document.querySelector('main')
  if(!root)return []
  const rows=candidates(root,true)
  const {content,truncated}=snapshot(rows,root,snapshotLimit,true)
  return [{application:'hscredit',page:{title:pageTitle(),actualData:content},selection:[],truncated:truncated||rows.length>=400}]
}

function selections(items){
  const title=pageTitle()
  const quotes=[]
  let remaining=snapshotLimit
  for(const item of items){
    const row=describe(item)
    if(!row)continue
    const {content}=snapshot([row],item,remaining)
    const quote={application:'hscredit',page:{title},selection:[{label:row.label,...content}],truncated:false}
    remaining-=JSON.stringify(quote).length
    if(remaining<0)throw new Error('选中的控件内容过长，请缩小选区。')
    quotes.push(quote)
  }
  return quotes
}

function rectangle(a,b){
  return {left:Math.min(a.x,b.x),top:Math.min(a.y,b.y),right:Math.max(a.x,b.x),bottom:Math.max(a.y,b.y)}
}
function paint(box,rect){
  box.hidden=!rect
  if(rect)Object.assign(box.style,{left:rect.left+'px',top:rect.top+'px',width:rect.right-rect.left+'px',height:rect.bottom-rect.top+'px'})
}
let cancelPrevious
export function pickContext(){
  return beginPick(false)
}
export async function pickQuotes(){
  return await beginPick(true)||[]
}
function beginPick(rich){
  cancelPrevious?.()
  return new Promise((resolve,reject)=>{
    const overlay=document.createElement('div'),box=document.createElement('div')
    const marks=document.createElement('div'),tip=document.createElement('div')
    const bar=document.createElement('div'),hint=document.createElement('span'),cancel=document.createElement('button')
    const cleanup=new AbortController(),capture={capture:true,signal:cleanup.signal}
    const previous=document.activeElement
    let start,frame
    const guide='点击或框选要引用的控件'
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
      overlay.remove()
      cancelPrevious=null
      previous?.focus({preventScroll:true})
      if(error)reject(error)
      else resolve(result)
    }
    const abort=()=>finish()
    cancelPrevious=abort
    cancel.addEventListener('click',abort)
    cancel.focus({preventScroll:true})
    window.addEventListener('keydown',event=>{
      if(event.key==='Enter'&&event.target===cancel)return
      event.preventDefault()
      event.stopImmediatePropagation()
      if(event.key==='Escape')abort()
    },capture)
    for(const name of ['blur','hashchange','pagehide'])window.addEventListener(name,abort,{signal:cleanup.signal})
    overlay.addEventListener('pointercancel',abort)
    function hit(x,y){
      return document.elementsFromPoint(x,y).find(node=>!overlay.contains(node))
    }
    function point(x,y){
      const raw=hit(x,y)
      const node=raw?.closest('svg')?.parentElement||raw
      if(!node)return null
      if(rich){
        const target=node.closest(headings)||node.closest(fields)||node.closest(quoteSelector)
        return describe(target)?.element
      }
      if(node.closest(blocked))return null
      const target=node.closest(selectable)
      return label(target)?target:null
    }
    function range(bounds){
      const nodes=[]
      if(!start.items)start.items=rich?candidates(document.body).map(row=>row.element):document.querySelectorAll(selectable)
      for(const element of start.items){
        const r=element.getBoundingClientRect()
        if(!r.width||!r.height||r.left<bounds.left||r.right>bounds.right||r.top<bounds.top||r.bottom>bounds.bottom)continue
        if(element.contains(hit((r.left+r.right)/2,(r.top+r.bottom)/2))&&(rich||label(element)))nodes.push(element)
        if(nodes.length>=120)break
      }
      return nodes
    }
    function tooltip(text,x,y){
      tip.hidden=false
      tip.textContent=text
      tip.style.left=Math.max(4,Math.min(x+13,window.innerWidth-tip.offsetWidth-6))+'px'
      tip.style.top=Math.max(4,y+tip.offsetHeight+24<window.innerHeight?y+16:y-tip.offsetHeight-16)+'px'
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
    overlay.addEventListener('pointermove',event=>{
      if(event.isPrimary===false||start&&start.id!==event.pointerId)return
      if(event.target===cancel){box.hidden=tip.hidden=true;return}
      const x=event.clientX,y=event.clientY,drag=dragged(x,y)
      const item=drag?null:point(x,y)
      const rect=drag?rectangle(start,{x,y}):item?.getBoundingClientRect()
      box.className='assistant-picker-box'+(drag?' is-range':'')
      paint(box,rect)
      if(drag){
        if(!rich)return
        start.area=rect
        start.end={x,y}
        if(!frame)frame=requestAnimationFrame(draw)
      }else{
        if(start?.area){start.area=null;marks.replaceChildren()}
        tooltip((rich?describe(item)?.label:label(item))||'此处无法引用，请选择标题或控件',x,y)
      }
    })
    overlay.addEventListener('pointerup',event=>{
      if(!start||start.id!==event.pointerId)return
      event.preventDefault()
      const x=event.clientX,y=event.clientY,drag=dragged(x,y)
      const items=drag?range(rectangle(start,{x,y})):[point(x,y)].filter(Boolean)
      start=null
      if(items.length&&(!rich||items.length<=maxSelections)){
        try{return finish(rich?selections(items):context(drag?'框选内容':'点选内容',items))}
        catch(error){return finish(null,error)}
      }
      paint(box,null)
      if(rich)marks.replaceChildren()
      tooltip(items.length?'超过 '+maxSelections+' 个控件，请缩小选区':'请选择可见标题、按钮或完整框住控件',x,y)
    })
  })
}
