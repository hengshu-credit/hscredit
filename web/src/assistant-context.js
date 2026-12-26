// 只取呈现给用户的界面文字，不读取 URL、HTML、表单值、数据行和图表底层数据。
const blocked=[
  '.assistant-host','.assistant-drawer','.assistant-workbench','.assistant-picker','.page-footer',
  '[hidden]','[inert]','[aria-hidden="true"]','[data-sensitive]','[contenteditable]','.sr-only','.is-hidden',
  'script','style','noscript','template','iframe','object','embed','svg','canvas','pre','code','.monaco-editor',
  'input','select','textarea','option','[role="textbox"]','[role="combobox"]','.el-input','.el-select',
  '.el-textarea','.el-input-number','.field-trigger','.selected-names','.el-popper','.el-alert','.el-message',
  'tbody','td','[role="cell"]','[role="gridcell"]','.el-table__body-wrapper','.report-paper','.service-item',
].join(',')
const structural='h1,h2,h3,h4,h5,h6,[role="heading"],.el-dialog__title,.el-form-item__label,summary,th,[role="columnheader"],[role="tab"],button,[role="button"],.stat-card'
const selectable=structural+',label,.form-help,.chart-title,.panel-heading,.el-empty__description'
const sensitive=/密码|口令|令牌|密钥|秘钥|凭据|验证码|身份证|银行卡|手机号|电子邮箱|password|passwd|credential|cookie|token|secret|api[_ -]?key|bearer|authorization|private[_ -]?key|sk-[\w-]{8,}/i
const address=/(?:https?|ftp|file|javascript|data|mailto):|\/\/|www\.|[\w.-]+@[\w.-]+|[a-z]:\\|(?:^|\s)[/#?][\w./?&=-]+|[\w-]+\.(?:com|cn|net|org|io)(?:\b|\/)|\b(?:\d+\.){3}\d+\b/i
function clean(text){
  const value=text.replace(/[\u0000-\u001f\u007f\u200b-\u200f\u202a-\u202e\u2066-\u2069]/g,' ').replace(/\s+/g,' ').trim()
  if(sensitive.test(value)||address.test(value)||/[<>]/.test(value))return ''
  return value.replace(/[\w-]{24,}|\d{7,}/g,'•••').slice(0,180)
}
function allowed(element){
  if(!element||element.closest(blocked)||!element.getClientRects().length)return false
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
function locationText(){
  const page=label(document.querySelector('.header-breadcrumb h1'))||'风控平台'
  const current=document.querySelectorAll('.sidebar [aria-current="page"],main [role="tab"][aria-selected="true"],.el-dialog .el-dialog__title')
  const trail=[...new Set([page,...Array.from(current,label).filter(Boolean)])]
  return '当前页面 · '+trail.join(' / ').slice(0,400)
}
function context(title,items){
  const lines=[locationText(),title]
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

function rectangle(a,b){
  return {left:Math.min(a.x,b.x),top:Math.min(a.y,b.y),right:Math.max(a.x,b.x),bottom:Math.max(a.y,b.y)}
}
function paint(box,rect){
  box.hidden=!rect
  if(rect)Object.assign(box.style,{left:rect.left+'px',top:rect.top+'px',width:rect.right-rect.left+'px',height:rect.bottom-rect.top+'px'})
}
let cancelPrevious
export function pickContext(){
  cancelPrevious?.()
  return new Promise(resolve=>{
    const overlay=document.createElement('div'),box=document.createElement('div')
    const bar=document.createElement('div'),hint=document.createElement('span'),cancel=document.createElement('button')
    const cleanup=new AbortController(),capture={capture:true,signal:cleanup.signal}
    const previous=document.activeElement
    let start
    const guide='单击控件或拖框选择 · Esc 取消'
    overlay.className='assistant-picker'
    Object.assign(overlay.style,{position:'fixed',inset:'0',zIndex:'2147483647',cursor:'crosshair',touchAction:'none',userSelect:'none',background:'color-mix(in srgb, var(--mask) 15%, transparent)'})
    Object.assign(box.style,{position:'fixed',pointerEvents:'none',outline:'2px solid var(--accent-text)',background:'color-mix(in srgb, var(--accent) 14%, transparent)'})
    Object.assign(bar.style,{position:'fixed',left:'50%',bottom:'16px',transform:'translateX(-50%)',display:'flex',alignItems:'center',gap:'12px',padding:'8px 12px',background:'var(--surface)',color:'var(--text)',border:'1px solid var(--border)',boxShadow:'0 4px 20px var(--shadow)',width:'max-content',maxWidth:'95vw',pointerEvents:'none'})
    Object.assign(cancel.style,{background:'var(--brand)',color:'var(--on-brand)',border:'0',padding:'4px 10px',whiteSpace:'nowrap',pointerEvents:'auto'})
    box.hidden=true
    hint.setAttribute('role','status')
    hint.textContent=guide
    cancel.type='button'
    cancel.textContent='取消点选'
    bar.append(hint,cancel)
    overlay.append(box,bar)
    document.body.append(overlay)
    function finish(result=null){
      cleanup.abort()
      overlay.remove()
      cancelPrevious=null
      previous?.focus({preventScroll:true})
      resolve(result)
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
      if(!node||node.closest(blocked))return null
      const target=node.closest(selectable)
      return label(target)?target:null
    }
    function range(bounds){
      const nodes=[]
      for(const element of document.querySelectorAll(selectable)){
        const r=element.getBoundingClientRect()
        if(!r.width||!r.height||r.left<bounds.left||r.right>bounds.right||r.top<bounds.top||r.bottom>bounds.bottom)continue
        if(element.contains(hit((r.left+r.right)/2,(r.top+r.bottom)/2))&&label(element))nodes.push(element)
        if(nodes.length>=120)break
      }
      return nodes
    }
    overlay.addEventListener('pointerdown',event=>{
      if(event.target===cancel||event.button!==0||event.isPrimary===false)return
      event.preventDefault()
      start={x:event.clientX,y:event.clientY,id:event.pointerId}
      overlay.setPointerCapture(event.pointerId)
    })
    const dragged=(x,y)=>start&&Math.hypot(x-start.x,y-start.y)>=5
    overlay.addEventListener('pointermove',event=>{
      if(event.target===cancel||event.isPrimary===false)return
      const x=event.clientX,y=event.clientY,drag=dragged(x,y)
      const rect=drag?rectangle(start,{x,y}):point(x,y)?.getBoundingClientRect()
      paint(box,rect)
      hint.textContent=drag?'松开引用框内的控件 · Esc 取消':rect?guide:'此处无法引用，请选择标题或控件'
    })
    overlay.addEventListener('pointerup',event=>{
      if(!start||start.id!==event.pointerId)return
      event.preventDefault()
      const x=event.clientX,y=event.clientY,drag=dragged(x,y)
      const items=drag?range(rectangle(start,{x,y})):[point(x,y)].filter(Boolean)
      start=null
      if(items.length)return finish(context(drag?'框选内容':'点选内容',items))
      paint(box,null)
      hint.textContent='请选择可见标题、按钮或完整框住控件'
    })
  })
}
