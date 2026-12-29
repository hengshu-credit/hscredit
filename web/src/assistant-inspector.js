// 命中元素与引用内容分别判断。即使内容需要脱敏，也可定位它在页面中的位置。
export const omitted='.assistant-host,.assistant-drawer,.assistant-workbench,.assistant-picker,[hidden],script,style,noscript,template,head'

export function inspectable(node){
  if(!node||node.closest(omitted)||!node.getClientRects().length)return false
  if(node.checkVisibility&&!node.checkVisibility({checkOpacity:true,checkVisibilityCSS:true}))return false
  const {width,height}=node.getBoundingClientRect()
  return width>0&&height>0
}

function tagName(node){
  return /^[a-z][a-z0-9-]{0,30}$/i.test(node.localName)?node.localName:'element'
}

// 不复制业务 ID、属性、原始 HTML 或链接。用有限长度的结构路径区分同名元素。
export function elementInfo(node){
  const path=[]
  for(let item=node;item&&path.length<12;item=item.parentElement){
    let index=1
    for(let prev=item.previousElementSibling;prev;prev=prev.previousElementSibling){
      if(prev.localName===item.localName)index++
    }
    path.unshift(tagName(item)+':nth-of-type('+index+')')
    if(item===document.body)break
  }
  return {tag:tagName(node),path:path.join(' > ')}
}

// 类名只用于本地悬停提示，不作为上下文发送。
export function inspectCaption(node,rect){
  const classes=Array.from(node.classList||[]).filter(name=>/^[a-z][a-z_-]{1,30}$/i.test(name)).slice(0,2)
  const name=[tagName(node),...classes].join('.')
  return name+'  ·  '+Math.round(rect.width)+' × '+Math.round(rect.height)
}

export function elementName(node){
  if(node.closest('.lf-node'))return '流程节点'
  if(node.closest('.lf-edge'))return '流程连线'
  if(node.closest('svg'))return '图标或矢量图形'
  if(node.closest('canvas'))return '画布'
  if(node.closest('iframe,object,embed'))return '嵌入内容'
  if(node.closest('.monaco-editor,pre,code,.code-editor'))return '代码区域'
  if(node.closest('img,picture'))return '图片'
  if(node.closest('a'))return '链接'
  if(node.matches('button,[role="button"]'))return '按钮'
  if(node.matches('table,tbody,thead,.el-table,.wide-preview'))return '表格'
  if(node.matches('tr,[role="row"]'))return '表格行'
  if(node.matches('[role="dialog"],dialog'))return '对话框'
  return '页面元素 · '+tagName(node)
}

// 沿鼠标下的真实节点链往返，跳过 display:contents 等无边界的祖先。
export function inspectChain(leaf){
  const chain=[]
  for(let node=leaf;node;node=node.parentElement){
    if(inspectable(node))chain.push(node)
    if(node===document.body)break
  }
  return chain
}
