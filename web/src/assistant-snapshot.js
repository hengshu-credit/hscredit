import {saveVisuals} from './assistant-visuals.js'

// 从已校验的控件和标签重建静态版面。绝不克隆 DOM，尤其不复制原属性、事件代码和表单值。
const appearance=[
  'font-family','font-size','font-weight','line-height','text-align','color','background-color',
  'border','border-radius','box-shadow','padding','gap','justify-content',
]
const base='*{box-sizing:border-box;margin:0}body{padding:0}.item{display:flex;align-items:center;overflow:hidden;white-space:nowrap}'
const cardStyle='.item.stat-card{display:block}.stat-card .count{display:block;margin-top:8px;font-weight:600;font-size:clamp(20px,2.1vw,30px)}.stat-card .unit{font-weight:400;font-size:12px;margin-left:8px}'
const tableStyle='.item.table-mask{padding-top:34px;justify-content:center;opacity:.65;background-image:repeating-linear-gradient(transparent 0 34px,currentColor 35px,transparent 35px 36px)}.table-mask span{padding:5px 12px;background-color:inherit}'
const fieldStyle='.item .el-select__wrapper,.item .el-input__wrapper{display:flex;align-items:center;width:100%;height:100%;color:inherit;background-color:inherit}'
const escape=value=>value.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const px=value=>Math.round(value)+'px'

function styleOf(element){
  const style=getComputedStyle(element)
  const rules=[]
  const properties=style.border?appearance:[...appearance,'border-top','border-left','border-right','border-bottom']
  for(const property of properties){
    const value=style.getPropertyValue(property)
    if(!value||value.length>180||/[{};<>@\\/]|url\s*\(|expression\s*\(/i.test(value))continue
    if(value==='none'||value==='normal'||value==='0px none'||value.startsWith('0px none '))continue
    rules.push(property+':'+value)
  }
  return rules.join(';')
}

function presentation(row){
  const {element,masked,surface}=row
  if(row.chart)return {tag:'div',name:'chart-preview'}
  if(row.box)return {tag:'div',name:'region-box'}
  if(surface)return {tag:'div',name:row.text?'table-mask':element.matches('.panel')?'panel':'illustration'}
  if(masked){
    const select=element.matches('.el-select,select,.field-trigger')
    const name=select?'el-select':'el-input'
    return {tag:'div',name,action:select?'选择':'输入',styleNode:element.querySelector('.'+name+'__wrapper')||element}
  }
  const tag=element.localName
  if(element.matches('button,[role="button"]'))return {tag:'button',action:'点击'}
  if(element.matches('[role="tab"]'))return {tag:'button',action:'切换页签'}
  if(element.matches('th,[role="columnheader"]'))return {tag:'div',name:'column-header'}
  if(element.matches('.stat-card'))return {tag:'div',name:'stat-card'}
  return {tag:/^h[1-6]$/.test(tag)?tag:'div'}
}

// 只保存已经绘制的分析图层。画布像素留在本机，不把图片、图表选项或原始样本写进消息。
function chartPixels(element,rect){
  const layers=element.matches('canvas')?[element]:element.querySelectorAll('canvas')
  if(!layers.length||!rect.width||!rect.height)return
  const scale=Math.min(1,4096/Math.max(rect.width,rect.height),Math.sqrt(4000000/(rect.width*rect.height)))
  const canvas=document.createElement('canvas')
  canvas.width=Math.max(1,Math.round(rect.width*scale))
  canvas.height=Math.max(1,Math.round(rect.height*scale))
  try{
    const ctx=canvas.getContext('2d')
    ctx.scale(canvas.width/rect.width,canvas.height/rect.height)
    let drawn=false
    for(const layer of layers){
      const r=layer.getBoundingClientRect()
      if(!r.width||!r.height||!layer.width||!layer.height||layer.closest('[data-sensitive]'))continue
      if(layer.checkVisibility&&!layer.checkVisibility({checkOpacity:true,checkVisibilityCSS:true}))continue
      ctx.drawImage(layer,r.left-rect.left,r.top-rect.top,r.width,r.height)
      drawn=true
    }
    if(drawn)return canvas.toDataURL('image/png')
  }catch{ /* 跨源或不可读取的画布保留原位置和图表名称。 */ }
}

function bodyOf(name,text){
  if(name==='table-mask')return '<span>'+escape(text)+'</span>'
  if(name?.startsWith('el-'))return '<span class="'+name+'__wrapper">'+escape(text)+'</span>'
  if(name==='stat-card'){
    const parts=text.match(/^(.+?)([\d,.]+)([^\d]*)$/)
    if(parts)return escape(parts[1])+'<span class="count">'+escape(parts[2])+'<span class="unit">'+escape(parts[3])+'</span></span>'
  }
  if(name==='illustration')return '◇'
  return escape(text)
}

// 将计算样式相同的元素合并为一个样式类。整页仅保存标题和控件在内容区的原始位置。
export function snapshot(rows,root,limit,page=false,region=false){
  const frame=root.getBoundingClientRect()
  const width=Math.max(1,Math.round(frame.width)),height=Math.max(1,Math.round(frame.height))
  const styles=new Map(),parts=[],words=[],actions=[]
  let css=base
  // 单项预览中的图标名称、脱敏说明可能长于原控件，允许换行并撑高。
  const positioned=page||region
  const visuals={}
  if(!positioned)css+='\n.item{white-space:normal;overflow-wrap:anywhere;min-width:fit-content}'
  const bg=getComputedStyle(document.documentElement).getPropertyValue('--page').trim()
  if(/^#[a-f0-9]{3,8}$/i.test(bg))css+='\nbody{background:'+bg+'}'
  if(positioned){
    css+='\nmain{position:relative;overflow:hidden;width:'+width+'px;height:'+height+'px;'+(region?'':styleOf(root))+'}'
    if(region)css+='\n.chart-preview{justify-content:center}.item.region-text{overflow:visible}'
  }
  if(rows.some(row=>row.masked))css+='\n'+fieldStyle
  if(rows.some(row=>row.element.matches('.stat-card')))css+='\n'+cardStyle
  if(rows.some(row=>row.surface&&row.text))css+='\n'+tableStyle+'\n.item.column-header{padding-inline:9px}'
  if(rows.some(row=>row.element.matches('.el-empty__image')))css+='\n.item.illustration{justify-content:center;opacity:.18;font-size:108px}'
  let used=css.length
  for(const row of rows){
    const {element,text}=row
    const {tag,name,action,styleNode}=presentation(row)
    const rect=element.getBoundingClientRect()
    const left=row.clip?Math.max(row.clip.left,rect.left):rect.left
    const right=row.clip?Math.min(row.clip.right,rect.right):rect.right
    const style=styleOf(styleNode||element)
    const key=styles.get(style)||'s'+styles.size
    const id='p'+parts.length
    // 沙箱字体与业务页可能相差几像素。原本单行的标签不重新折行，多行说明才允许换行。
    const plain=region&&text&&!row.masked&&!row.surface&&!row.chart&&!action
    const lineHeight=plain&&parseFloat(getComputedStyle(element).lineHeight)
    const wrap=lineHeight&&rect.height>lineHeight*1.5
    const geometry=(positioned?'position:absolute;left:'+px(left-frame.left)+';top:'+px(rect.top-frame.top)+';':'')+
      'width:'+px(plain?Math.ceil(right-left):right-left)+';'+(positioned?'height:':'min-height:')+px(rect.height)+
      (wrap?';white-space:normal;overflow-wrap:anywhere':'')
    const rules=(styles.has(style)?'':'\n.'+key+'{'+style+'}')+'\n.'+id+'{'+geometry+'}'
    const description=action?'// '+id+' · '+action+' · '+text:''
    const body=bodyOf(name,text)
    const html='<'+tag+' class="item '+key+' '+id+(name?' '+name:'')+(plain?' region-text':'')+'">'+body+'</'+tag+'>'
    used+=rules.length+html.length+description.length+text.length+20
    if(used>limit&&parts.length)break
    if(row.chart){
      const pixels=chartPixels(element,rect)
      if(pixels)visuals[id]=pixels
    }
    styles.set(style,key)
    css+=rules
    parts.push(html)
    if(text)words.push(text)
    if(description)actions.push(description)
  }
  const html=positioned?'<main>\n'+parts.join('\n')+'\n</main>':parts[0]
  const javascript=actions.length?'// 交互摘要（不含事件源码和运行数据）\n'+actions.join('\n'):'// 未采集交互事件'
  const content={width,height,html,css,javascript,text:words.join('\n')}
  if(region)content.layout='region'
  if(Object.keys(visuals).length)content.visualKey=saveVisuals(visuals)
  return {content,truncated:parts.length<rows.length}
}
