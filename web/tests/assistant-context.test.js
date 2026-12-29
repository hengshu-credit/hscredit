import test from 'node:test'
import assert from 'node:assert/strict'
import {pageContext,pageQuotes,pickContext,pickQuotes} from '../src/assistant-context.js'

function fixture(t){
  const previous={window:globalThis.window,document:globalThis.document,getComputedStyle:globalThis.getComputedStyle,
    NodeFilter:globalThis.NodeFilter,requestAnimationFrame:globalThis.requestAnimationFrame,cancelAnimationFrame:globalThis.cancelAnimationFrame}
  t.after(()=>{for(const [name,value] of Object.entries(previous))if(value===undefined)delete globalThis[name];else globalThis[name]=value})
  class Element extends EventTarget{
    constructor(tag,text='',x=0){
      super()
      this.tag=tag
      this.localName=tag
      this.nodeType=1
      this.style={visibility:'visible','font-family':'sans-serif',getPropertyValue(key){return this[key]||''}}
      this.x=x
      this.childNodes=text?[{nodeType:3,textContent:text}]:[]
    }
    getClientRects(){return [this.getBoundingClientRect()]}
    get children(){return this.childNodes.filter(node=>node.nodeType===1)}
    get childElementCount(){return this.children.length}
    getBoundingClientRect(){return {left:this.x,right:this.x+50,top:10,bottom:30,width:50,height:20}}
    append(...nodes){for(const node of nodes){this.childNodes.push(node);node.parentElement=this}}
    replaceChildren(...nodes){this.childNodes=[];this.append(...nodes)}
    remove(){this.parentElement.childNodes=this.parentElement.childNodes.filter(n=>n!==this)}
    closest(selector){return selector.split(',').includes(this.tag)?this:this.parentElement?.closest(selector)}
    matches(selector){return selector.split(',').includes(this.tag)}
    contains(other){return this===other||!!other?.parentElement&&this.contains(other.parentElement)}
    getAttribute(name){return this.attributes?.[name]??null}
    querySelector(selector){
      for(const node of this.childNodes){
        if(node.nodeType!==1)continue
        const match=node.matches(selector)?node:node.querySelector(selector)
        if(match)return match
      }
      return null
    }
    setAttribute(name,value){this.attributes??={};this.attributes[name]=value}
    setPointerCapture(){}
    focus(){}
  }
  const title=new Element('h1','模型构建'),tab=new Element('[role="tab"]','模型对比')
  const items=[new Element('button','选择特征',10),new Element('h3','配置模型',75)]
  const main=new Element('main'),body=new Element('body')
  main.querySelectorAll=()=>items
  globalThis.window=new EventTarget()
  window.innerWidth=1200
  window.innerHeight=760
  globalThis.requestAnimationFrame=callback=>{callback();return 1}
  globalThis.cancelAnimationFrame=()=>{}
  globalThis.NodeFilter={SHOW_ELEMENT:1,FILTER_ACCEPT:1,FILTER_REJECT:2,FILTER_SKIP:3}
  globalThis.getComputedStyle=node=>node.style
  globalThis.document={body,documentElement:body,createElement:tag=>new Element(tag),querySelector:selector=>selector.includes('h1')?title:main,
    createTreeWalker:(_,mask,filter)=>{
      const nodes=items.filter(node=>filter.acceptNode(node)===NodeFilter.FILTER_ACCEPT)
      return {nextNode:()=>nodes.shift()}
    },
    querySelectorAll:selector=>selector.includes('aria-current')?[tab]:items,
    elementsFromPoint:x=>[...body.childNodes,...items.filter(node=>node.x<=x&&x<node.x+50)]}
  function pointer(type,x,y=20){
    body.childNodes[0].dispatchEvent(Object.assign(new Event('pointer'+type),{button:0,clientX:x,clientY:y,pointerId:1}))
  }
  return {items,body,pointer,Element}
}

test('关闭插件同时结束页面点选并移除遮罩，旧会话不能重新发起点选',async t=>{
  const {body}=fixture(t)
  const controller=new AbortController()
  const pending=pickQuotes(controller.signal)
  assert.equal(body.childNodes.length,1)
  controller.abort()
  assert.deepEqual(await pending,[])
  assert.deepEqual(await pickQuotes(controller.signal),[])
  assert.equal(body.childNodes.length,0)
})

test('页面引用只提取结构信息，屏蔽隐藏值、表格明细、密钥、地址以及助手内容',t=>{
  const {items,Element}=fixture(t)
  const wrapper=new Element('h2','模型评估')
  wrapper.append(new Element('input','输入内容'),new Element('textarea','多行内容'),new Element('[hidden]','隐藏内容'))
  for(const tag of ['.assistant-host','.assistant-drawer','td','[data-sensitive]','.monaco-editor']){
    const item=new Element('button','私有数据')
    new Element(tag).append(item)
    items.push(item)
  }
  const transparent=new Element('button','隐藏内容')
  transparent.style.opacity='0'
  items.push(wrapper,transparent,new Element('button','令牌 abc'),new Element('button','https://example.com/x'),
    new Element('h3','API_KEY=abc'),new Element('h3','<script>alert(1)</script>'),new Element('h3','配置模型'))
  assert.equal(pageContext(),'当前页面 · 模型构建 / 模型对比\n页面结构\n选择特征\n配置模型\n模型评估')
  for(let n=0;n<500;n++)items.push(new Element('button',n+'项'.repeat(150)))
  assert.ok(pageContext().length<=3000)
})

test('点击或反向拖框仅引用命中的可见控件，完成后移除遮罩',async t=>{
  const {body,pointer,items,Element}=fixture(t)
  items.push(new Element('button','账号密码',140))
  const one=pickContext()
  pointer('down',160)
  pointer('up',160)
  assert.equal(body.childNodes.length,1)
  pointer('down',11)
  pointer('up',12)
  assert.equal(await one,'当前页面 · 模型构建 / 模型对比\n点选内容\n选择特征')
  assert.equal(body.childNodes.length,0)
  const many=pickContext()
  pointer('down',205,45)
  pointer('move',120,15)
  pointer('up',0,0)
  assert.equal(await many,'当前页面 · 模型构建 / 模型对比\n框选内容\n选择特征\n配置模型')
  assert.equal(body.childNodes.length,0)
})

test('重复启动、Esc、页面切换和指针取消均清理旧选择',async t=>{
  const {body,pointer}=fixture(t)
  const first=pickContext(),second=pickContext()
  assert.equal(await first,null)
  pointer('down',20)
  window.dispatchEvent(Object.assign(new Event('keydown'),{key:'Escape'}))
  assert.equal(await second,null)
  const third=pickContext()
  window.dispatchEvent(new Event('hashchange'))
  assert.equal(await third,null)
  const fourth=pickContext()
  pointer('cancel',20)
  assert.equal(await fourth,null)
  assert.equal(body.childNodes.length,0)
})

test('网页预览仅重建可见结构，不复制明细、表单值、脚本或外部资源',t=>{
  const {items,Element}=fixture(t)
  const link=new Element('button','导入 & 查看')
  link.style['background-color']='rgb(20, 30, 40)'
  link.style['font-family']='url(https://example.org/private)'
  link.onclick=()=>{throw Error('原始代码')}
  const field=new Element('.el-select','已选内容')
  field.value='表单值'
  const cell=new Element('button','表内客户信息')
  new Element('td').append(cell)
  const header=new Element('th'),action=new Element('button','字段名称')
  header.append(action)
  items.push(link,field,cell,header,action,new Element('button','访问令牌'),new Element('button','http://example.org'))
  const [quote]=pageQuotes()
  const {html,css,javascript}=quote.page.actualData
  assert.equal(quote.application,'hscredit')
  assert.deepEqual(quote.selection,[])
  assert.match(html,/^<main>/)
  assert.match(html,/导入 &amp; 查看/)
  assert.match(html,/下拉选择/)
  assert.equal(html.match(/字段名称/g).length,1)
  assert.match(css,/background-color:rgb\(20, 30, 40\)/)
  assert.match(javascript,/交互摘要/)
  assert.doesNotMatch(JSON.stringify(quote),/令牌|原始代码|表内客户信息|已选内容|表单值|https?:|example.org/)
  for(let i=0;i<500;i++)items.push(new Element('button','重复测试'.repeat(48)))
  const [large]=pageQuotes()
  assert.equal(large.truncated,true)
  assert.ok(JSON.stringify(large).length<32000)
})

test('框选每个控件生成独立标签，支持悬浮提示、反向框选和取消',async t=>{
  const {pointer,body}=fixture(t)
  const many=pickQuotes()
  pointer('move',20)
  const [marks,box,tip]=body.childNodes[0].childNodes
  assert.equal(tip.textContent,'选择特征')
  assert.equal(box.style.width,'50px')
  pointer('down',160,50)
  pointer('move',0,0)
  assert.equal(marks.childNodes.length,2)
  assert.match(tip.textContent,/已框选 2 个控件/)
  pointer('up',0,0)
  const selected=await many
  assert.deepEqual(selected.map(row=>row.selection[0].label),['选择特征','配置模型'])
  assert.match(selected[0].selection[0].html,/^<button/)
  assert.equal(selected[0].selection[0].width,50)
  assert.doesNotMatch(JSON.stringify(selected[0]),/配置模型|actualData/)
  const cancel=pickQuotes()
  window.dispatchEvent(Object.assign(new Event('keydown'),{key:'Escape'}))
  assert.deepEqual(await cancel,[])
  assert.equal(body.childNodes.length,0)
})

test('说明文字与标题可分别点选和框选，图标按钮与图表只取安全名称',async t=>{
  const {pointer,items,Element}=fixture(t)
  document.documentElement.style['--page']='#0d1322'
  const heading=new Element('h2','数据资产',15)
  const hint=new Element('.panel-heading .muted','CSV / Excel / Parquet / Pickle / 图 JSON / 数据库',75)
  new Element('.panel-heading').append(heading,hint)
  const icon=new Element('button','',140),svg=new Element('svg','',140)
  icon.append(svg)
  icon.setAttribute('aria-label','配置图表')
  const chart=new Element('.chart[role="img"]','不应读取图中明细',205)
  chart.setAttribute('aria-label','字段相关性热力图')
  const unsafe=new Element('button','',270)
  unsafe.setAttribute('title','https://example.org/link')
  const hidden=new Element('button','',335)
  hidden.setAttribute('aria-label','内部工具')
  new Element('[data-sensitive]').append(hidden)
  items.splice(0,items.length,heading,hint,svg,icon,chart,unsafe,hidden)
  for(const [x,text] of [[90,'CSV / Excel / Parquet / Pickle / 图 JSON / 数据库'],[150,'配置图表'],[220,'字段相关性热力图']]){
    const one=pickQuotes()
    pointer('down',x)
    pointer('up',x)
    window.dispatchEvent(new Event('blur'))
    const [quote]=await one
    assert.equal(quote.selection[0].text,text)
    assert.match(quote.selection[0].css,/body\{background:#0d1322\}/)
    assert.doesNotMatch(JSON.stringify(quote),/不应读取/)
  }
  const many=pickQuotes()
  pointer('down',0,0)
  pointer('up',405,45)
  assert.deepEqual((await many).map(q=>q.selection[0].text),['数据资产','CSV / Excel / Parquet / Pickle / 图 JSON / 数据库','配置图表','字段相关性热力图'])
})

test('仅主动选择数据资产时引用名称、汇总和操作，预览单元格仅引用位置',async t=>{
  const {pointer,items,Element}=fixture(t)
  const assets=new Element('[data-assistant-assets]'),name=new Element('.dataset-name','演示样本',10)
  const first=new Element('td','',10),stat=new Element('td','970',75),actions=new Element('td','',140)
  const button=new Element('button','改名',140)
  first.append(name)
  actions.append(button)
  assets.append(first,stat,actions)
  const row=new Element('tr'),cell=new Element('td','客户明细',205)
  row.sectionRowIndex=2
  cell.cellIndex=1
  cell.setAttribute('aria-colindex','835')
  cell.setAttribute('title','原始数据')
  row.append(cell)
  new Element('.wide-preview').append(row)
  items.splice(0,items.length,name,first,stat,button,actions,cell)
  const one=pickQuotes()
  pointer('down',150)
  pointer('up',150)
  window.dispatchEvent(new Event('blur'))
  assert.equal((await one)[0].selection[0].text,'改名')
  const many=pickQuotes()
  pointer('down',0,0)
  pointer('up',270,45)
  const quotes=await many
  assert.deepEqual(quotes.slice(0,3).map(q=>q.selection[0].text),['演示样本','970','改名'])
  assert.equal(quotes.length,4)
  assert.match(quotes[3].selection[0].text,/第 3 行.*第 835 列.*已隐藏/)
  assert.doesNotMatch(JSON.stringify(quotes),/客户明细|原始数据/)
  assert.doesNotMatch(JSON.stringify(pageQuotes()),/演示样本|970|改名|客户明细|原始数据/)
})

test('框选可命中长页面第 400 个控件之后的可见元素',async t=>{
  const {pointer,items,Element}=fixture(t)
  for(let n=0;n<405;n++)items.unshift(new Element('button','屏幕外',-90))
  const many=pickQuotes()
  pointer('down',0,0)
  pointer('up',135,45)
  window.dispatchEvent(new Event('blur'))
  assert.deepEqual((await many).map(q=>q.selection[0].text),['选择特征','配置模型'])
})

test('遮罩下的宽表可横向和纵向滚动，到边界后允许整页滚动，不拦截浏览器缩放',async t=>{
  const {body,pointer,items,Element}=fixture(t)
  const pane=new Element('.wide-preview')
  pane.append(items[0])
  pane.style.overflowX=pane.style.overflowY='auto'
  Object.assign(pane,{scrollWidth:900,clientWidth:300,scrollHeight:350,clientHeight:300,scrollLeft:0,scrollTop:0,
    scrollBy(x,y){this.scrollLeft+=x;this.scrollTop+=y}})
  const pending=pickQuotes()
  function wheel(extra={}){
    const event=Object.assign(new Event('wheel',{cancelable:true}),{clientX:20,clientY:15,deltaX:0,deltaY:50,...extra})
    body.childNodes[0].dispatchEvent(event)
    return event.defaultPrevented
  }
  assert.equal(wheel({ctrlKey:true}),false)
  assert.equal(wheel({shiftKey:true}),true)
  assert.equal(wheel(),true)
  assert.equal(wheel(),false)
  assert.equal(pane.scrollLeft,50)
  assert.equal(pane.scrollTop,50)
  pointer('cancel',20)
  assert.deepEqual(await pending,[])
})

test('元素检查器命中最深的标签，父子切换可用回车或单击确认，保留脱敏结构路径',async t=>{
  const {items,pointer,Element,body}=fixture(t)
  const parent=new Element('article','父级标题 ',10),child=new Element('mark','评分 > 50',20)
  parent.append(child,new Element('[data-sensitive]','隐藏字段'),new Element('input','勿传输入'))
  parent.id='private-customer-id'
  items.splice(0,items.length,child,parent)
  const key=key=>window.dispatchEvent(Object.assign(new Event('keydown'),{key}))
  const pick=pickQuotes()
  pointer('move',24)
  const tip=body.childNodes[0].children[2]
  assert.match(tip.getAttribute('data-element'),/^mark.*50 × 20/)
  key('ArrowUp')
  assert.match(tip.getAttribute('data-element'),/^article/)
  key('ArrowDown')
  key('Enter')
  const [result]=await pick
  assert.equal(result.selection[0].element.tag,'mark')
  assert.match(result.selection[0].element.path,/article:nth-of-type\(1\) > mark:nth-of-type\(1\)/)
  assert.equal(result.selection[0].text,'评分 > 50')
  assert.doesNotMatch(JSON.stringify(result),/父级标题|隐藏字段|private-customer|勿传输入/)
  const group=pickQuotes()
  pointer('move',24)
  key('ArrowUp')
  pointer('down',24)
  pointer('up',24)
  const [container]=await group
  assert.equal(container.selection[0].element.tag,'article')
  assert.match(container.selection[0].text,/父级标题 评分 > 50/)
  assert.doesNotMatch(JSON.stringify(container),/隐藏字段|private-customer|勿传输入/)
})

test('空白区域、正文、图标与敏感控件均可定位，引用不复制属性值或脚本',async t=>{
  const {items,pointer,Element}=fixture(t)
  for(const tag of ['div','em','path','footer','pre','iframe','[data-sensitive]']){
    const item=new Element(tag,tag==='em'?'说明文案':tag==='div'?'':'保密内容')
    item.setAttribute('title','不应复制的标题')
    if(tag==='path')new Element('svg').append(item)
    items.splice(0,items.length,item)
    const pending=pickQuotes()
    pointer('down',20)
    pointer('up',20)
    window.dispatchEvent(new Event('blur'))
    const [quote]=await pending
    const block=quote.selection[0]
    if(tag!=='[data-sensitive]')assert.equal(block.element.tag,tag)
    if(tag==='em')assert.equal(block.text,'说明文案')
    if(tag!=='footer')assert.doesNotMatch(JSON.stringify(quote),/保密内容/)
    assert.doesNotMatch(JSON.stringify(quote),/不应复制的标题/)
  }
})

test('选中分析面板保留标题、图表相对布局和本机图像，正文不嵌入像素',async t=>{
  const {items,pointer,Element}=fixture(t)
  const panel=new Element('section'),title=new Element('h2','分析结果',15)
  const chart=new Element('.chart','',25),canvas=new Element('canvas','',25)
  panel.getBoundingClientRect=()=>({left:0,top:0,width:2690,height:657,right:2690,bottom:657})
  chart.getBoundingClientRect=canvas.getBoundingClientRect=()=>({left:25,top:125,right:2655,bottom:625,width:2630,height:500})
  canvas.width=2630
  canvas.height=500
  chart.append(canvas)
  chart.querySelectorAll=()=>[canvas]
  panel.append(title,chart)
  let drawn=false
  const png='data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='
  document.createElement=tag=>tag==='canvas'?{
    getContext:()=>({scale(){},drawImage(layer){drawn=layer===canvas}}),toDataURL:()=>png,
  }:new Element(tag)
  items.splice(0,items.length,panel)
  const pending=pickQuotes()
  pointer('down',3)
  pointer('up',3)
  const [quote]=await pending
  const block=quote.selection[0]
  assert.equal(block.layout,'region')
  assert.deepEqual([block.width,block.height],[2690,657])
  assert.match(block.html,/^<main>.*分析结果.*chart-preview/s)
  assert.match(block.css,/left:25px;top:125px;width:2630px;height:500px/)
  assert.ok(drawn)
  assert.doesNotMatch(JSON.stringify(quote),/data:image|base64/)
  const {readVisuals}=await import('../src/assistant-visuals.js')
  assert.deepEqual(Object.values(await readVisuals(block.visualKey)),[png])
})

test('点选分析面板保留跨滚动区的统计行列、表头、顺序和节点条件，不包含样本明细或输入值',async t=>{
  const {items,pointer,Element}=fixture(t)
  const panel=new Element('section'),table=new Element('[data-assistant-stats]')
  const head=new Element('thead'),body=new Element('tbody')
  const makeRow=(parent,values)=>{
    const tr=new Element('tr')
    tr.cells=values.map((text,cellIndex)=>Object.assign(new Element(parent===head?'th':'td',text),{colSpan:1,rowSpan:1,cellIndex}))
    tr.append(...tr.cells)
    parent.append(tr)
    return tr
  }
  head.rows=[makeRow(head,['节点编号','节点条件','样本总数'])]
  body.rows=Array.from({length:15},(_,i)=>makeRow(body,[String(14-i),'评分 <= '+i,String(970-i)]))
  body.rows[0].cells[1].append(new Element('[hidden]','隐形字段'))
  body.rows[1].cells[1].append(new Element('input','不应出现在引用里'))
  body.rows[2].cells[1].append(new Element('[data-sensitive]','内部值'))
  body.rows[3].cells[1].append(new Element('span','https://example.com'))
  table.append(head,body)
  Object.assign(table,{scrollTop:114,scrollLeft:50,clientWidth:50,scrollWidth:150})
  const raw=new Element('table')
  raw.append(new Element('td','原始样本'))
  panel.append(new Element('h2','二叉树全部节点分析'),table,raw)
  async function select(node){
    items.splice(0,items.length,node)
    const pending=pickQuotes()
    pointer('down',2)
    pointer('up',2)
    return (await pending)[0]
  }
  // 同一个节点既是标记过的统计区域，也是原生表格滚动容器。
  const matches=table.matches.bind(table)
  table.matches=selector=>matches(selector)||selector.split(',').includes('.matrix-scroll')
  const quote=await select(panel)
  const block=quote.selection[0]
  const [stats]=Object.values(block.tables)
  assert.equal(quote.truncated,false)
  assert.match(block.html,/stats-preview/)
  assert.deepEqual(stats.header[0].map(cell=>cell.text),['节点编号','节点条件','样本总数'])
  assert.deepEqual([stats.left,stats.top,stats.rows.length],[50,114,15])
  assert.deepEqual(stats.rows[0],['14','评分 <= 0','970'])
  assert.deepEqual(stats.rows.at(-1),['0','评分 <= 14','956'])
  assert.doesNotMatch(JSON.stringify(quote),/隐形字段|不应出现在引用里|内部值|example.com|原始样本/)
  const row=(await select(body.rows[4])).selection[0]
  assert.deepEqual(Object.values(row.tables)[0].rows,[stats.rows[4]])
  const cell=(await select(body.rows.at(-1).cells[1])).selection[0]
  assert.match(cell.text,/评分 <= 14/)
  assert.doesNotMatch(cell.text,/评分 <= 13/)
  body.rows=Array.from({length:800},(_,i)=>makeRow(body,[String(i),'这是一个较长的节点条件 且 评分 <= '+i,'970']))
  const big=(await select(panel)).selection[0]
  assert.equal(big.localTables,true)
  assert.doesNotMatch(JSON.stringify(big),/评分 <= 799/)
  const {readVisuals}=await import('../src/assistant-visuals.js')
  const [local]=Object.values(await readVisuals(big.visualKey))
  assert.equal(local.rows.length,800)
  assert.match(local.rows.at(-1)[1],/评分 <= 799/)
})
