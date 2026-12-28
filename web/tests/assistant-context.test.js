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
    getBoundingClientRect(){return {left:this.x,right:this.x+50,top:10,bottom:30,width:50,height:20}}
    append(...nodes){for(const node of nodes){this.childNodes.push(node);node.parentElement=this}}
    replaceChildren(...nodes){this.childNodes=[];this.append(...nodes)}
    remove(){this.parentElement.childNodes=this.parentElement.childNodes.filter(n=>n!==this)}
    closest(selector){return selector.split(',').includes(this.tag)?this:this.parentElement?.closest(selector)}
    matches(selector){return selector.split(',').includes(this.tag)}
    contains(other){return this===other||!!other?.parentElement&&this.contains(other.parentElement)}
    getAttribute(){return null}
    querySelector(){return null}
    setAttribute(){}
    setPointerCapture(){}
    focus(){}
  }
  const title=new Element('h1','模型构建'),tab=new Element('[role="tab"]','模型对比')
  const items=[new Element('button','选择特征',10),new Element('h3','配置模型',75)]
  const main=new Element('main'),body=new Element('body')
  main.querySelectorAll=()=>items
  globalThis.window=new EventTarget()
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
