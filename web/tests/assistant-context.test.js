import test from 'node:test'
import assert from 'node:assert/strict'
import {pageContext,pickContext} from '../src/assistant-context.js'

function fixture(t){
  const previous={window:globalThis.window,document:globalThis.document,getComputedStyle:globalThis.getComputedStyle}
  t.after(()=>{for(const [name,value] of Object.entries(previous))if(value===undefined)delete globalThis[name];else globalThis[name]=value})
  class Element extends EventTarget{
    constructor(tag,text='',x=0){
      super()
      this.tag=tag
      this.nodeType=1
      this.style={visibility:'visible'}
      this.x=x
      this.childNodes=text?[{nodeType:3,textContent:text}]:[]
    }
    getClientRects(){return [this.getBoundingClientRect()]}
    getBoundingClientRect(){return {left:this.x,right:this.x+50,top:10,bottom:30,width:50,height:20}}
    append(...nodes){for(const node of nodes){this.childNodes.push(node);node.parentElement=this}}
    remove(){this.parentElement.childNodes=this.parentElement.childNodes.filter(n=>n!==this)}
    closest(selector){return selector.split(',').includes(this.tag)?this:this.parentElement?.closest(selector)}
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
  globalThis.getComputedStyle=node=>node.style
  globalThis.document={body,createElement:tag=>new Element(tag),querySelector:selector=>selector.includes('h1')?title:main,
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
