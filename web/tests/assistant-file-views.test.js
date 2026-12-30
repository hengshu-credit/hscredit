import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {test} from 'node:test'
import {runInNewContext} from 'node:vm'

const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')
const origin='http://127.0.0.1:8765',channel='hscredit-context',sessionId='文件会话'
const absolutePath='D:\\工作区'

function level(...children){return {children,dataset:{}}}
function entry(path,folder=false){
  const item={dataset:{filesEntry:folder?'directory':'file',filesPath:absolutePath+'/'+path}}
  const button={
    textContent:path.split('/').at(-1),dataset:{},title:'',
    closest:selector=>selector.includes('button')?button:item,
    getAttribute:key=>key==='aria-expanded'?String(!!item.child):null,
    removeAttribute:key=>{if(key==='title')button.title=''},
    focus:()=>{button.focused=true},
  }
  item.button=button
  item.querySelector=selector=>selector.endsWith('ul')?item.child:button
  return item
}

// 只替代宿主、React 插槽和 DSH 提供的原生节点，实际执行插件的注册、点击、键盘和卸载处理。
function files(fileView){
  let receive,dispose,component,effect,cleanup,changed,cursor
  const listeners={},state=[],sent=[]
  const dir=entry('资料',true),book=entry('报告.xlsx'),nested=entry('资料/第一组',true)
  const root=level(dir,book),inside=level(nested,entry('资料/概况.txt')),empty=level({dataset:{filesRow:'empty'}})
  const body={dataset:{filesView:'tree'},querySelector:()=>root,focus(){}}
  const content={
    querySelector:selector=>selector.includes('files-body')?body:null,
    addEventListener:(type,callback)=>{listeners[type]=callback},
    removeEventListener:(type,callback)=>{if(callback===listeners[type])delete listeners[type]},
  }
  const page={querySelector:()=>content}
  class MutationObserver {
    constructor(callback){changed=callback}
    observe(){}
    disconnect(){changed=null}
  }
  const react={
    createElement:(tag,props,...children)=>({tag,props,children}),createPortal:node=>node,
    useRef:value=>state[cursor++]??={current:value},
    useState(value){
      const i=cursor++
      if(!(i in state))state[i]=value
      return [state[i],next=>{state[i]=next}]
    },
    useLayoutEffect:fn=>{effect=fn},
  }
  const ctx={
    inject(){},effect(fn,name){if(name==='hscredit: host lifecycle')dispose=fn()},
    slots:{inject(name,fn){if(name==='sidebar.right.tab.files.actions')fn()},register(_,render){component=render}},
  }
  const parent={postMessage:(data,target)=>sent.push([{...data},target])}
  const window={parent,addEventListener:(_,fn)=>{receive=fn},removeEventListener(){},
    __ModuleLoader__:{load:plugin=>plugin.factory(()=>react).apply(ctx)}}
  runInNewContext(source,{window,document:{referrer:''},URL,MutationObserver,location:new URL('http://127.0.0.1:9010')})
  const data={channel,type:'init',hasFiles:true,fileView}
  receive({source:parent,origin,data})
  assert.equal(typeof component,'function','文件页应提供显示方式操作')
  function render(){
    cursor=0
    const view=component({sessionId,absolutePath})
    view.props.ref.current={closest:()=>page}
    return view.children.filter(node=>node?.tag==='button')
  }
  function mount(){cleanup?.();render();cleanup=effect()}
  function button(name){return render().find(node=>node.props['aria-label']===name)}
  function switchTo(name){button(name).props.onClick();mount()}
  function click(item){
    let stopped=false
    listeners.click({target:item.button,preventDefault(){},stopPropagation(){stopped=true}})
    return stopped
  }
  mount()
  return {dir,book,nested,root,inside,empty,body,button,switchTo,click,sent,dispose,listeners,
    refresh:()=>changed(),watching:()=>!!changed}
}

test('文件页默认保留层级目录，切换只保存视图，不向宿主发送工作区路径',()=>{
  const f=files('无效模式')
  assert.ok(f.button('层级目录').props['aria-pressed'])
  f.switchTo('列表')
  assert.equal(f.root.dataset.hsFileLevel,'list')
  assert.equal(f.book.button.dataset.hsFileType,'XLSX 文件')
  assert.equal(f.dir.button.dataset.hsFileType,'文件夹')
  assert.deepEqual(f.sent.at(-1),[{channel,type:'file-view',sessionId,fileView:'list'},origin])
  f.switchTo('图标')
  assert.equal(f.root.dataset.hsFileLevel,'icons')
  assert.ok(f.button('图标').props['aria-pressed'])
  f.switchTo('层级目录')
  assert.equal(f.root.dataset.hsFileLevel,undefined)
  assert.equal(f.book.button.dataset.hsFileType,undefined)
  assert.equal(f.listeners.click,undefined)
})

test('目录未展开时由原生加载，已展开时不会误折叠，空目录也可返回，打开文件不拦截',()=>{
  const f=files('icons')
  assert.equal(f.click(f.book),false)
  assert.equal(f.click(f.dir),false)
  f.dir.child=f.inside
  f.refresh()
  assert.equal(f.inside.dataset.hsFileLevel,'icons')
  f.nested.child=f.empty
  assert.equal(f.click(f.nested),true)
  assert.equal(f.empty.dataset.hsFileLevel,'icons')
  f.button('返回上一级').props.onClick()
  f.switchTo('列表')
  assert.equal(f.inside.dataset.hsFileLevel,'list')
  f.listeners.keydown({target:f.body,key:'Backspace',preventDefault(){}})
  assert.equal(f.root.dataset.hsFileLevel,'list')
  assert.equal(f.button('返回上一级'),undefined)
})

test('单层浏览只在可见行间移动，搜索时保留完整原生结果，停用插件释放监听和标记',()=>{
  const f=files('list')
  f.dir.child=f.inside
  f.listeners.keydown({target:f.dir.button,key:'ArrowDown',preventDefault(){}})
  assert.ok(f.book.button.focused)
  f.click(f.dir)
  f.body.dataset.filesView='search'
  f.refresh()
  assert.equal(f.inside.dataset.hsFileLevel,undefined)
  assert.equal(f.button('返回上一级'),undefined)
  f.body.dataset.filesView='tree'
  f.refresh()
  assert.equal(f.inside.dataset.hsFileLevel,'list')
  f.root.children.shift()
  f.refresh()
  assert.equal(f.root.dataset.hsFileLevel,'list')
  f.dispose()
  assert.equal(f.watching(),false)
  assert.deepEqual(f.listeners,{})
  assert.equal(f.root.dataset.hsFileLevel,undefined)
  assert.equal(f.book.button.dataset.hsFileType,undefined)
})
