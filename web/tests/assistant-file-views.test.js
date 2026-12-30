import assert from 'node:assert/strict'
import {test} from 'node:test'
import {createNavigation,readFileInfo,fileDetails,installFileViews,workspacePath,nativeFilePath,maskWorkspacePaths} from '../../hscredit/resources/assistant/plugin/file-views.js'

test('文件页只显示平台工作区及相对目录，属性查询仍交给原生目录',()=>{
  const path='D:\\workspace\\hscredit\\hscredit-ai-workspace\\甲'
  for(const [absolute,expected] of [
    [path,'hscredit-ai-workspace/甲'],
    [path+'/报告.xlsx','hscredit-ai-workspace/甲/报告.xlsx'],
    ['/home/me/hscredit-ai-workspace/甲/乙','hscredit-ai-workspace/甲/乙'],
    ['dsh-resource://file/session/一/C:/work/hscredit-ai-workspace/甲','hscredit-ai-workspace/甲'],
    ['\\\\server\\share\\hscredit-ai-workspace\\甲','hscredit-ai-workspace/甲'],
    ['/unrelated/outside','hscredit-ai-workspace'],
    ['hscredit-ai-workspace/甲','hscredit-ai-workspace/甲'],
    ['','hscredit-ai-workspace'],
  ])assert.equal(workspacePath(absolute),expected)
  assert.equal(nativeFilePath(path,'hscredit-ai-workspace/甲/文件.txt'),path+'/文件.txt')
  assert.equal(nativeFilePath(path,path+'/文件.txt'),path+'/文件.txt')
})

test('原生路径标题、隐藏列表标记、环境项目和悬停气泡均不含宿主前缀',()=>{
  const base='D:\\workspace\\hscredit\\hscredit-ai-workspace'
  const render=(value,attrs={},children=[])=>({
    textContent:value,children,firstElementChild:children[0],lastElementChild:children.at(-1),
    getAttribute:key=>attrs[key]??null,setAttribute:(key,v)=>{attrs[key]=v},
    hasAttribute:key=>key in attrs,matches:key=>key==='[role="tooltip"]'&&attrs.role==='tooltip',
  })
  const parent=render('D:\\workspace\\hscredit\\'),name=render('hscredit-ai-workspace')
  const header=render(base,{'data-path-label':'',title:base},[render(base,{},[parent,name])])
  maskWorkspacePaths(header)
  assert.equal(header.getAttribute('title'),'hscredit-ai-workspace')
  assert.equal(parent.textContent,'')
  assert.equal(name.textContent,'hscredit-ai-workspace')
  const source=render('',{'data-files-path':base+'/数据/分析.xlsx','data-files-root':base})
  maskWorkspacePaths(source)
  assert.equal(source.getAttribute('data-files-root'),'hscredit-ai-workspace')
  assert.equal(source.getAttribute('data-files-path'),'hscredit-ai-workspace/数据/分析.xlsx')
  const project=render('',{'data-session-panel-project':''})
  const location=render('D:\\workspace\\hscredit')
  project.querySelector=()=>render('',{},[name,location])
  maskWorkspacePaths(project)
  assert.equal(location.textContent,'')
  const label=render('工作目录\n'+base+'\\数据')
  maskWorkspacePaths(render('',{role:'tooltip'},[label]))
  assert.equal(label.textContent,'工作目录\nhscredit-ai-workspace/数据')
  const unrelated=render('',{title:'hscredit-ai-workspace-说明.txt'})
  maskWorkspacePaths(unrelated)
  assert.equal(unrelated.getAttribute('title'),'hscredit-ai-workspace-说明.txt')
})

const root='D:\\工作区'
function folder(name,children=[],parent=root) {
  const item={name,path:parent+'/'+name,folder:true,children,opened:false,clicks:0}
  item.open=()=>{item.clicks++;item.opened=!item.opened}
  return item
}
function fixtures(){
  const a=folder('甲'),b=folder('乙'),child=folder('子目录',[],a.path)
  const file={name:'报告.xlsx',path:a.path+'/报告.xlsx',folder:false,clicks:0,open(){this.clicks++}}
  a.children=[child,file]
  const base={path:root,children:[a,b],opened:true}
  const read=row=>row.opened?{rows:row.children,notes:[]}:null
  const nav=createNavigation(root)
  function listing(){return nav.list(base,read)}
  function paths(){return listing().map(col=>col.path)}
  return {a,b,child,file,base,nav,listing,paths,read}
}

test('单击仅选中并显示详情，双击才加载下一栏或打开原生预览',()=>{
  const {a,file,nav,paths}=fixtures()
  nav.select(a)
  assert.equal(nav.selected,a.path)
  assert.deepEqual(paths(),[root])
  assert.equal(a.clicks,0)
  nav.open(a,0)
  assert.deepEqual(paths(),[root,a.path])
  nav.select(file)
  assert.equal(nav.selected,file.path)
  assert.equal(file.clicks,0)
  nav.open(file,1)
  assert.equal(file.clicks,1)
  assert.deepEqual(paths(),[root,a.path])
})

test('进入子目录保留左侧各栏，打开兄弟目录后截断原分支；返回上级选中原目录',()=>{
  const {a,b,child,nav,paths}=fixtures()
  nav.open(a,0)
  paths()
  nav.open(child,1)
  assert.deepEqual(paths(),[root,a.path,child.path])
  nav.select(b)
  assert.deepEqual(paths(),[root,a.path,child.path])
  nav.open(b,0)
  assert.deepEqual(paths(),[root,b.path])
  nav.back()
  assert.deepEqual(paths(),[root])
  assert.equal(nav.selected,b.path)
})

test('搜索结果中的目录可逐级定位，路径消失后退回最近的有效上级',()=>{
  const {a,child,base,nav,paths}=fixtures()
  nav.reveal(child.path)
  paths()
  paths()
  assert.deepEqual(paths(),[root,a.path,child.path])
  a.children=[]
  assert.deepEqual(paths(),[root,a.path])
  base.children=[]
  assert.deepEqual(paths(),[root])
  assert.equal(nav.selected,'')
})

test('属性请求限制每批数量，去重、取消及失败不污染新目录，空文件保留零字节',async()=>{
  const paths=Array.from({length:300},(_,i)=>root+'/'+i)
  const controller=new AbortController()
  const batches=[]
  const request=async (url,options)=>{
    assert.equal(url.pathname,'/api/hscredit/file-info')
    const batch=JSON.parse(options.body).paths
    batches.push(batch.length)
    return Response.json({items:batch.map(path=>({path,size:0}))})
  }
  const result=await readFileInfo([...paths,paths[0]],controller.signal,request,'http://localhost:9011/')
  assert.deepEqual(batches,[128,128,44])
  assert.equal(result.size,300)
  assert.equal(fileDetails({...result.get(paths[0]),name:'空.txt'}).size,'0 B')
  assert.equal(fileDetails({name:'目录',folder:true}).created,'—')
  assert.equal(fileDetails({name:'概况.xlsx',size:2048}).type,'XLSX 文件')
  controller.abort()
  await assert.rejects(readFileInfo(paths,controller.signal,request,'http://localhost:9011/'),{name:'AbortError'})
  assert.equal(batches.length,3)
})

test('文件页仅保存布局名称，卸载时释放目录观察和快捷键',t=>{
  let component,observe,disconnected=false
  const saved=[],events=new Set(),releases=new Set(),hooks=[]
  const page={
    closest:()=>null,
    querySelector:()=>content,
    addEventListener:type=>events.add(type),
    removeEventListener:type=>events.delete(type),
  }
  const content={...page,querySelector:()=>null}
  globalThis.MutationObserver=class{
    observe(target){observe=target}
    disconnect(){disconnected=true}
  }
  t.after(()=>{delete globalThis.MutationObserver})
  const react={
    createElement:(tag,props,...children)=>({tag,props,children}),
    useRef:()=>({current:{closest:()=>page,querySelector:()=>null}}),useState:value=>[value,()=>{}],
    useLayoutEffect:effect=>hooks.push(effect),useEffect:effect=>hooks.push(effect),
  }
  const ctx={slots:{
    inject(name,callback){assert.equal(name,'sidebar.right.tab.files.actions');callback()},
    register(options,render){component=render},
  }}
  installFileViews(ctx,'tree',()=>react,fn=>releases.add(fn),(...args)=>saved.push(args))
  const toolbar=component({absolutePath:root,sessionId:'当前'})
  const buttons=toolbar.children.filter(node=>node?.tag==='button')
  assert.deepEqual(buttons.map(node=>node.props['aria-label']),['列表','图标','分栏'])
  assert.equal(buttons[2].props['aria-pressed'],true)
  hooks.forEach(fn=>fn())
  assert.equal(observe,content)
  assert.deepEqual([...events].sort(),['click','keydown'])
  buttons[1].props.onClick()
  assert.deepEqual(saved,[['当前','icons']])
  releases.forEach(fn=>fn())
  assert.equal(disconnected,true)
  assert.equal(events.size,0)
})
