import {dataKey} from './assistant-data.js'
import {referencePages,referenceTabs} from './assistant-navigation.js'

const normalize=value=>value.normalize('NFKC').toLowerCase().replace(/\s+/g,'')

// 实际数据版本和业务路由留在宿主。搜索结果只向已连接的编辑器提供展示文案和本次菜单的选项编号。
export function mentionCatalog({datasets,datasetLabel,current,menus,source,recent}){
  // 直接遍历数据管理的资产树，不能按名称中的斜杠猜层级。方案行只作导航，实体分组仍可引用。
  const data=[]
  function visit(row,depth=0,ancestors=[]){
    const children=row.children||[]
    if(!row.id||row.isGroup&&!children.length)return
    const path=row.isGroup?[...ancestors,row.name].join('/'):datasetLabel(row),name=row.name||path
    const parent=path.endsWith('/'+name)?path.slice(0,-name.length-1):''
    const description=row.isGroup?'分组':[row.id===current?'当前':'',row.kind==='graph'?'图数据':parent?'':'表格','版本 '+(row.revision||1)].filter(Boolean).join(' · ')
    data.push({section:'数据集',name,path,parent,description,depth,branch:!!children.length,
      folder:!!(row.isGroup||row.group_path),current:row.id===current,
      target:row.isGroup?null:{key:dataKey(row)},search:[...ancestors,name].join('/')})
    for(const child of children)visit(child,depth+1,[...ancestors,name])
  }
  for(const root of datasets)visit(root)
  const pages=referencePages(menus,source,recent).flatMap(group=>group.items.map(item=>({
    section:'页面',name:item.name,description:[item.current?'当前':'',item.detail].filter(Boolean).join(' · ')||group.name,
    target:{hash:item.hash},
  })))
  const tabs=referenceTabs(menus,source).flatMap(group=>group.items.map(item=>({
    section:'页签',name:item.name,description:group.name,target:{hash:item.hash,tab:item.tab},
  })))
  return {data,pages,tabs}
}

export function mentionResults({data,pages,tabs},query,requestId){
  const term=normalize(query)
  const category=['数据集','页面','页签'].find(prefix=>term.startsWith(prefix))
  const keyword=category?term.slice(category.length):term
  const choices=new Map(),items=[]
  function add(row,tree=false){
    const {section,name,target,path,parent}=row
    const description=!tree&&parent?row.description+' · '+parent:row.description
    const value=requestId+':'+items.length
    if(target)choices.set(value,target)
    const item={section,name,description,path,value:target?value:undefined}
    if(tree)Object.assign(item,{depth:row.depth,branch:row.branch,folder:row.folder,virtual:!target})
    items.push(item)
  }
  // 初始列表也给文件和会话留出空间。展开分组后可直接继续输入关键词。
  function group(rows,section,expand){
    if(!term){
      for(const row of rows.slice(0,2))add(row)
      if(expand)items.push({section,name:expand,expand:section})
      return
    }
    if(category&&section!==category&&!(category==='页面'&&section==='页签'))return
    for(const row of rows){
      const title=section==='页签'?row.description+row.name:row.path||row.name
      if(!keyword||normalize(title).includes(keyword)||row.search&&normalize(row.search).includes(keyword))add(row)
    }
  }
  const selectable=data.filter(row=>row.target)
  if(category==='数据集'&&!keyword){
    for(const row of data)add(row,true)
  }else{
    // 裸 @ 仍给出当前样本与快速入口；输入关键词时，只列可选择的结果并补全父路径。
    const active=selectable.findIndex(row=>row.current)
    if(!term&&active>0)selectable.unshift(...selectable.splice(active,1))
    group(selectable,'数据集',data.length>2||data.some(row=>row.branch)?'全部数据集':'')
  }
  group(pages,'页面',pages.length>2||tabs.length?'全部页面与页签':'')
  if(term)group(tabs,'页签')
  return {items,choices}
}
