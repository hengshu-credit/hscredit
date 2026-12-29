import {dataKey} from './assistant-data.js'
import {referencePages,referenceTabs} from './assistant-navigation.js'

const normalize=value=>value.normalize('NFKC').toLowerCase().replace(/\s+/g,'')

// 实际数据版本和业务路由留在宿主。搜索结果只向已连接的编辑器提供展示文案和本次菜单的选项编号。
export function mentionCatalog({datasets,datasetLabel,current,menus,source,recent}){
  const rows=datasets.filter(row=>row.id&&!row.isGroup)
  const index=rows.findIndex(row=>row.id===current)
  if(index>0)rows.unshift(...rows.splice(index,1))
  const data=rows.map(row=>{
    const path=datasetLabel(row),name=row.name||path
    const parent=path.endsWith('/'+name)?path.slice(0,-name.length-1):''
    const description=[row.id===current?'当前':'',row.kind==='graph'?'图数据':parent?'':'表格','版本 '+(row.revision||1),parent]
    return {section:'数据集',name,path,description:description.filter(Boolean).join(' · '),target:{key:dataKey(row)}}
  })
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
  function add(row){
    const {section,name,description,target,path}=row
    const value=requestId+':'+items.length
    choices.set(value,target)
    items.push({section,name,description,value,path})
  }
  // 初始列表也给文件和会话留出空间。展开分组后可直接继续输入关键词。
  function group(rows,section,expand){
    if(!term){
      rows.slice(0,2).forEach(add)
      if(expand)items.push({section,name:expand,expand:section})
      return
    }
    if(category&&section!==category&&!(category==='页面'&&section==='页签'))return
    for(const row of rows){
      const title=section==='页签'?row.description+row.name:row.path||row.name
      if(!keyword||normalize(title).includes(keyword))add(row)
    }
  }
  group(data,'数据集',data.length>2?'全部数据集':'')
  group(pages,'页面',pages.length>2||tabs.length?'全部页面与页签':'')
  if(term)group(tabs,'页签')
  return {items,choices}
}
