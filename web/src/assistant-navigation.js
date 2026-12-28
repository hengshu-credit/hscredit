import {flowReturnUrl,taskModules} from './task-center.js'

const key='hscredit-assistant-source-v1'
const id=/^[0-9a-f]{32}$/

// 只保留平台确实支持的业务路由，避免将登录令牌或其他查询参数保存在返回地址里。
export function businessHash(hash){
  if(typeof hash!=='string'||hash.length>512||!hash.startsWith('#'))return ''
  const [path,query,extra]=hash.slice(1).split('?')
  if(extra!==undefined)return ''
  const [page,section,identifier,rest]=path.split('/')
  if(rest!==undefined)return ''
  if(!query){
    if(['datasets','explore','strategy','model','compare','services','third_party','tasks','flow'].includes(path))return '#'+path
    if(page==='tasks'&&Object.hasOwn(taskModules,section)&&(identifier===undefined||id.test(identifier)))return '#'+path
    if(page==='services'&&id.test(section)&&/^[\w.-]+\.(?:joblib|json)$/.test(identifier))return '#'+path
    if(page==='flow'&&(
      (identifier===undefined&&(['library','editor','new'].includes(section)||id.test(section)))||
      (['saved','report'].includes(section)&&id.test(identifier))
    ))return '#'+path
  }
  if(page!=='flow')return ''
  const params=new URLSearchParams(query)
  if(path==='flow/new'&&id.test(params.get('graph'))&&/^[1-9]\d*$/.test(params.get('revision'))){
    return '#flow/new?graph='+params.get('graph')+'&revision='+params.get('revision')
  }
  if(section==='report'&&id.test(identifier)){
    return '#'+path+'?'+new URLSearchParams({from:flowReturnUrl(params.get('from'))})
  }
  return ''
}

export function assistantSource(hash,storage){
  const current=businessHash(hash||'#datasets')
  try{
    const session=storage||window.sessionStorage
    if(current)session.setItem(key,current)
    else if(hash==='#ai')return businessHash(session.getItem(key))||'#datasets'
  }catch{
    // 禁止存储时，当前标签页仍可直接从业务页进入和返回。
  }
  return current||'#datasets'
}

// 只使用宿主菜单和当前标签页访问过的业务页。一个模块保留最近的入口，不显示路径或业务编号。
export function referencePages(menus,source,recent){
  const available=new Map(menus.filter(menu=>businessHash('#'+menu.id)).map(menu=>[menu.id,menu]))
  const visited=[]
  for(const route of [source,...recent]){
    const hash=businessHash(route)
    const [page,section]=hash.slice(1).split(/[/?]/)
    const id=page==='compare'?'model':page
    const menu=available.get(id)
    if(!menu)continue
    const detail=page==='compare'?'模型效果对比':page==='tasks'?taskModules[section]:
      page==='flow'?({editor:'编辑器',saved:'已保存画布',report:'报告',new:'新建画布'})[section]:''
    visited.push({...menu,hash,detail,current:route===source})
    available.delete(id)
  }
  return [
    {name:'最近访问',items:visited},
    {name:'常用页面',items:[...available.values()].map(menu=>({...menu,hash:'#'+menu.id}))},
  ].filter(group=>group.items.length)
}

export function contextQuote(data){
  const summary=data.selection[0]?.label||data.page.title
  return {summary,text:'衡枢业务上下文\n```json\n'+JSON.stringify(data)+'\n```'}
}
