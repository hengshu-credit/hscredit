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
