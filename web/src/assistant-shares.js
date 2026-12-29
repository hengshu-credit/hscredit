// 插件在独立端口运行。新链接只取平台浏览器的 origin，不携带路由、令牌或查询参数。
export function shareUrl(item,origin=window.location.origin){
  if(!item.live){
    if(!/^\/share\/[A-Za-z0-9_-]{43}$/.test(item.url))throw Error('分享链接无效')
    return new URL('/#'+item.url.slice(1),origin).href
  }
  // 已由 LiveShare Relay 签发的链接只能使用原地址。
  const url=new URL(item.url)
  if(!['http:','https:'].includes(url.protocol)||url.username||url.password)throw Error('LiveShare 链接无效')
  return url.href
}

export const lifetimes=[
  {value:'1h',label:'1 小时',minutes:60},
  {value:'24h',label:'24 小时',minutes:1440},
  {value:'7d',label:'7 天',minutes:10080},
  {value:'30d',label:'30 天'},
  {value:'never',label:'永不过期',minutes:null},
  {value:'custom',label:'自定义时间'},
]

// 每次弹窗有独立的端口。关闭或切换会话时清理未返回的请求。
export function liveHistory(port){
  const pending=new Map()
  let serial=0
  port.onmessage=({data})=>{
    const done=pending.get(data.requestId)
    if(done)done(data)
  }
  function call(action,id,minutes){
    return new Promise((resolve,reject)=>{
      const requestId=++serial
      const timer=setTimeout(()=>finish({error:'LiveShare 响应超时，请刷新记录'}),12000)
      function finish({error,value}){
        clearTimeout(timer)
        pending.delete(requestId)
        if(error)reject(Error(error))
        else resolve(value)
      }
      pending.set(requestId,finish)
      port.postMessage({requestId,action,id,minutes})
    })
  }
  function close(){
    for(const finish of pending.values())finish({error:'分享窗口已关闭'})
    port.postMessage({action:'close'})
    port.close()
  }
  return {call,close,open:()=>port.postMessage({action:'open'})}
}
