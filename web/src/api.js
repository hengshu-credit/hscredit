import {ASSISTANT_STORAGE_KEY} from './assistant.js'

let token=sessionStorage.getItem('hscredit-token')||''
if(location.hash.startsWith('#token=')){
  const next=decodeURIComponent(location.hash.slice(7))
  if(next!==token)sessionStorage.removeItem(ASSISTANT_STORAGE_KEY)
  token=next
  sessionStorage.setItem('hscredit-token',token)
  history.replaceState(null,'',location.pathname)
}
async function request(path, options={}, fallback){
  const headers={...(token?{Authorization:`Bearer ${token}`} : {}),...options.headers}
  if(options.body && !(options.body instanceof FormData))headers['Content-Type']='application/json'
  const response=await fetch('/api'+path,{...options,headers})
  if(response.status===304&&options.headers?.['If-None-Match'])return response
  if(!response.ok){
    const error=await response.json().catch(()=>null)
    if(response.status===405&&error?.detail==='Method Not Allowed'){
      throw new Error('当前服务不支持此请求（405）。如果刚更新过平台，请重启后端服务并刷新页面。')
    }
    const message=error?.detail??fallback??`请求失败（${response.status}）`
    throw new Error(typeof message==='string'?message:JSON.stringify(message))
  }
  return response
}
let jobsVersion='',jobsSnapshot=null,refreshNumber=0
export async function api(path, options={}){
  if(path==='/jobs'&&!options.method){
    const seq=++refreshNumber
    const response=await request(path,{...options,headers:{...options.headers,...(jobsVersion?{'If-None-Match':jobsVersion}:{})}})
    if(response.status===304)return jobsSnapshot
    const rows=await response.json()
    if(seq===refreshNumber){
      jobsVersion=response.headers.get('etag')||''
      jobsSnapshot=rows
    }
    return seq!==refreshNumber&&jobsSnapshot?jobsSnapshot:rows
  }
  return (await request(path,options)).json()
}
export async function assistantChat(payload,signal){
  const response=await request('/assistant/chat',{method:'POST',body:JSON.stringify(payload),signal})
  return response.body
}
export async function download(job,file){
  downloadBlob(await artifactBlob(job,file),file)
}
export function downloadBlob(blob,file){
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=file;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
}
export async function artifactBlob(job,file){
  return apiBlob(artifactPath(job,file))
}
export function artifactPath(job,file){
  return `/jobs/${job}/files/${encodeURIComponent(file)}`
}
export async function apiBlob(path, options={}){
  const response=await request(path,options,'下载失败，请稍后重试')
  return response.blob()
}
