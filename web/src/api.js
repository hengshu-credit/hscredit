let token=sessionStorage.getItem('hscredit-token')||''
if(location.hash.startsWith('#token=')){
  token=decodeURIComponent(location.hash.slice(7));sessionStorage.setItem('hscredit-token',token)
  history.replaceState(null,'',location.pathname)
}
async function request(path, options={}, fallback){
  const headers={...(token?{Authorization:`Bearer ${token}`} : {}),...options.headers}
  if(options.body && !(options.body instanceof FormData))headers['Content-Type']='application/json'
  const response=await fetch('/api'+path,{...options,headers})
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
export async function api(path, options={}){
  return (await request(path,options)).json()
}
export async function download(job,file){
  downloadBlob(await artifactBlob(job,file),file)
}
export function downloadBlob(blob,file){
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=file;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
}
export async function artifactBlob(job,file){
  return apiBlob(`/jobs/${job}/files/${encodeURIComponent(file)}`)
}
export async function apiBlob(path, options={}){
  const response=await request(path,options,'下载失败，请稍后重试')
  return response.blob()
}
