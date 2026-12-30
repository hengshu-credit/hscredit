import {onScopeDispose,ref,shallowReactive,shallowRef,watch} from 'vue'
import {apiBlob, artifactPath} from './api.js'

export function chartImages(job, images, label){
  return images.map(({file,title})=>({file,title:label(title),path:artifactPath(job,file)}))
}

// 仅保留当前窗口内的小图，给大图和其他接口留出并发连接。
export function useThumbnails(paths,thumbnail){
  const urls=shallowReactive(new Map()), requests=new Map()
  let queue=[]
  function fill(){
    while(requests.size<3&&queue.length)load(queue.shift())
  }
  async function load(path){
    const controller=new AbortController()
    requests.set(path,controller)
    try{
      const url=path+(path.includes('?')?'&':'?')+'thumbnail=true'
      const blob=await apiBlob(url,{signal:controller.signal})
      if(!controller.signal.aborted)urls.set(path,URL.createObjectURL(blob))
    }catch{
      // 缩略图失败时保留序号，仍可点选并独立加载原图。
      if(!controller.signal.aborted)urls.set(path,null)
    }finally{
      if(!controller.signal.aborted){
        requests.delete(path)
        fill()
      }
    }
  }
  function update(visible){
    const wanted=new Set(visible)
    wanted.delete(thumbnail.path)
    for(const [path,controller] of requests){
      if(wanted.has(path))continue
      controller.abort()
      requests.delete(path)
    }
    for(const [path,src] of urls){
      if(wanted.has(path))continue
      if(src)URL.revokeObjectURL(src)
      urls.delete(path)
    }
    queue=[...wanted].filter(path=>!urls.has(path)&&!requests.has(path))
    fill()
  }
  watch(paths,update,{immediate:true})
  onScopeDispose(()=>update([]))
  return path=>path===thumbnail.path?thumbnail.src:urls.get(path)
}

// 缩略图持有首张图的 URL。预览切图只加载当前项，关闭或切走时取消请求并释放临时 URL。
export function useImage(path, thumbnail){
  const image=shallowRef(null), error=ref(''), attempt=ref(0)
  watch([path,attempt],async([key],_,cleanup)=>{
    error.value=''
    image.value=null
    if(!key)return
    if(key===thumbnail?.path){
      image.value=thumbnail
      return
    }
    const controller=new AbortController()
    let src
    cleanup(()=>{
      controller.abort()
      if(src)URL.revokeObjectURL(src)
    })
    try{
      const blob=await apiBlob(key,{signal:controller.signal})
      if(controller.signal.aborted)return
      src=URL.createObjectURL(blob)
      image.value={path:key,src,type:blob.type,blob}
    }catch(e){
      if(!controller.signal.aborted)error.value=e.message
    }
  },{immediate:true})
  return {image,error,retry:()=>attempt.value++}
}
