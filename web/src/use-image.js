import {ref, shallowRef, watch} from 'vue'
import {apiBlob, artifactPath} from './api.js'

export function chartImages(job, images, label){
  return images.map(({file,title})=>({file,title:label(title),path:artifactPath(job,file)}))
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
