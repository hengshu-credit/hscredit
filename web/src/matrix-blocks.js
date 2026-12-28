import {computed,onScopeDispose,ref,shallowReactive,watch} from 'vue'

const CACHE_LIMIT=48, MAX_PENDING=4

// 透视表与相关性矩阵共用滚动取数逻辑，按当前字段选择隔离请求和缓存。
export function useMatrixBlocks(request,visible,fetchBlock){
  const error=ref(''),cache=shallowReactive(new Map()),pending=new Map()
  let queue=[]
  const busy=computed(()=>!!request.value&&!error.value&&
    !!visible.value?.blocks.some(({key})=>!cache.has(key)))

  async function load(block){
    const {r,c,key}=block
    if(cache.has(key)||pending.has(key))return
    const controller=new AbortController()
    pending.set(key,controller)
    try{
      const data=await fetchBlock(request.value,block,controller.signal)
      if(controller.signal.aborted)return
      cache.set(key,{r,c,data})
      const keep=Math.max(CACHE_LIMIT,visible.value?.blocks.length||0)
      while(cache.size>keep)cache.delete(cache.keys().next().value)
    }catch(e){
      if(!controller.signal.aborted)error.value=e.message
    }finally{
      if(!controller.signal.aborted){
        pending.delete(key)
        drain()
      }
    }
  }

  // 每个请求都需要扫描样本。限制并发，快速滚动时优先处理最终停留的区域。
  function drain(){
    while(queue.length&&pending.size<MAX_PENDING)load(queue.shift())
  }
  function cancelOutside(keys){
    queue=[]
    for(const [key,controller] of pending){
      if(keys.has(key))continue
      controller.abort()
      pending.delete(key)
    }
  }
  function retry(){
    error.value=''
    if(!request.value||!visible.value)return
    queue=visible.value.blocks.filter(({key})=>!cache.has(key)&&!pending.has(key))
    drain()
  }
  watch([request,visible],([current,area],[previous,lastArea],cleanup)=>{
    error.value=''
    const changed=current!==previous
    if(changed)cache.clear()
    const blocks=current&&area?area.blocks:[]
    cancelOutside(new Set(changed?[]:blocks.map(b=>b.key)))
    // 将当前区域的块移至缓存末尾，避免补齐缺失块时淘汰仍在显示的块。
    for(const {key} of blocks){
      const hit=cache.get(key)
      if(hit){cache.delete(key);cache.set(key,hit)}
    }
    if(blocks.every(({key})=>cache.has(key)||pending.has(key)))return
    if(changed||!lastArea)return retry()
    const jump=blocks.every(({key})=>!cache.has(key))
    const timer=setTimeout(retry,jump?90:25)
    cleanup(()=>clearTimeout(timer))
  },{immediate:true})
  onScopeDispose(()=>cancelOutside(new Set()))
  return {cache,busy,error,retry}
}
