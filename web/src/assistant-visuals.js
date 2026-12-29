// 图表像素和超出消息预算的统计表只用于本机预览，会话正文只保留随机编号。
const mb=1024*1024
const memory=new Map()
let owner,writing=Promise.resolve()

function currentOwner(){
  let token=null
  try{token=sessionStorage.getItem('hscredit-token')||''}catch{/* 禁止访问存储时只用内存。 */}
  if(owner!==token){
    memory.clear()
    owner=token
  }
  return token
}

function validate(images){
  if(!images||typeof images!=='object'||Array.isArray(images))return null
  const rows=Object.entries(images)
  if(!rows.length||rows.length>64)return null
  let size=0
  for(const [name,value] of rows){
    if(!/^p\d{1,6}$/.test(name))return null
    if(value?.kind==='stats'){
      if(!Array.isArray(value.header)||!Array.isArray(value.widths)||!Array.isArray(value.rows)||
        !value.rows.every(row=>Array.isArray(row)&&row.every(cell=>typeof cell==='string')))return null
      size+=JSON.stringify(value).length*2
    }else{
      if(typeof value!=='string'||!/^data:image\/png;base64,iVBORw0KGgo[A-Za-z0-9+/]*={0,2}$/.test(value))return null
      size+=value.length
    }
    if(size>8*mb)return null
  }
  return {images:Object.freeze(Object.fromEntries(rows)),size}
}

function remember(key,entry){
  memory.set(key,entry)
  let size=0,count=0
  for(const [id,row] of [...memory].reverse()){
    size+=row.size
    if(++count>24||size>16*mb)memory.delete(id)
  }
}

// Cache API 只匹配本地记录，不请求该地址。每条记录独立计算键，避免把令牌写入缓存。
async function cacheEntry(key,token){
  const bytes=new TextEncoder().encode(key+'\n'+token)
  const hash=await crypto.subtle.digest('SHA-256',bytes)
  const name=Array.from(new Uint8Array(hash),byte=>byte.toString(16).padStart(2,'0')).join('')
  return {cache:await caches.open('hscredit-assistant-visuals-v1'),url:location.origin+'/.hscredit/visuals/'+name}
}

async function persist(key,token,entry){
  const {cache,url}=await cacheEntry(key,token)
  // 按写入顺序淘汰旧记录。把长度放在本地键中，清理时无需读回所有图片。
  let size=entry.size,count=1
  for(const request of (await cache.keys()).reverse()){
    size+=Number(new URL(request.url).searchParams.get('size'))||0
    if(++count>128||size>64*mb)await cache.delete(request)
  }
  await cache.put(url+'?size='+entry.size,new Response(JSON.stringify(entry.images)))
}

export function saveVisuals(images){
  const entry=validate(images)
  if(!entry||!globalThis.crypto?.randomUUID)return null
  const key=crypto.randomUUID(),token=currentOwner()
  remember(key,entry)
  if(token!==null){
    writing=writing.then(()=>persist(key,token,entry)).catch(()=>{/* 私密窗口或配额不足时仍可预览。 */})
  }
  return key
}

export async function readVisuals(key){
  if(typeof key!=='string'||!/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/.test(key))return null
  const token=currentOwner()
  const hit=memory.get(key)
  if(hit)return hit.images
  if(token===null)return null
  try{
    await writing
    const {cache,url}=await cacheEntry(key,token)
    const response=await cache.match(url,{ignoreSearch:true})
    const entry=response&&validate(await response.json())
    if(!entry||token!==currentOwner())return null
    remember(key,entry)
    return entry.images
  }catch{return null}
}
