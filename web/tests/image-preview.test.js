import assert from 'node:assert/strict'
import {test} from 'node:test'
import {effectScope,nextTick,ref} from 'vue'
import {copyPreviewImage,imageBounds,imageFilename,moveImage,thumbnailOffset} from '../src/image-preview.js'
import {horizontalWindow} from '../src/preview-window.js'

const frame={width:800,height:600}
const image={width:2000,height:800}
const bounds=imageBounds(image,frame,0)
const original={x:0,y:0,scale:1}

test('缩略图保持可见项位置，从非首张打开、跨屏和缩放窗口时只渲染附近图片',()=>{
  assert.equal(thumbnailOffset(5,80,128,800,200),200)
  assert.equal(thumbnailOffset(1,2,128,800,0),0)
  for(const width of [246,375,1280,3530]){
    const step=width<440?96:128
    for(const index of [0,1,89,888,1999]){
      const left=thumbnailOffset(index,2000,step,width,8000)
      assert(left>=0&&left+width<=2000*step)
      assert(index*step>=left&&(index+1)*step<=left+width)
      const {start,end}=horizontalWindow(2000,left,width,step,1)
      assert(start>=0&&end<=2000&&start<=index&&end>index)
      assert(end-start<=Math.ceil(width/step)+3)
    }
  }
})

test('按旋转后的宽高完整显示横图、竖图、超宽树图，小图不拉伸',()=>{
  assert.equal(bounds.fit,0.4)
  for(const angle of [-90,90,270]){
    const rotated=imageBounds(image,frame,angle)
    assert.equal(rotated.fit,0.3)
    assert.equal(rotated.width,800)
    assert.equal(rotated.height,2000)
  }
  assert.deepEqual(imageBounds(image,frame,180),bounds)
  assert.equal(imageBounds({width:100,height:50},frame,0).fit,1)
  const tree=imageBounds({width:40000,height:300},frame,0)
  assert.equal(tree.fit,0.02)
  assert.equal(moveImage(original,tree,frame,tree.fit).scale,tree.fit)
})

test('指针下的像素在缩放前后位置相同，拖动按屏幕像素移动，缩放与平移都有边界',()=>{
  const anchor={x:100,y:-75}
  const shifted=moveImage(original,bounds,frame,1,undefined,{x:25,y:15})
  assert.deepEqual(shifted,{scale:1,x:25,y:15})
  const enlarged=moveImage(shifted,bounds,frame,2,anchor)
  assert.deepEqual(enlarged,{scale:2,x:-50,y:105})
  assert.deepEqual(moveImage(enlarged,bounds,frame,1,anchor),shifted)
  assert.equal(moveImage(original,bounds,frame,0).scale,0.1)
  assert.equal(moveImage(original,bounds,frame,100).scale,16)
  const edge=moveImage(original,bounds,frame,1,undefined,{x:5000,y:-5000})
  assert(edge.x-image.width/2<frame.width/2)
  assert(edge.y+image.height/2>-frame.height/2)
})

test('下载保留独立文件的原名，工作表图片按媒体类型使用正确后缀',()=>{
  assert.equal(imageFilename({file:'实测图.jpeg'},'image/jpeg'),'实测图.jpeg')
  for(const [type,ext] of [['image/jpeg','jpg'],['image/gif','gif'],['image/png','png'],['image/webp','webp']]){
    assert.equal(imageFilename({title:'客户/分组 · 图 1'},type),'客户-分组 · 图 1.'+ext)
  }
})

test('一键复制直接复用 PNG，其他图片在用户点击时发起写入并按原始尺寸转码',async t=>{
  const writes=[]
  globalThis.ClipboardItem=class {constructor(data){this.data=data}}
  navigator.clipboard={write:([item])=>{writes.push(item.data);return item.data['image/png']}}
  t.after(()=>{delete globalThis.ClipboardItem;delete navigator.clipboard;delete globalThis.document})
  const png=new Blob(['原图'],{type:'image/png'})
  await copyPreviewImage(png)
  assert.deepEqual(Object.keys(writes[0]),['image/png'])
  assert.equal(writes[0]['image/png'],png)

  const img={naturalWidth:2376,naturalHeight:1187,width:475,height:237}
  let finish,draw
  const canvas={
    getContext:()=>({drawImage:(...args)=>{draw=args}}),
    toBlob(cb,type){assert.equal(type,'image/png');finish=cb},
  }
  globalThis.document={createElement:name=>{assert.equal(name,'canvas');return canvas}}
  const pending=copyPreviewImage(new Blob(['图片'],{type:'image/jpeg'}),img)
  assert.equal(writes.length,2)
  assert.deepEqual([canvas.width,canvas.height],[2376,1187])
  assert.deepEqual(draw,[img,0,0])
  finish(png)
  await pending
  assert.equal(await writes[1]['image/png'],png)

  navigator.clipboard.write=()=>Promise.reject(new DOMException('拒绝','NotAllowedError'))
  await assert.rejects(copyPreviewImage(png),/未允许写入剪贴板/)
  delete navigator.clipboard
  await assert.rejects(copyPreviewImage(png),/不支持复制图片/)
})

test('图集按需鉴权加载，跳过过期响应，重试与关闭只释放自身持有的图片',async t=>{
  globalThis.location={hash:''}
  globalThis.sessionStorage={getItem:()=> '测试令牌'}
  const requests=[],released=[],scope=effectScope()
  t.after(()=>{scope.stop();delete globalThis.location;delete globalThis.sessionStorage})
  t.mock.method(globalThis,'fetch',(url,options)=>new Promise(resolve=>requests.push({url,options,resolve})))
  t.mock.method(URL,'revokeObjectURL',src=>released.push(src))
  t.mock.method(URL,'createObjectURL',blob=>'blob:'+blob.size)
  const {chartImages,useImage}=await import('../src/use-image.js')
  const images=chartImages('abc',[{file:'a.png',title:'一'},{file:'b #.png',title:'二'}],v=>'图'+v)
  assert.equal(images[1].title,'图二')
  const thumbnail={src:'blob:原图',path:images[0].path}
  const key=ref(thumbnail.path)
  const {image,error,retry}=scope.run(()=>useImage(()=>key.value,thumbnail))
  assert.equal(image.value,thumbnail)
  assert.equal(requests.length,0)
  key.value=images[1].path
  await nextTick()
  assert.equal(requests[0].url,'/api/jobs/abc/files/b%20%23.png')
  assert.equal(requests[0].options.headers.Authorization,'Bearer 测试令牌')
  key.value='/jobs/abc/workbooks/表.xlsx/images/6?sheet=分析'
  await nextTick()
  assert(requests[0].options.signal.aborted)
  const settle=()=>new Promise(resolve=>setImmediate(resolve))
  requests[1].resolve(Response.json({detail:'读取失败'},{status:503}))
  await settle()
  assert.equal(error.value,'读取失败')
  retry()
  await nextTick()
  requests[2].resolve(new Response('abcd',{headers:{'Content-Type':'image/png'}}))
  await settle()
  requests[0].resolve(new Response('过期图片'))
  await settle()
  assert.equal(error.value,'')
  assert.equal(image.value.type,'image/png')
  assert.equal(await image.value.blob.text(),'abcd')
  assert.equal(image.value.src,'blob:4')
  assert.deepEqual(released,[])
  scope.stop()
  assert.deepEqual(released,['blob:4'])
})

test('缩略图复用首图，限制并发并在跳转和收起时取消离屏请求、释放小图',async t=>{
  globalThis.location={hash:''}
  globalThis.sessionStorage={getItem:()=> '测试令牌'}
  const requests=[],released=[],scope=effectScope()
  t.after(()=>{scope.stop();delete globalThis.location;delete globalThis.sessionStorage})
  t.mock.method(globalThis,'fetch',(url,options)=>new Promise(resolve=>requests.push({url,options,resolve})))
  t.mock.method(URL,'createObjectURL',blob=>'blob:'+blob.size)
  t.mock.method(URL,'revokeObjectURL',src=>released.push(src))
  const {useThumbnails}=await import('../src/use-image.js')
  const thumbnail={path:'/0',src:'blob:已有'}
  const book='/jobs/abc/workbooks/表.xlsx/images/1?sheet=甲%26乙'
  const paths=ref(['/0',book,'/2','/3','/4','/5'])
  const source=scope.run(()=>useThumbnails(paths,thumbnail))
  assert.equal(source('/0'),thumbnail.src)
  assert.equal(requests.length,3)
  assert.equal(requests[0].url,'/api'+book+'&thumbnail=true')
  assert.equal(requests[1].url,'/api/2?thumbnail=true')
  assert.equal(requests[1].options.headers.Authorization,'Bearer 测试令牌')
  const settle=()=>new Promise(resolve=>setImmediate(resolve))
  requests[0].resolve(new Response('abc'))
  await settle()
  assert.equal(source(book),'blob:3')
  assert.equal(requests[3].url,'/api/4?thumbnail=true')
  paths.value=['/3','/4','/999']
  await nextTick()
  assert.deepEqual(released,['blob:3'])
  assert(requests[1].options.signal.aborted)
  assert(!requests[2].options.signal.aborted)
  assert.equal(requests.length,5)
  assert.equal(requests[4].url,'/api/999?thumbnail=true')
  requests[1].resolve(new Response('过期'))
  requests[2].resolve(new Response('',{status:404}))
  requests[4].resolve(new Response('abcd'))
  await settle()
  assert.equal(source('/2'),undefined)
  assert.equal(source('/3'),null)
  assert.equal(source('/999'),'blob:4')
  scope.stop()
  assert(requests[3].options.signal.aborted)
  assert.deepEqual(released,['blob:3','blob:4'])
})
