import assert from 'node:assert/strict'
import {linkSync,mkdtempSync,mkdirSync,realpathSync,rmSync,statSync,symlinkSync,utimesSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join,parse,sep} from 'node:path'
import test from 'node:test'
import {apply} from '../../hscredit/resources/assistant/plugin/index.js'

async function fileInfoRoute(config){
  const routes=[]
  await apply({
    provide(){},on(){},
    inject(keys,register){
      if(keys.includes('connection'))register({connection:{fetch:{register:route=>routes.push(route)}}})
    },
  },config)
  return routes.find(row=>row.path==='/api/hscredit/file-info')
}

async function fixture(t){
  const temp=mkdtempSync(join(tmpdir(),'hscredit-file-info-'))
  t.after(()=>rmSync(temp,{recursive:true,force:true}))
  const root=join(realpathSync.native(temp),'工作区')
  const folder=join(root,'报表')
  mkdirSync(folder,{recursive:true})
  const file=join(folder,'概况.txt')
  writeFileSync(file,'内容保密')
  utimesSync(file,1600000000,1600000000)
  const cwd=process.cwd()
  let route
  try{
    process.chdir(root)
    route=await fileInfoRoute({referenced:['hscredit_profile']})
  }finally{
    process.chdir(cwd)
  }
  assert.ok(route,'公共工作台应提供文件属性查询')
  assert.deepEqual(route.methods,['POST'])
  assert.equal(route.requestBody,'buffered')
  function request(paths,signal){
    const body=typeof paths==='string'?paths:JSON.stringify({paths})
    return route.fetch(new Request('http://127.0.0.1'+route.path,{method:'POST',body,signal}))
  }
  return {request,root,folder,file,temp}
}

test('原生文件属性批量返回时间、大小与原路径，保留混合分隔符，失效项跳过',async t=>{
  const {request,root,folder,file}=await fixture(t)
  const raw=folder+'/概况.txt'
  const response=await request([folder,join(root,'已移走.txt'),null,raw])
  assert.equal(response.status,200)
  assert.equal(response.headers.get('cache-control'),'no-store')
  const expected=(path,folder)=>{
    const stat=statSync(path)
    return {path,created:stat.birthtimeMs>0?stat.birthtime.toISOString():null,
      modified:stat.mtime.toISOString(),folder,size:folder?null:stat.size}
  }
  assert.deepEqual(await response.json(),{items:[expected(folder,true),expected(raw,false)]})
  assert.equal(statSync(file).size,12)
})

test('拒绝目录外、相对路径、父级链接、硬链接和备用数据流',async t=>{
  const {request,root,folder,file,temp}=await fixture(t)
  const outside=join(temp,'工作区外')
  mkdirSync(outside)
  const secret=join(outside,'保密.txt')
  writeFileSync(secret,'仅在目录外')
  const hardlink=join(root,'硬链接.txt')
  linkSync(secret,hardlink)
  const link=join(root,'目录链接')
  symlinkSync(outside,link,process.platform==='win32'?'junction':'dir')
  const blocked=[secret,root+sep+'..'+sep+'工作区外/保密.txt','报表/概况.txt',hardlink,
    link,join(link,'保密.txt'),folder+'/../报表/概况.txt',file+'::$DATA',file+'\0',file+'/下级']
  if(process.platform==='win32'){
    blocked.push(file.slice(parse(file).root.length-1))
  }else{
    const local=join(root,'文件链接')
    symlinkSync(file,local)
    blocked.push(local)
  }
  const response=await request([...blocked,file])
  assert.deepEqual((await response.json()).items.map(row=>row.path),[file])
})

test('未开放公共工作区的旧版快照不注册文件属性接口',async()=>{
  assert.equal(await fileInfoRoute({bound:true,referenced:[]}),undefined)
})

test('文件属性每次最多 128 项，拒绝无效请求，支持中止',async t=>{
  const {request,file}=await fixture(t)
  for(const invalid of ['{','null','{}',null,Array(129).fill(file)]){
    const response=await request(invalid)
    assert.ok(!response.ok)
    assert.equal(response.headers.get('cache-control'),'no-store')
  }
  assert.deepEqual(await (await request([])).json(),{items:[]})
  assert.equal((await request(Array(128).fill(file))).status,200)
  const controller=new AbortController()
  controller.abort()
  await assert.rejects(request([file],controller.signal),{name:'AbortError'})
})
