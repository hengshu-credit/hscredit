import assert from 'node:assert/strict'
import {linkSync,mkdirSync,mkdtempSync,realpathSync,rmSync,symlinkSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join,sep} from 'node:path'
import test from 'node:test'
import {resolveWorkspacePath} from '../../hscredit/resources/assistant/workspace-path.mjs'

function fixture(t){
  const dir=mkdtempSync(join(tmpdir(),'hscredit-path-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const root=join(realpathSync.native(dir),'hscredit-ai-workspace')
  const cwd=join(root,'业务 目录')
  const outside=root+'-extra'
  mkdirSync(cwd,{recursive:true})
  mkdirSync(outside)
  writeFileSync(join(outside,'外部.txt'),'外部')
  writeFileSync(join(root,'普通.txt'),'内部')
  return {root,cwd,outside}
}

test('工作区内的相对路径与绝对路径映射到真实位置，支持正常返回上级和新建子目录',t=>{
  const {root,cwd}=fixture(t)
  assert.equal(resolveWorkspacePath(root,'.'),root)
  assert.equal(resolveWorkspacePath(root,cwd),cwd)
  assert.equal(resolveWorkspacePath(root,'../普通.txt',cwd),join(root,'普通.txt'))
  assert.equal(resolveWorkspacePath(root,'./业务 目录/../普通.txt'),join(root,'普通.txt'))
  assert.equal(resolveWorkspacePath(root,cwd+'/待建/报告.xlsx'),join(cwd,'待建','报告.xlsx'))
  assert.equal(resolveWorkspacePath(root,'报告.xlsx','业务 目录'),join(cwd,'报告.xlsx'))
  assert.equal(resolveWorkspacePath(root,'..属于名称'),join(root,'..属于名称'))
})

test('部署根目录的上级被换成目录链接后也不能继续访问',t=>{
  const {root,cwd,outside}=fixture(t)
  const alias=join(outside,'旧路径')
  symlinkSync(root,alias,process.platform==='win32'?'junction':'dir')
  assert.throws(()=>resolveWorkspacePath(join(alias,'业务 目录'),'文件.txt'),/工作区/)
  assert.equal(resolveWorkspacePath(cwd,'文件.txt'),join(cwd,'文件.txt'))
})

test('区外目录、伪造前缀、盘符相对、设备名、备用流和用户目录都不能成为文件目标',t=>{
  const {root,cwd,outside}=fixture(t)
  for(const path of ['',null,0,'\0','../文件.txt','./../文件.txt',outside,join(outside,'外部.txt'),
    root+'/../hscredit-ai-workspace/普通.txt','缺失目录/../普通.txt','普通.txt/子文件',
    '~','~/配置','file:///etc/hosts','C:temp.txt','C:\\Windows\\system.ini','\\\\server\\share\\文件',
    '\\\\?\\C:\\temp','\\\\.\\NUL','普通.txt:附加数据','NUL','CON.txt','lpt1','com1.txt','.. /文件']){
    assert.throws(()=>resolveWorkspacePath(root,path),/工作区/,String(path))
  }
  for(const base of [outside,join(cwd,'不存在'),join(root,'普通.txt')]){
    assert.throws(()=>resolveWorkspacePath(root,'新文件.txt',base),/工作区/)
  }
})

test('拒绝内外目录链接、返回上级前的链接、硬链接，以及已解析后再被调换的父目录',t=>{
  const {root,cwd,outside}=fixture(t)
  const linkType=process.platform==='win32'?'junction':'dir'
  const hard=join(root,'硬链接.txt')
  linkSync(join(outside,'外部.txt'),hard)
  symlinkSync(outside,join(root,'越界'),linkType)
  symlinkSync(cwd,join(root,'别名'),linkType)
  for(const path of [hard,'越界','越界/外部.txt','越界/新建.txt','别名/普通.txt','越界/../普通.txt']){
    assert.throws(()=>resolveWorkspacePath(root,path),/工作区/)
  }
  const pending=resolveWorkspacePath(root,'稍后变更'+sep+'新建.txt')
  symlinkSync(outside,join(root,'稍后变更'),linkType)
  assert.throws(()=>resolveWorkspacePath(root,pending),/工作区/)
  assert.throws(()=>resolveWorkspacePath(join(root,'越界'),'外部.txt'),/工作区/)
  if(process.platform!=='win32'){
    symlinkSync(join(outside,'不存在'),join(root,'失效链接'))
    assert.throws(()=>resolveWorkspacePath(root,'失效链接'),/工作区/)
  }
})
