import assert from 'node:assert/strict'
import {mkdtempSync,mkdirSync,realpathSync,rmSync,symlinkSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import test from 'node:test'
import {workspaceSearch} from '../../hscredit/resources/assistant/workspace-search.mjs'

function fixture(t){
  const dir=mkdtempSync(join(tmpdir(),'hscredit-search-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const home=realpathSync.native(dir),root=join(home,'文档')
  mkdirSync(root)
  const elsewhere=join(home,'其他目录')
  mkdirSync(elsewhere)
  symlinkSync(elsewhere,join(root,'链接'),process.platform==='win32'?'junction':'dir')
  writeFileSync(join(root,'资料.txt'),'工作区')
  const spec={cwd:root,argv:['/mock/rg','--no-config'],stdio:{stdout:'pipe'},signal:AbortSignal.timeout(30000),graceMs:1000}
  const run=(...args)=>workspaceSearch({...spec,argv:[...spec.argv,...args]},root)
  return {spec,root,elsewhere,run}
}

test('搜索仅接受 DSH 的文件清单和正则检索参数，保留上游流、超时与目录边界',t=>{
  const {spec,root,run}=fixture(t)
  for(const args of [
    ['--files','--null','--path-separator=/','--glob=!.git','--sort=path'],
    ['--files','--glob=*.txt','--sort=modified','--no-ignore','--hidden'],
    ['--json','--regexp=工作区','--glob=*.txt','--','资料.txt'],
  ]){
    const safe=run(...args)
    assert.equal(safe.argv[0],process.execPath)
    assert.ok(!safe.argv.includes('/mock/rg'))
    assert.equal(safe.cwd,root)
    assert.equal(safe.stdio,spec.stdio)
    assert.equal(safe.signal,spec.signal)
  }
  assert.equal(workspaceSearch({...spec,argv:['other']},root),undefined)
})

test('搜索禁止越界起点、链接、附加搜索根和任意程序参数',t=>{
  const {spec,root,elsewhere,run}=fixture(t)
  for(const args of [
    ['--files','--','..'],['--json','--regexp=x','--',elsewhere],
    ['--files','--','链接'],['--files','--','.','../其他目录'],
    ['--files','--follow'],['--files','--ignore-file=../其他目录/忽略'],
    ['--json','--regexp=x','--pre=外部命令'],['--json','--file=../其他目录/正则'],
  ])assert.throws(()=>run(...args),/工作区/)
  assert.throws(()=>workspaceSearch({...spec,cwd:elsewhere,argv:[...spec.argv,'--files']},root),/工作区/)
})
