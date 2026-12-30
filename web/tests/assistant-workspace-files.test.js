import test from 'node:test'
import assert from 'node:assert/strict'
import {useWorkspaceFiles} from '../src/assistant-workspace-files.js'

const dir=(path,...items)=>({kind:'folder',path,items})
const entry=(path,folder=false)=>({path,name:path.split('/').at(-1),version:'1',folder})
const root=dir('',entry('甲',true),entry('乙',true),entry('同名.txt'))
const child=dir('甲',entry('甲/空目录',true),entry('甲/同名.txt'))
const paths=files=>files.items.value.map(row=>[row.path,row.depth])

test('列表和图标仅显示当前目录，树按需展开与折叠，切换视图保留展开层级',async()=>{
  const calls=[]
  const files=useWorkspaceFiles(async path=>{
    calls.push(path)
    return path==='甲'?child:dir(path)
  })
  files.showFolder(root)
  assert.equal(files.view.value,'list')
  files.setView('tree')
  assert.deepEqual(calls,[])
  await files.toggle('甲')
  await files.toggle('甲/空目录')
  assert.deepEqual(calls,['甲','甲/空目录'])
  assert.equal(files.items.value[1].empty,true)
  files.setView('icons')
  assert.deepEqual(paths(files),[['甲',0],['乙',0],['同名.txt',0]])
  files.setView('tree')
  assert.deepEqual(paths(files),[['甲',0],['甲/空目录',1],['甲/同名.txt',1],['乙',0],['同名.txt',0]])
  await files.toggle('甲')
  assert.equal(files.items.value.length,3)
  await files.toggle('甲')
  assert.equal(files.items.value[1].expanded,false)
  assert.deepEqual(calls,['甲','甲/空目录','甲'])
})

test('按已展开项筛选保留父路径，保存只更新同路径文件版本，刷新和进入目录清除旧层级',async()=>{
  const files=useWorkspaceFiles(async()=>child)
  files.showFolder(root)
  files.setView('tree')
  await files.toggle('甲')
  files.filter.value=' TXT '
  assert.deepEqual(paths(files),[['甲',0],['甲/同名.txt',1],['同名.txt',0]])
  files.updateEntry({...entry('甲/同名.txt'),version:'2'})
  assert.deepEqual(files.items.value.map(row=>row.version),['1','2','1'])
  files.showFolder(root)
  assert.equal(files.filter.value,'')
  assert.equal(files.items.value[0].expanded,false)
  files.showFolder(child)
  assert.deepEqual(paths(files),[['甲/空目录',0],['甲/同名.txt',0]])
})

test('只记忆允许的视图值，存储不可用仍能切换，目录已变成文件时不展开',async t=>{
  let stored='未知'
  globalThis.window={localStorage:{getItem:()=>stored,setItem:(_,value)=>{stored=value}}}
  t.after(()=>{delete globalThis.window})
  const files=useWorkspaceFiles(async()=>({kind:'text'}))
  assert.equal(files.view.value,'list')
  files.setView('tree')
  assert.equal(useWorkspaceFiles().view.value,'tree')
  files.showFolder(root)
  await assert.rejects(files.toggle('甲'),/刷新/)
  assert.equal(files.items.value[0].expanded,false)
  window.localStorage.setItem=()=>{throw Error('禁止写入')}
  files.setView('icons')
  assert.equal(files.view.value,'icons')
})
