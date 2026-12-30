import test from 'node:test'
import assert from 'node:assert/strict'
import {fileDetails,useWorkspaceFiles} from '../src/assistant-workspace-files.js'

const dir=(path,...items)=>({kind:'folder',path,directory:'/工作区/'+path,items})
const entry=(path,folder=false)=>({path,name:path.split('/').at(-1),version:'1',folder})
const root=dir('',entry('甲',true),entry('乙',true),entry('同名.txt'))
const child=dir('甲',entry('甲/空目录',true),entry('甲/同名.txt'))
const paths=files=>files.columns.value.map(column=>column.path)

test('单击只选中，打开目录才加载右栏，切换布局保留已打开的路径，打开兄弟目录替换右栏',async()=>{
  const calls=[]
  const files=useWorkspaceFiles(async path=>{
    calls.push(path)
    return path==='甲'?child:dir(path)
  })
  files.showFolder(root)
  assert.equal(files.view.value,'list')
  files.setView('columns')
  files.select(root.items[0])
  assert.equal(files.selected.value.fullPath,'hscredit-ai-workspace/甲')
  assert.deepEqual(calls,[])
  await files.openPath('甲')
  await files.openPath('甲/空目录')
  assert.deepEqual(calls,['甲','甲/空目录'])
  assert.deepEqual(paths(files),['','甲','甲/空目录'])
  assert.equal(files.items.value.length,0)
  assert.deepEqual(files.columns.value.map(column=>column.opened),['甲','甲/空目录',undefined])
  files.setView('icons')
  assert.deepEqual(paths(files),['甲/空目录'])
  files.setView('columns')
  files.select(root.items[1])
  assert.deepEqual(paths(files),['','甲','甲/空目录'])
  assert.equal(files.selected.value.fullPath,'hscredit-ai-workspace/乙')
  await files.openPath('乙')
  assert.deepEqual(paths(files),['','乙'])
  assert.equal(files.columns.value[0].opened,'乙')
  assert.deepEqual(calls,['甲','甲/空目录','乙'])
})

test('筛选仅作用于当前目录，保存只更新同路径文件及选中信息，打开左栏文件时回到对应的父目录',async()=>{
  const files=useWorkspaceFiles(async path=>({...entry(path),kind:'text'}))
  files.showFolder(root)
  files.showFolder(child)
  files.setView('columns')
  files.filter.value=' TXT '
  assert.deepEqual(files.columns.value.map(col=>col.items.length),[3,1])
  await files.openPath('甲/同名.txt')
  files.updateEntry({...entry('甲/同名.txt'),version:'2',size:85})
  assert.equal(files.selected.value.size,85)
  assert.equal(files.columns.value[0].items[2].version,'1')
  assert.equal(files.items.value[0].version,'2')
  files.setView('list')
  assert.deepEqual(paths(files),['甲'])
  assert.equal(files.selected.value.fullPath,'hscredit-ai-workspace/甲/同名.txt')
  files.setView('columns')
  await files.openPath('同名.txt')
  assert.deepEqual(paths(files),[''])
  assert.equal(files.selected.value.fullPath,'hscredit-ai-workspace/同名.txt')
  assert.equal(files.filter.value,'')
  files.showFolder(root)
  assert.equal(files.selected.value,null)
})

test('旧的树形偏好迁移为分栏，存储不可用仍能切换，目录已变成文件时保留原路径',async t=>{
  let stored='未知'
  globalThis.window={localStorage:{getItem:()=>stored,setItem:(_,value)=>{stored=value}}}
  t.after(()=>{delete globalThis.window})
  const files=useWorkspaceFiles(async()=>({kind:'text'}))
  assert.equal(files.view.value,'list')
  stored='tree'
  assert.equal(useWorkspaceFiles().view.value,'columns')
  files.setView('columns')
  assert.equal(stored,'columns')
  files.showFolder(root)
  await assert.rejects(files.openPath('甲','',true),/刷新/)
  assert.deepEqual(paths(files),[''])
  window.localStorage.setItem=()=>{throw Error('禁止写入')}
  files.setView('icons')
  assert.equal(files.view.value,'icons')
})

test('元信息区分目录、无扩展名和零字节文件，缺失创建时间用横线，真实路径仅用于目录交接',()=>{
  const files=useWorkspaceFiles()
  const row={...entry('统计.Xlsx'),created:null,modified:new Date(2026,11,30,3,4,5).toISOString(),size:2048}
  files.showFolder({...root,directory:'D:\\项目\\工作区'})
  files.select(row)
  assert.equal(files.selected.value.fullPath,'hscredit-ai-workspace/统计.Xlsx')
  assert.equal(files.folder.value.directory,'D:\\项目\\工作区')
  assert.equal(files.columns.value[0].displayPath,'hscredit-ai-workspace')
  files.select(entry('子目录/hscredit-ai-workspace/数据.csv'))
  assert.equal(files.selected.value.fullPath,'hscredit-ai-workspace/子目录/hscredit-ai-workspace/数据.csv')
  const info=fileDetails(row)
  assert.equal(info.type,'XLSX 文件')
  assert.equal(info.created,'—')
  assert.equal(info.modified,'2026-12-30 03:04:05')
  assert.equal(info.size,'2.0 KiB')
  assert.equal(fileDetails({name:'空文件',size:0}).size,'0 B')
  assert.equal(fileDetails({name:'.env'}).type,'文件')
  assert.equal(fileDetails({folder:true,name:'目录.txt',size:4096}).size,'—')
  assert.equal(fileDetails({folder:true,name:'目录.txt'}).type,'文件夹')
})

test('多工作表切换只向预览接口传工作表名，选中信息不保留表格数据，失败不影响当前路径',async()=>{
  const book=entry('甲/工作簿.xlsx')
  const files=useWorkspaceFiles(async(path,sheet)=>{
    assert.equal(path,book.path)
    if(sheet==='不存在')throw new Error('工作表已变化')
    return {...book,sheet,kind:'sheet',rows:[[sheet]]}
  })
  files.showFolder(root)
  files.showFolder(dir('甲',book))
  files.setView('columns')
  assert.deepEqual((await files.openPath(book.path,'第二页')).rows,[['第二页']])
  assert.equal(files.selected.value.rows,undefined)
  await assert.rejects(files.openPath(book.path,'不存在'),/工作表已变化/)
  assert.equal(files.selected.value.fullPath,'hscredit-ai-workspace/甲/工作簿.xlsx')
  assert.deepEqual(paths(files),['','甲'])
})
