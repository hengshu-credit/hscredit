import {computed,ref,shallowReactive,shallowRef} from 'vue'

const key='hscredit-workspace-files-view'
const views=['list','icons','tree']

// 文件窗口与原生文件页各自记住布局。路径、文件名与目录内容只保存在当前窗口内。
export function useWorkspaceFiles(read){
  const folder=shallowRef(null),filter=ref(''),view=ref('list')
  const branches=shallowReactive(new Map())
  try{
    const saved=window.localStorage.getItem(key)
    if(views.includes(saved))view.value=saved
  }catch{/* 浏览器禁用存储时使用列表。 */}
  function setView(value){
    if(!views.includes(value))return
    view.value=value
    try{window.localStorage.setItem(key,value)}catch{/* 当前窗口仍能切换。 */}
  }
  function showFolder(row){
    folder.value=row
    filter.value=''
    branches.clear()
  }
  async function toggle(path){
    if(branches.has(path)){
      for(const name of branches.keys())if(name===path||name.startsWith(path+'/'))branches.delete(name)
      return
    }
    const result=await read(path)
    if(result.kind!=='folder')throw new Error('目录已变化，请刷新文件。')
    branches.set(path,result.items)
  }
  function updateEntry(saved){
    const parent=saved.path.split('/').slice(0,-1).join('/')
    const replace=rows=>rows.map(row=>row.path===saved.path?saved:row)
    if(folder.value.path===parent)folder.value={...folder.value,items:replace(folder.value.items)}
    else if(branches.has(parent))branches.set(parent,replace(branches.get(parent)))
  }
  const items=computed(()=>{
    const query=filter.value.trim().toLowerCase(),rows=[]
    // 只筛选已加载的目录。保留匹配项的祖先，允许从结果直接折叠。
    function append(entries,depth){
      for(const row of entries){
        const children=view.value==='tree'?branches.get(row.path):undefined
        const at=rows.length
        rows.push({...row,depth,expanded:!!children,empty:children?.length===0})
        if(children)append(children,depth+1)
        if(rows.length===at+1&&!row.name.toLowerCase().includes(query))rows.pop()
      }
    }
    append(folder.value?.items||[],0)
    return rows
  })
  return {folder,filter,view,items,showFolder,setView,toggle,updateEntry}
}
