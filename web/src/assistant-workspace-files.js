import {computed,ref,shallowRef} from 'vue'

const key='hscredit-workspace-files-view'
const views=['list','icons','columns']
const parent=path=>path.split('/').slice(0,-1).join('/')

export {fileDetails} from '../../hscredit/resources/assistant/plugin/file-views.js'

// 每次只保留已打开路径上的目录。切换视图不会重新读取文件或替换编辑器。
export function useWorkspaceFiles(read){
  const trail=shallowRef([]),filter=ref(''),view=ref('list'),selected=shallowRef(null)
  const folder=computed(()=>trail.value.at(-1)||null)
  try{
    const saved=window.localStorage.getItem(key)
    if(saved==='tree')setView('columns')
    else if(views.includes(saved))view.value=saved
  }catch{/* 浏览器禁用存储时使用列表。 */}
  function setView(value){
    if(!views.includes(value))return
    view.value=value
    if(value!=='columns'&&selected.value&&parent(selected.value.path)!==folder.value?.path)selected.value=null
    try{window.localStorage.setItem(key,value)}catch{/* 当前窗口仍能切换。 */}
  }
  function select({path,name,folder,size,created,modified}){
    const directory=trail.value.find(col=>col.path===parent(path))?.directory
    if(!directory)return
    const separator=directory.startsWith('/')?'/':'\\'
    const fullPath=directory+(directory.endsWith(separator)?'':separator)+name
    selected.value={path,name,folder,size,created,modified,fullPath}
  }
  function ancestors(path){
    const index=trail.value.findIndex(col=>col.path===parent(path))
    return trail.value.slice(0,index+1)
  }
  function showFolder(row){
    trail.value=row?[...(row.path?ancestors(row.path):[]),row]:[]
    filter.value=''
    selected.value=null
  }
  async function openPath(path='',sheet='',expectedFolder){
    const row=await read(path,sheet)
    const isFolder=row.kind==='folder'
    if(expectedFolder!==undefined&&isFolder!==expectedFolder)throw new Error('文件或目录已变化，请刷新文件。')
    if(isFolder)showFolder(row)
    else{
      // 从左栏打开文件时，预览、新建和上传均属于该文件的父目录。
      if(folder.value?.path!==parent(path)){
        trail.value=ancestors(path)
        filter.value=''
      }
      select(row)
    }
    return row
  }
  function updateEntry(saved){
    trail.value=trail.value.map(col=>col.path!==parent(saved.path)?col:
      {...col,items:col.items.map(item=>item.path===saved.path?saved:item)})
    if(selected.value?.path===saved.path)select(saved)
  }
  const items=computed(()=>{
    const query=filter.value.trim().toLowerCase()
    const entries=folder.value?.items||[]
    return query?entries.filter(row=>row.name.toLowerCase().includes(query)):entries
  })
  const columns=computed(()=>{
    const shown=view.value==='columns'?trail.value:trail.value.slice(-1)
    return shown.map((col,index)=>({
      ...col,opened:shown[index+1]?.path,items:index===shown.length-1?items.value:col.items,
    }))
  })
  return {folder,filter,view,items,columns,selected,select,showFolder,setView,openPath,updateEntry}
}
