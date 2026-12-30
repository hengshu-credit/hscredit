import {normalizeBinningJson,normalizeSplits} from './binning-input.js'

// 与单轴手工分箱共用缺失标记解析。空白字符串只在数值切点中表示缺失。
function splitArray(text,categorical){
  let parsed
  try{parsed=JSON.parse(normalizeBinningJson(text,'user_splits'))}
  catch{throw Error(categorical?'请输入有效的类别组 JSON':'请填写有效的切点数组，如 [28, 36]')}
  if(!Array.isArray(parsed))throw Error(categorical?'请使用嵌套数组填写类别组':'请输入数值切点数组')
  return normalizeSplits(parsed,categorical?'类别组':'分裂阈值')
}

// 老任务中的缺失分裂仍可回放。在多叉树表单中将它显示为手动输入的 [null]。
export function treeSplitChoice(row,mode){
  return mode==='multiway'&&row.splitMode==='missing'?'manual':row.splitMode||'manual'
}

export function setTreeSplitInput(row,key,text){
  if(row.splitMode==='missing')row.splitMode='manual'
  row[key]=text
  // 输入过程可能经过空串和 []，不要据此覆盖用户选定的开关状态。
  if(row.missing!=='learn')row.missing='bins'
  row.missingBranch=null
}

function splitMarker(row,categorical){
  if(row.splitMode==='missing')return {separate:true,only:true}
  if(!['manual','thresholds'].includes(row.splitMode||'manual'))return null
  const text=categorical?row.categories:row.values
  if(!text?.trim().startsWith('['))return null
  let values
  try{values=splitArray(text,categorical)}catch{return null}
  if((!categorical&&!values.length)||(values.length===1&&values[0]===null))return {separate:true,only:true}
  if(categorical){
    const group=values.find(item=>Array.isArray(item)&&item.includes(null))
    if(!group)return null
    return {separate:group.length===1,clean:values.map(g=>g.filter(v=>v!==null)).filter(g=>g.length)}
  }
  const index=values.indexOf(null)
  if(index<0)return null
  return {separate:index===values.length-1,clean:values.filter(v=>v!==null)}
}

export function treeSeparation(row,categorical){
  const marker=splitMarker(row,categorical)
  return {enabled:marker?.separate??['bins','separate'].includes(row.missing),fixed:!!marker?.only}
}

export function setTreeSeparation(row,categorical,enabled){
  const marker=splitMarker(row,categorical)
  if(marker?.only)return
  if(marker&&marker.separate!==enabled){
    row[categorical?'categories':'values']=JSON.stringify(marker.clean)
  }
  row.missing=enabled?'bins':'learn'
  row.missingBranch=null
}

export function usesCategoryGroups(mode, field) {
  return mode === 'multiway' && field && (field.kind !== 'numeric' || /bool/i.test(field.dtype))
}

// 多叉树的两个附加操作沿用原有请求类型，在节点弹窗中归入相应的主选项。
export function splitModeGroup(choice) {
  if(choice==='thresholds')return 'manual'
  if(choice==='grow')return 'auto'
  return choice
}

// 旧草稿用模型的创建序号。保留原值用于回放，不能按大小猜测它是否为新编号。
export function restoreTreeRows(rows,legacy){
  return legacy?rows.map(row=>row.node==null?row:{...row,nativeNode:true}):rows
}

// 按稳定的调整行 ID 匹配已应用结果，拖动或删除行时不把其他行的编号带过来。
export function treeRowNumbers(rows,applied,editNodes){
  if(!editNodes?.length)return []
  const original=new Map(applied.map((row,index)=>[row.id,{row,numbers:editNodes[index]}]))
  return rows.map(row=>{
    const previous=original.get(row.id)
    if(previous&&previous.row.node===row.node&&previous.row.nativeNode===row.nativeNode)return previous.numbers
  })
}

// 图上的编号属于已应用的树。前面的操作一旦改动，后续节点可能重排或被移除。
export function beginTreeEdit(rows,applied,{action,node,split},editNodes) {
  const index=applied.length
  if(rows.length===index+1&&JSON.stringify(rows.slice(0,index))===JSON.stringify(applied)){
    const draft=rows[index]
    if(draft.action===action&&(draft.node==null||draft.node===node)){
      draft.node=node
      delete draft.nativeNode
      return draft.id
    }
  }
  if(JSON.stringify(rows)!==JSON.stringify(applied))return null
  const id=appendTreeEdit(rows,action,node)
  if(action==='split'&&split){
    // 从模型参数还原，图上的标题可能是字段别名，切点也可能已缩短。
    const row=rows.at(-1)
    Object.assign(row,treeEditRow({...split,action,node},id-1))
    if(split.missing_branch!=null||split.missing_separate){
      // 仅恢复与实际分裂吻合的手填标记。自动学到的分支不能变成下次的固定归属，
      // 尤其是最后一支，不能误写为代表独立缺失箱的末尾 null。
      const last=applied.findLast((item,i)=>(editNodes?.[i]?editNodes[i].current:item.node)===node)
      if(split.missing_branch!=null&&last?.action==='split'&&last.missing==='learn'&&
        (last.feature===split.feature||last.splitMode==='auto'||last.splitMode==='thresholds'))row.missing='learn'
      if(last?.feature===split.feature&&last.action==='split'&&(last.splitMode||'manual')==='manual'){
        const marker=splitMarker(last,!!split.category_groups)
        if(marker?.clean&&split.thresholds&&JSON.stringify(marker.clean)===row.values){
          const index=splitArray(last.values,false).indexOf(null)
          if(marker.separate?split.missing_separate:index===split.missing_branch)row.values=last.values
        }else if(marker?.clean&&split.category_groups&&!marker.separate){
          const groups=splitArray(last.categories,true)
          if(groups[split.missing_branch]?.includes(null)&&JSON.stringify(marker.clean)===row.categories)row.categories=last.categories
        }
      }
    }
  }
  return id
}

export function appendTreeEdit(rows,action,node=null) {
  const id=rows.reduce((highest,row)=>Math.max(highest,row.id),0)+1
  rows.push({id,action,node,splitMode:'manual',feature:'',values:'',categories:'',missing:'bins',missingBranch:null,grow:false})
  return id
}

// 同一节点可以连续重分裂。提示前一行的结果将被覆盖，仍允许按顺序回放历史。
export function treeEditNotices(rows,errors,numbers=[]){
  return rows.map((row,index)=>{
    if(errors[index])return errors[index]
    const next=rows[index+1]
    const target=numbers[index]?.step??row.node
    if(!next||errors[index+1]||target!==(numbers[index+1]?.step??next.node)||row.action!=='split'||next.action!=='split')return ''
    if(['thresholds','grow'].includes(next.splitMode))return ''
    return `第 ${index+2} 行将替换此分裂`
  })
}

export function treeEditFailure(message){
  const match=message?.match(/第\s*(\d+)\s*行手工调整(失败|缺少字段)[：:]\s*([\s\S]+)/)
  if(!match)return null
  return {index:Number(match[1])-1,message:match[2]==='缺少字段'?'缺少字段：'+match[3]:match[3]}
}

// 只沿用当前节点独立成箱的设置，不将拟合得出的合并序号带到新分裂。
export function nodeEditDraft(row,mode) {
  if(mode!=='multiway'||row.action!=='split')return row
  const draft={...row,missing:row.missing==='learn'?'learn':'bins',missingBranch:null,grow:false}
  if(row.splitMode==='missing')return {...draft,splitMode:'manual',values:'[null]',categories:'[null]'}
  if(row.missing==='separate'){
    if(row.values==='[]')draft.values='[null]'
    if(row.categories&&!splitMarker(draft,true)){
      try{draft.categories=JSON.stringify([...splitArray(row.categories,true),[null]])}
      catch{ /* 保留未完成的类别草稿。 */ }
    }
  }
  return draft
}

export function treeEditRow(edit, index) {
  if (edit.draft) return {...edit.draft}
  const multi = edit.thresholds || []
  const missingBranch = edit.missing_branch ?? null
  const missing = missingBranch != null ? 'branch' : edit.missing_separate == null ? 'default' : edit.missing_separate ? 'separate' : 'learn'
  const splitMode = edit.split_mode || (edit.threshold == null && !edit.thresholds && !edit.category_groups ? 'feature' : 'manual')
  return {
    id:index+1, node:edit.node, action:edit.action || 'split', splitMode, missing, missingBranch, grow:!!edit.grow,
    ...(edit.node_order==='native'?{nativeNode:true}:{}),
    ...(edit.missing_left?{missingLeftField:edit.feature}:{}),
    feature:edit.feature || '', values:edit.thresholds?JSON.stringify(multi):String(edit.threshold??''),
    categories:edit.category_groups ? JSON.stringify(edit.category_groups) : '',
  }
}

export function treeEditPayload(row, mode, fields) {
  if (!Number.isSafeInteger(row.node) || row.node < 0) throw Error('请输入非负整数节点编号')
  const edit = {action: row.action, node: row.node}
  if(mode==='multiway'&&row.nativeNode)edit.node_order='native'
  if (row.action === 'prune') return edit
  const choice = row.splitMode || 'manual'
  const multi = mode === 'multiway'
  const modes = multi ? ['manual','auto','feature','thresholds','grow','missing'] : ['manual','auto','feature','missing']
  if (!modes.includes(choice)) throw Error('请选择有效的分裂方式')
  if (multi && row.missingLeftField) throw Error('多叉树分裂方式不支持二叉树的缺失方向')
  if (choice !== 'manual') edit.split_mode = choice
  if (choice === 'grow') return edit
  if (multi && row.grow) edit.grow = true
  if (multi && choice !== 'missing') {
    if (row.missing === 'separate'||(row.missing==='bins'&&['feature','auto'].includes(choice))) edit.missing_separate = true
    if (row.missing === 'learn') edit.missing_separate = false
    if (row.missing === 'branch') {
      if (!Number.isSafeInteger(row.missingBranch) || row.missingBranch<0) throw Error('请填写从 0 开始的缺失分支序号')
      edit.missing_branch = row.missingBranch
    }
  }
  if (choice === 'auto') return edit
  const field = choice === 'thresholds' ? null : fields.find(field => field.name === row.feature)
  if (choice !== 'thresholds' && !field) throw Error('请从当前分析字段中选择分裂字段')
  if (choice === 'feature' || choice === 'missing') return {...edit,feature:field.name}
  if (usesCategoryGroups(mode, field)) {
    const groups=splitArray(row.categories,true)
    if(groups.length===1&&groups[0]===null){
      return {action:row.action,node:row.node,...(row.nativeNode?{node_order:'native'}:{}),split_mode:'missing',...(row.grow?{grow:true}:{}),feature:field.name}
    }
    if (!groups.length || groups.some(group => !Array.isArray(group) || !group.length)) {
      throw Error('请使用嵌套数组填写非空类别组')
    }
    if(groups.flat().includes(null)){
      // 显式类别标记决定缺失归属，不能再附带与独立缺失组相反的开关。
      if(row.missing==='learn')delete edit.missing_separate
    }else if(row.missing==='bins')edit.missing_separate=true
    return {...edit,feature:field.name,category_groups:groups}
  }
  const text=row.values.trim()
  let thresholds
  if(multi&&text.startsWith('[')){
    thresholds=splitArray(text,false)
  }else{
    // 旧草稿和粘贴的逗号列表仍可直接应用。
    const parts=text.split(/[,，]/).map(value=>value.trim())
    thresholds=multi&&!text?[]:parts.map(value=>value===''?NaN:Number(value))
  }
  const cuts=multi?thresholds.filter(value=>value!==null):thresholds
  if(multi&&thresholds.at(-1)===null){
    if(edit.missing_branch!=null)throw Error('末尾 null 表示缺失单独成箱，不能同时指定合并分支')
    thresholds=cuts
    edit.missing_separate=true
  }else if(cuts.length!==thresholds.length){
    if(edit.missing_branch!=null||edit.missing_separate)throw Error('切点中的 null 不能与指定分支或独立缺失分支同时使用')
  }else if(multi&&text&&row.missing==='bins'){
    edit.missing_separate=true
  }
  if(!cuts.every(Number.isFinite))throw Error('请输入有效的数值阈值')
  if (mode === 'binary') {
    if (thresholds.length !== 1) throw Error('二叉树只需一个阈值')
    return {...edit,feature:field.name,threshold:thresholds[0],...(row.missingLeftField===row.feature?{missing_left:true}:{})}
  }
  if(text&&!thresholds.length&&edit.missing_branch==null)edit.missing_separate=true
  if(!thresholds.length&&!edit.missing_separate)throw Error('请填写分裂阈值，如 [28, 36]')
  if (cuts.some((value, i) => i > 0 && value <= cuts[i - 1])) throw Error('请按递增顺序填写阈值')
  if (edit.missing_branch > thresholds.length) throw Error('缺失分支序号不能超过切点数')
  if(field)edit.feature=field.name
  return {...edit, thresholds}
}
