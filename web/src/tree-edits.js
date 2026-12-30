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
  row.missing='bins'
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

// 图上的编号属于已应用的树。前面的操作一旦改动，后续节点可能重排或被移除。
export function beginTreeEdit(rows,applied,{action,node,split}) {
  const index=applied.length
  if(rows.length===index+1&&JSON.stringify(rows.slice(0,index))===JSON.stringify(applied)){
    const draft=rows[index]
    if(draft.action===action&&(draft.node==null||draft.node===node)){
      draft.node=node
      return draft.id
    }
  }
  if(JSON.stringify(rows)!==JSON.stringify(applied))return null
  const id=appendTreeEdit(rows,action,node)
  if(action==='split'&&split){
    // 从模型参数还原，图上的标题可能是字段别名，切点也可能已缩短。
    const row=rows.at(-1)
    Object.assign(row,treeEditRow({...split,action,node},id-1))
    if(split.missing_branch!=null){
      // 模型会将用户写入的 null 拆成分支序号。只有与当前分裂完全匹配才恢复该标记，
      // 避免把模型自动选出的缺失方向变成下一次编辑的固定配置。
      const last=applied.findLast(item=>item.node===node)
      if(last?.feature===split.feature&&last.action==='split'&&last.splitMode==='manual'){
        if(split.thresholds&&last.values?.includes('null')){
          const cuts=splitArray(last.values,false)
          if(cuts.indexOf(null)===split.missing_branch&&JSON.stringify(cuts.filter(v=>v!==null))===row.values)row.values=last.values
        }
        if(split.category_groups&&last.categories?.includes('null')){
          const groups=splitArray(last.categories,true)
          if(groups[split.missing_branch]?.includes(null)&&JSON.stringify(groups.map(g=>g.filter(v=>v!==null)))===row.categories)row.categories=last.categories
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

// 图上将已有节点实际合并的缺失位置写回数组，编辑时不再暗中沿用旧分支号。
export function nodeEditDraft(row,mode,missingCount=0) {
  if(mode!=='multiway'||row.action!=='split')return row
  const draft={...row,missing:'bins',missingBranch:null,grow:false}
  if(row.splitMode==='missing')return {...draft,splitMode:'manual',values:'[null]',categories:'[null]'}
  try{
    if(row.missing==='separate'&&row.values==='[]')draft.values='[null]'
    if(row.categories){
      const groups=splitArray(row.categories,true)
      if(!groups.flat().includes(null)){
        if(row.missing==='separate')groups.push([null])
        else if(missingCount&&row.missing==='branch')groups[row.missingBranch].push(null)
        draft.categories=JSON.stringify(groups)
      }
    }else if(missingCount&&row.missing==='branch'&&row.values){
      const cuts=splitArray(row.values,false)
      if(!cuts.includes(null))cuts.splice(row.missingBranch,0,null)
      draft.values=JSON.stringify(cuts)
    }
  }catch{ /* 未完成的草稿原样保留，交由提交校验提示。 */ }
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
    ...(edit.missing_left?{missingLeftField:edit.feature}:{}),
    feature:edit.feature || '', values:edit.thresholds?JSON.stringify(multi):String(edit.threshold??''),
    categories:edit.category_groups ? JSON.stringify(edit.category_groups) : '',
  }
}

export function treeEditPayload(row, mode, fields) {
  if (!Number.isSafeInteger(row.node) || row.node < 0) throw Error('请输入非负整数节点编号')
  const edit = {action: row.action, node: row.node}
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
    if (row.missing === 'separate') edit.missing_separate = true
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
      return {action:row.action,node:row.node,split_mode:'missing',...(row.grow?{grow:true}:{}),feature:field.name}
    }
    if (!groups.length || groups.some(group => !Array.isArray(group) || !group.length)) {
      throw Error('请使用嵌套数组填写非空类别组')
    }
    if(row.missing==='bins'&&!groups.flat().includes(null))edit.missing_separate=true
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
  if(cuts.length!==thresholds.length){
    if(edit.missing_branch!=null||edit.missing_separate)throw Error('切点中的 null 不能与指定分支或独立缺失分支同时使用')
    // 单独的标记没有普通切点可合并。树需要两个分支，按非缺失和缺失分开。
    if(!cuts.length){thresholds=[];edit.missing_separate=true}
  }
  if(!cuts.every(Number.isFinite))throw Error('请输入有效的数值阈值')
  if (mode === 'binary') {
    if (thresholds.length !== 1) throw Error('二叉树只需一个阈值')
    return {...edit,feature:field.name,threshold:thresholds[0],...(row.missingLeftField===row.feature?{missing_left:true}:{})}
  }
  if(text&&!thresholds.includes(null)&&(row.missing==='bins'||(!thresholds.length&&row.missing==='default')))edit.missing_separate=true
  if(!thresholds.length&&!edit.missing_separate)throw Error('请填写分裂阈值，如 [28, 36]')
  if (cuts.some((value, i) => i > 0 && value <= cuts[i - 1])) throw Error('请按递增顺序填写阈值')
  if (edit.missing_branch > thresholds.length) throw Error('缺失分支序号不能超过切点数')
  if(field)edit.feature=field.name
  return {...edit, thresholds}
}
