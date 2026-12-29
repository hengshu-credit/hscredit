// 将一行草稿转换为一次树操作，保留校验错误所在行。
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
export function beginTreeEdit(rows,applied,{action,node}) {
  const index=applied.length
  if(rows.length===index+1&&JSON.stringify(rows.slice(0,index))===JSON.stringify(applied)){
    const draft=rows[index]
    if(draft.action===action&&(draft.node==null||draft.node===node)){
      draft.node=node
      return draft.id
    }
  }
  if(JSON.stringify(rows)!==JSON.stringify(applied))return null
  return appendTreeEdit(rows,action,node)
}

export function appendTreeEdit(rows,action,node=null) {
  const id=rows.reduce((highest,row)=>Math.max(highest,row.id),0)+1
  rows.push({id,action,node,splitMode:'manual',feature:'',values:'',categories:'',missing:'default',missingBranch:null,grow:false})
  return id
}

export function treeEditRow(edit, index) {
  if (edit.draft) return {...edit.draft}
  const multi = edit.thresholds || []
  const marker = multi.indexOf(null)
  const missingBranch = edit.missing_branch ?? (marker >= 0 ? marker : null)
  const missing = missingBranch != null ? 'branch' : edit.missing_separate == null ? 'default' : edit.missing_separate ? 'separate' : 'learn'
  const splitMode = edit.split_mode || (edit.threshold == null && !edit.thresholds && !edit.category_groups ? 'feature' : 'manual')
  return {
    id:index+1, node:edit.node, action:edit.action || 'split', splitMode, missing, missingBranch, grow:!!edit.grow,
    feature:edit.feature || '', values:(edit.thresholds || [edit.threshold]).filter(value=>value!=null).join(','),
    categories:edit.category_groups ? JSON.stringify(edit.category_groups) : '',
  }
}

export function treeEditPayload(row, mode, fields) {
  if (!Number.isSafeInteger(row.node) || row.node < 0) throw Error('请输入非负整数节点编号')
  const edit = {action: row.action, node: row.node}
  if (row.action === 'prune') return edit
  const choice = row.splitMode || 'manual'
  const multi = mode === 'multiway'
  if (!['manual','auto','feature'].includes(choice) && !(multi && ['thresholds','grow'].includes(choice))) throw Error('请选择有效的分裂方式')
  if (choice !== 'manual') edit.split_mode = choice
  if (choice === 'grow') return edit
  if (multi) {
    if (row.grow) edit.grow = true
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
  if (field) edit.feature = field.name
  if (choice === 'feature') return edit
  if (usesCategoryGroups(mode, field)) {
    let groups
    try { groups = JSON.parse(row.categories) } catch { throw Error('请输入有效的类别组 JSON') }
    if (!Array.isArray(groups) || !groups.length || groups.some(group => !Array.isArray(group) || !group.length)) {
      throw Error('请使用嵌套数组填写非空类别组')
    }
    return {...edit, category_groups: groups}
  }
  if (multi && row.missing==='separate' && !row.values.trim()) return {...edit,thresholds:[]}
  const parts = row.values.split(/[,，]/).map(value => value.trim())
  const thresholds = parts.map(Number)
  if (parts.includes('') || !thresholds.every(Number.isFinite)) throw Error('请输入有效的数值阈值')
  if (mode === 'binary') {
    if (thresholds.length !== 1) throw Error('二叉树只需一个阈值')
    return {...edit, threshold: thresholds[0]}
  }
  if (thresholds.some((value, i) => i > 0 && value <= thresholds[i - 1])) throw Error('请按递增顺序填写阈值')
  if (edit.missing_branch > thresholds.length) throw Error('缺失分支序号不能超过切点数')
  return {...edit, thresholds}
}
