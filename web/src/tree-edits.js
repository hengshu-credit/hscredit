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
          const cuts=JSON.parse(last.values)
          if(cuts.indexOf(null)===split.missing_branch&&JSON.stringify(cuts.filter(v=>v!==null))===row.values)row.values=last.values
        }
        if(split.category_groups&&last.categories?.includes('null')){
          const groups=JSON.parse(last.categories)
          if(groups[split.missing_branch]?.includes(null)&&JSON.stringify(groups.map(g=>g.filter(v=>v!==null)))===row.categories)row.categories=last.categories
        }
      }
    }
  }
  return id
}

export function appendTreeEdit(rows,action,node=null) {
  const id=rows.reduce((highest,row)=>Math.max(highest,row.id),0)+1
  rows.push({id,action,node,splitMode:'manual',feature:'',values:'',categories:'',missing:'default',missingBranch:null,grow:false})
  return id
}

// 图上重分裂时只回填切点或类别。旧分支编号是上一次拟合的结果，
// 切换字段或修改切点后应让当前节点重新选择缺失方向。
export function nodeEditDraft(row,mode) {
  if(mode!=='multiway'||row.action!=='split')return row
  const draft={...row,missing:'default',missingBranch:null,grow:false}
  if(row.missing==='separate'&&row.categories){
    // 独立缺失类别组在模型中可能被保存为省略的末组，在编辑区显式呈现。
    try{
      const groups=JSON.parse(row.categories)
      if(Array.isArray(groups)&&!groups.flat().includes(null))draft.categories=JSON.stringify([...groups,[null]])
    }catch{ /* 保留未完成的类别草稿，由提交校验提示。 */ }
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
  // 显式的 [] 保留缺失与非缺失两支；清空输入框只是未完成的草稿。
  if(multi&&row.missing==='default'&&['manual','thresholds'].includes(choice)&&
     !usesCategoryGroups(mode,field)&&/^\s*\[\s*\]\s*$/.test(row.values))edit.missing_separate=true
  if (field) edit.feature = field.name
  if (choice === 'feature' || choice === 'missing') return edit
  if (usesCategoryGroups(mode, field)) {
    let groups
    try { groups = JSON.parse(row.categories) } catch { throw Error('请输入有效的类别组 JSON') }
    if (!Array.isArray(groups) || !groups.length || groups.some(group => !Array.isArray(group) || !group.length)) {
      throw Error('请使用嵌套数组填写非空类别组')
    }
    return {...edit, category_groups: groups}
  }
  const text=row.values.trim()
  let thresholds
  if(multi&&text.startsWith('[')){
    try{thresholds=JSON.parse(text)}catch{throw Error('请填写有效的切点数组，如 [28, 36]')}
  }else{
    // 旧草稿和粘贴的逗号列表仍可直接应用。
    const parts=text.split(/[,，]/).map(value=>value.trim())
    thresholds=multi&&!text?[]:parts.map(value=>value===''?NaN:Number(value))
  }
  const cuts=multi?thresholds.filter(value=>value!==null):thresholds
  if(cuts.length!==thresholds.length){
    if(!cuts.length||cuts.length!==thresholds.length-1)throw Error('切点中最多可填一个 null，仅区分缺失请选「区分缺失」')
    if(edit.missing_branch!=null||edit.missing_separate)throw Error('切点中的 null 不能与指定分支或独立缺失分支同时使用')
  }
  if(!cuts.every(Number.isFinite))throw Error('请输入有效的数值阈值')
  if (mode === 'binary') {
    if (thresholds.length !== 1) throw Error('二叉树只需一个阈值')
    return {...edit,threshold:thresholds[0],...(row.missingLeftField===row.feature?{missing_left:true}:{})}
  }
  if(!thresholds.length&&!edit.missing_separate)throw Error('请填写分裂阈值，如 [28, 36]')
  if (cuts.some((value, i) => i > 0 && value <= cuts[i - 1])) throw Error('请按递增顺序填写阈值')
  if (edit.missing_branch > thresholds.length) throw Error('缺失分支序号不能超过切点数')
  return {...edit, thresholds}
}
