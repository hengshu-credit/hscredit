import {onScopeDispose, watch} from 'vue'

// 只保存调用方明确选取的表单字段，不缓存报告、请求状态或凭据。
const prefix = 'hscredit-form-v1:'
export const flowCanvasDraftKey = 'flow-workbench/v2'
export function datasetDraftKey(dataset, section) {
  return JSON.stringify([dataset.id, dataset.revision || 1, section])
}

// 只在用户切换树类型时同步表单。各树的节点、未应用调整和任务仍属于原草稿。
export function treeFormForMode(drafts, catalog, mode, numericFields) {
  const previous = mode === 'binary' ? 'multiway' : 'binary'
  const source = drafts[previous].form, target = drafts[mode].form
  const form = {...target, library_params:{}, features:source.features.filter(name => numericFields.has(name))}
  if (mode === 'multiway') {
    // 二叉树不提交非数值字段，切回时按多叉树中的原位置插回。
    target.features.forEach((name, index) => {
      if (!numericFields.has(name)) form.features.splice(index, 0, name)
    })
  }
  for (const key of catalog.forms[mode]) {
    if (catalog.forms[previous].includes(key)) form[key] = source[key]
  }
  for (const scope of catalog.scopes[mode]) {
    // 共用参数被重置时也要同步删除，专属参数只从目标树读取。
    const {library_params} = catalog.scopes[previous].includes(scope) ? source : target
    if (Object.hasOwn(library_params, scope)) form.library_params[scope] = library_params[scope]
  }
  return JSON.parse(JSON.stringify(form))
}

export function readDraft(key) {
  try { return JSON.parse(localStorage.getItem(prefix + key)) } catch { return null }
}

export function writeDraft(key, value) {
  try { localStorage.setItem(prefix + key, JSON.stringify(value)) } catch {
    // 存储不可用时仍允许编辑与提交。
  }
}

export function rememberForm(key, snapshot, restore) {
  const saved = readDraft(key)
  if (saved) restore(saved)
  const save = () => writeDraft(key, snapshot())
  watch(snapshot, save, {deep:true})
  onScopeDispose(save)
}
