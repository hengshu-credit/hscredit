// 字典只参与展示与检索。列键、表格取值和提交给后端的参数始终使用原名。
export function fieldAliases(dataset, fields=dataset?.columns) {
  const aliases=new Map()
  for(const entry of dataset?.dictionary||[]){
    if(entry.name && entry.name!==entry.field)aliases.set(entry.field,entry.name)
  }
  // 画布端口可能来自多张表，关联后列名还可能带后缀，以每列携带的来源为准。
  for(const field of fields||[]){
    if(field.dictionaryName)aliases.set(field.name,field.dictionaryName)
    else if(field.derived || Object.hasOwn(field,'dictionaryName'))aliases.delete(field.name)
  }
  return aliases
}

export function displayField(name,aliases) {
  const alias=aliases.get(name)
  return alias && alias!==name ? name+'（'+alias+'）' : name
}

export function displayCondition(condition,aliases) {
  if(!condition||typeof condition!=='string'||aliases.has(condition))return displayField(condition,aliases)
  const match=condition.match(/^(.+?)\s*((?:>=|<=|!=|>|<|=)\s*.+)$/)
  if(!match||!aliases.has(match[1]))return condition
  return displayField(match[1],aliases)+condition.slice(match[1].length)
}

export function overdueCondition(tag,operator,dpd){
  return `${tag} ${operator} ${dpd}`
}

// 只映射本次配置生成的逾期标签。字典名称、普通字段和实际查询键都保留原文。
export function overdueLabels(config,aliases=new Map()){
  const labels=new Map()
  const definitions=config?.flow_graph?.nodes?.map(n=>n.params)??[config]
  for(const p of definitions){
    if(!p||(p.label_mode&&p.label_mode!=='overdue')||(p.target&&typeof p.target==='object'))continue
    const op=p.overdue_operator??p.operator??'>'
    const tags=[p.overdue??p.tag??[]].flat(),dpds=[p.dpds??p.dpd??[]].flat()
    for(const tag of tags)for(const dpd of dpds){
      const n=Number(dpd)
      if(typeof tag!=='string'||!tag||!Number.isFinite(n))continue
      const title=overdueCondition(displayField(tag,aliases),op,n)
      // Python 对小于 0.0001 的非零小数使用如 1e-05 的指数形式。
      const threshold=n>0&&n<1e-4?n.toExponential().replace(/e-(\d)$/,'e-0$1'):String(n)
      for(const d of new Set([String(n),threshold])){
        labels.set(tag+op+d,title)
        labels.set(overdueCondition(tag,op,d),title)
        if(op==='>'){
          labels.set(tag+'@'+d,title)
          labels.set(tag+'_'+d+'+',title)
          labels.set(tag+' '+d+'+',title)
        }
      }
    }
  }
  return labels
}

export function displayReportLabel(text,labels){
  if(!labels.size||typeof text!=='string')return text
  if(labels.has(text))return labels.get(text)
  // 历史报告有分层列名、并列口径、树图标签说明和 pandas 元组列标题。
  return text.split(/( \/ |、|：|。)/).map(part=>{
    const tuple=part.match(/^\('(.+)', '(.+)'\)$/)
    if(tuple&&labels.has(tuple[1]))return labels.get(tuple[1])+' / '+tuple[2]
    return labels.get(part)??part
  }).join('')
}

const targetKeys=new Set(['标签','目标标签','逾期标签','逾期指标','评估标签','主标签','训练标签','标签名称','坏率标签','指标口径'])
export const isTargetReference=key=>targetKeys.has(key)

export function annotatedColumns(dataset) {
  const columns=dataset?.columns||[]
  if(!dataset?.dictionary?.length)return columns
  const aliases=fieldAliases(dataset)
  return columns.map(column=>aliases.has(column.name)?{...column,dictionaryName:aliases.get(column.name)}:column)
}

export function matchesField(name,query,aliases) {
  const keyword=query.trim().toLowerCase()
  return !keyword||displayField(name,aliases).toLowerCase().includes(keyword)
}

// 只把明确标识为字段引用的列当作字段名，普通数据单元格即使恰好同名也保留原值。
const fieldKeys=new Set(['特征名','特征名称','特征','变量名','变量名称','变量','字段','字段名','字段名称','来源字段','原始字段','目标字段','原字段','分裂字段','分组字段','分析字段','入模变量','feature','feature_name','field','field_name','variable'])
export function isFieldReference(key) {
  return typeof key==='string' && fieldKeys.has(key.trim().toLowerCase())
}

export function filterColumns(columns,query,aliases) {
  if(!query.trim())return columns
  return columns.filter(col=>matchesField(col.name,query,aliases))
}

// 样本角色由工作流生成，名称可以更改，不能只依靠显示名称查找字典。
export function reportBinding(job,sample='') {
  if(!job)return null
  const config=job.config||{}
  if(sample.startsWith('测试集 · '))return config.test_dataset||null
  const evaluation=sample.match(/^评估集(\d+) · /)
  if(evaluation)return config.evaluation_datasets?.[Number(evaluation[1])-1]||null
  const id=job.dataset_id||config.dataset_id
  return id?{id,revision:job.dataset_revision||config.dataset_revision||1}:null
}

