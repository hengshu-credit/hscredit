// 数据集字段字典：用原始列名匹配，显示名称只作注释。
export const labels=['字段名','中文名称','业务说明','单位 / 取值']
export const samples=[
 ['age_year','授信年龄','客户在授信时的年龄','岁'],
 ['loan_amt','审批额度','授信环节批准的借款额度','元'],
 ['periods','借款期数','授信时核定的合同期数','3、6、9、12 期']
]
export const contentKeys=['name','description','unit']
export function defined(item){return !!item.name.trim()}
export function changed(item,initial){return contentKeys.some(k=>item[k].trim()!==initial[k])}
export function dictionaryExport(rows,revision,template=false){
  if(template)return {revision,template:true}
  // 保留未保存和未填完整的编辑，字段顺序和空行由后端按指定数据版本补齐。
  const entries=rows.filter(row=>contentKeys.some(key=>row[key])).map(({field,name,description,unit})=>({field,name,description,unit}))
  return {revision,entries}
}

export function dictionaryRows(dataset){
  const entries=new Map((dataset.dictionary||[]).map(row=>[row.field,row]))
  return dataset.columns.map(({name:field,kind,dtype})=>{
    const type=kind==='date'?'日期时间':/bool/i.test(dtype)?'布尔':/int/i.test(dtype)?'整数':kind==='numeric'?'数值':'文本'
    return {field,type,name:'',description:'',unit:'',...entries.get(field)}
  })
}
export function dictionaryEntries(rows){
  return rows.filter(defined).map(({field,name,description,unit})=>({field,name:name.trim(),description:description.trim(),unit:unit.trim()}))
}

const aliases=[
 ['字段名','原字段','原字段名','字段','变量名','字段英文名','英文名','field','field_name','column','column_name','variable'],
 ['中文名称','中文名','字段名称','字段中文名','字段中文名称','业务名称','显示名称','字段含义','别名','cn_name','name_cn','label','name','field_label','column_label','display_name','alias','title'],
 ['业务说明','字段描述','描述','说明','字段说明','业务含义','备注','description','comment','column_comment','desc'],
 ['单位 / 取值','单位/取值','单位','取值说明','取值','枚举值','枚举说明','unit','values','value_desc','enum','value_map']
]
const text=v=>String(v??'').trim()
const norm=v=>text(v).toLowerCase().replace(/[ _\-]/g,'')
export function guess(headers){
  return aliases.map(set=>headers.findIndex(h=>set.some(s=>norm(h)===norm(s))))
}

export function mappingState(table,file){
  return {...table,file,columns:guess(table.headers),overrides:{},skip:[],replace:false}
}

export function checkMapping(state,items){
  if(state.error)return {error:state.error,rows:[]}
  const selected=state.columns.filter(i=>i>=0)
  if(state.columns[0]<0||state.columns[1]<0)return {error:'请选择来源中的字段名列和中文名称列。',rows:[]}
  if(new Set(selected).size!==selected.length)return {error:'同一来源列不能重复使用，请调整列对应关系。',rows:[]}
  const fields=new Map(items.map(row=>[row.field,row])), counts=new Map(), skipped=new Set(state.skip)
  const rows=state.rows.map((r,i)=>{
    const [field,name,description,unit]=state.columns.map(index=>text(r[index]))
    const target=state.overrides[i]??(fields.has(field)?field:'')
    const empty=!name&&!description&&!unit
    if(target&&!skipped.has(i)&&!empty)counts.set(target,(counts.get(target)||0)+1)
    return {i,field,name,description,unit,target,empty}
  })
  for(const row of rows){
    const old=fields.get(row.target)
    row.old=old
    if(skipped.has(row.i))row.status='已跳过'
    else if(row.empty)row.status='空白行'
    else if(!old)row.status='未匹配'
    else if(counts.get(row.target)>1)row.status='重复'
    else if(!row.name)row.status='缺名称'
    else if(row.name.length>120||row.description.length>500||row.unit.length>500)row.status='内容过长'
    else if(defined(old)&&!state.replace)row.status='保留原值'
    else{
      row.patch=Object.fromEntries(contentKeys.map(key=>[key,row[key]||old[key]]))
      row.status=!changed(row.patch,old)?'无变化':defined(old)?'更新':'新增'
    }
    row.ready=['新增','更新'].includes(row.status)
    row.issue=['未匹配','重复','缺名称','内容过长'].includes(row.status)
  }
  return {rows,error:''}
}

