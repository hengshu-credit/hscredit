export function datasetCode(dataset){
  return snippetCode(dataset,{kind:!dataset?'list':dataset.kind==='graph'?'graph':'read'})
}

// 仅拼接固定代码和校验后的数字。ID、字段名和聚合方法均写成带转义的 Python 字符串。
export function snippetCode(dataset,{kind='read',columns=[],pin=true,group='',value='',agg='sum',rows=5}={}){
  if(kind==='list')return 'from hscredit.web import list_datasets\n\nlist_datasets()'
  if(!['read','summary','group','graph'].includes(kind))throw new Error('请选择有效的代码片段。')
  if(typeof dataset?.id!=='string'||!dataset.id.trim())throw new Error('请先选择平台数据集。')
  if((kind==='graph')!==(dataset.kind==='graph'))throw new Error('代码片段与数据集类型不匹配。')
  if(typeof pin!=='boolean')throw new Error('请选择是否固定版本。')
  const args=[JSON.stringify(dataset.id)]
  if(pin){
    const revision=dataset.revision??1
    if(!Number.isSafeInteger(revision)||revision<1)throw new Error('数据集版本无效，请刷新数据集。')
    args.push('revision='+revision)
  }
  if(kind==='group'){
    if(!group||!value)throw new Error('请选择分组字段和统计字段。')
    if(group===value)throw new Error('分组字段和统计字段不能相同。')
    if(!['sum','mean','count','nunique','min','max'].includes(agg))throw new Error('请选择有效的聚合方法。')
    columns=[group,value]
  }
  if(kind!=='graph'){
    if(!Array.isArray(columns)||columns.some(name=>typeof name!=='string'||!name))throw new Error('请选择有效的字段。')
    if(new Set(columns).size!==columns.length)throw new Error('请选择不重复的字段。')
    if(columns.length){
      if(dataset.columns){
        const fields=new Map(dataset.columns.map(field=>[field.name,field.kind]))
        if(columns.some(name=>!fields.has(name)))throw new Error('所选字段已不存在，请重新选择。')
        if(kind==='group'&&['sum','mean'].includes(agg)&&fields.get(value)&&fields.get(value)!=='numeric')
          throw new Error('求和或均值需要数值型统计字段。')
      }
      args.push('columns=['+columns.map(name=>JSON.stringify(name)).join(', ')+']')
    }
  }
  const read='from hscredit.web import read_dataset\n\n'+
    (kind==='graph'?'graph':'df')+' = read_dataset(\n    '+args.join(',\n    ')+',\n)\n'
  if(kind==='graph')return read+'graph.summary()'
  if(kind==='summary')return read+'df.describe(include="all").T'
  if(kind==='group')return read+'(\n    df.groupby('+JSON.stringify(group)+', dropna=False)\n    ['+JSON.stringify(value)+'].agg('+JSON.stringify(agg)+')\n    .reset_index()\n)'
  if(!Number.isInteger(rows)||rows<1||rows>100)throw new Error('预览行数必须是 1 到 100 之间的整数。')
  return read+(rows===5?'df.head()':'df.head('+rows+')')
}
