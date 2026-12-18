// 在浏览器解析光标前的 Python 词法上下文；编辑时只读取签名和字段元数据。
const identifiers=/[\p{L}_][\p{L}\p{N}_]*/uy
const keywords='and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None not or pass raise return True try while with yield'.split(' ')
const builtins='abs all any bool dict enumerate float int isinstance len list max min print range round set sorted str sum tuple zip'.split(' ')
const modules={pandas:'pd',numpy:'np',flow_operators:'flow',flow_sources:'sources',flow_selectors:'selection',custom_operators:'custom'}
const packages={
  '':['hscredit','pandas','numpy','pathlib','tempfile','os'],
  hscredit:['core','report','utils','web'],
  'hscredit.core':['binning','encoders','selectors','models'],
  'hscredit.web':['flow_operators','flow_sources','flow_selectors','custom_operators','storage'],
  'hscredit.web.storage':['Workspace'],'hscredit.utils':['overdue','targets'],
  'hscredit.utils.overdue':['make_overdue_target'],'hscredit.utils.targets':['bind_targets'],
  pathlib:['Path'],tempfile:['mkdtemp']
}
const fieldArgs=new Set(['field','fields','field_name','features','target','on','left_on','right_on','group','date','amount','report_fields','train_roles','columns','overdue','time_col','group_col','stratify'])

function lex(text){
  const tokens=[]
  for(let i=0;i<text.length;){
    const start=i,c=text[i]
    if(/\s/.test(c)){i++;continue}
    if(c==='#'){
      i=text.indexOf('\n',i)
      if(i<0){tokens.push({kind:'comment',start});break}
      continue
    }
    if(c==='"'||c==="'"){
      const quote=text.startsWith(c.repeat(3),i)?c.repeat(3):c
      i+=quote.length
      let closed=false
      while(i<text.length){
        if(text.startsWith(quote,i)){i+=quote.length;closed=true;break}
        if(text[i]==='\n'&&quote.length===1)break
        i+=text[i]==='\\'?2:1
      }
      tokens.push({kind:'string',value:text.slice(start,i),start,quote,closed})
      continue
    }
    identifiers.lastIndex=i
    const id=identifiers.exec(text)
    if(id)i=identifiers.lastIndex
    else i++
    tokens.push({kind:id?'name':'symbol',value:text.slice(start,i),start})
  }
  return tokens
}
const item=(label,kind,detail='',doc='',insert=label)=>({label,kind,detail,doc,insert})
function fieldItems(fields,escape=name=>name){
  return (fields||[]).flatMap(field=>{
    const name=typeof field==='string'?field:field.name
    if(!name)return []
    const alias=field.dictionaryName
    const detail=[alias,field.dtype].filter(Boolean).join(' · ')||'数据字段'
    const suggestion=item(name,'Field',detail,'',escape(name))
    if(alias)suggestion.filterText=name+' '+alias
    return [suggestion]
  })
}

// 仅传播可识别的数据表赋值，不把普通字典或单列 Series 当成数据表。
const frameMethods=new Set(['copy','drop_duplicates','dropna','fillna','sort_values','sort_index','reset_index','query','head','tail','sample','assign'])
function trackFrame(tokens,start,end,frames,context){
  const target=tokens[start]?.value
  if(target==='def'&&context.entryName){
    frames.clear()
    const param=tokens[start+3]
    if(tokens[start+1]?.value===context.entryName&&param?.kind==='name')frames.set(param.value,context.fields||[])
    return
  }
  if(tokens[start]?.kind!=='name'||tokens[start+1]?.value!=='='||tokens[start+2]?.value==='='||Object.hasOwn(context.frames||{},target))return
  const fields=frames.get(tokens[start+2]?.value)
  const copied=tokens[start+3]?.value==='.'&&frameMethods.has(tokens[start+4]?.value)&&tokens[start+5]?.value==='('&&tokens[end-1]?.value===')'
  if(fields&&(end===start+3||copied))frames.set(target,fields)
  else if(context.entryName||!['df','frame','data'].includes(target))frames.delete(target)
}

export function pythonSuggestions(text,offset,api={},context={}){
  const tokens=lex(text.slice(0,offset)),last=tokens.at(-1)
  if(last?.kind==='comment')return null
  const inString=last?.kind==='string'&&!last.closed
  const partial=last?.kind==='name'&&last.start+last.value.length===offset
  if(inString||partial)tokens.pop()
  let start=partial?last.start:offset,end=offset
  if(partial)end+=text.slice(offset).match(/^[\p{L}\p{N}_]*/u)[0].length
  const names=new Map(),aliases={pd:'pd',np:'np',flow:'flow',sources:'sources',selection:'selection',custom:'custom',workspace:'workspace',Workspace:'workspace'}
  const frames=new Map(Object.entries(context.frames||{}))
  for(const name of ['df','data','frame'])if(!frames.has(name))frames.set(name,context.fields||[])
  const receiverAt=i=>frames.has(tokens[i-2]?.value+'.'+tokens[i]?.value)&&tokens[i-1]?.value==='.'
    ?tokens[i-2].value+'.'+tokens[i].value:tokens[i]?.value
  const constructors=new Map()
  for(const match of text.slice(0,offset).matchAll(/^[ \t]*from (hscredit\.core\.\w+) import ([\w, \t]+)/gm)){
    for(const binding of match[2].trim().split(/\s*,\s*/)){
      const [name,alias=name]=binding.trim().split(/\s+as\s+/)
      const signature=api[match[1]]?.[name]
      if(signature){constructors.set(alias,signature);names.set(alias,'Class')}
    }
  }
  const stack=[]
  let statement=0
  for(let i=0;i<tokens.length;i++){
    const word=tokens[i].value,prior=tokens[i-1]?.value,next=tokens[i+1]?.value,top=stack.at(-1)
    // 在下一条语句开始时才更新绑定，让 result = result[...] 右侧仍能看到原字段。
    if(!top&&i>0&&(prior===';'||text.slice(tokens[i-1].start+prior.length,tokens[i].start).includes('\n'))){
      trackFrame(tokens,statement,prior===';'?i-1:i,frames,context)
      statement=i
    }
    if(tokens[i].kind==='name'){
      if(prior==='as'&&Object.hasOwn(modules,tokens[i-2]?.value))aliases[word]=modules[tokens[i-2].value]
      if(prior==='def'||prior==='class')names.set(word,prior==='def'?'Function':'Class')
      if(prior==='lambda'){names.set(word,'Variable');frames.set(word,context.fields||[])}
      if(next==='='&&!top){names.set(word,'Variable');if(tokens[i+2]?.value==='Workspace')aliases[word]='workspace'}
      if(next==='='&&top?.call)top.used.add(word)
    }
    if(['(','[','{'].includes(word)){
      const receiver=receiverAt(i-3)
      const owner=frames.has(receiver)?'DataFrame':aliases[receiver]
      const member=word==='('&&tokens[i-2]?.value==='.'&&api[owner]&&Object.hasOwn(api[owner],prior)?api[owner][prior]:null
      const call=member||(word==='('&&tokens[i-2]?.value!=='.'?constructors.get(prior):null)
      stack.push({opening:word,index:i,call,argStart:i+1,used:new Set()})
    }else if([')',']','}'].includes(word))stack.pop()
    else if(word===','&&top)top.argStart=i+1
  }
  const prev=tokens.at(-1)?.value,top=stack.at(-1)
  const line=text.slice(text.lastIndexOf('\n',offset-1)+1,offset)
  const from=line.match(/^\s*from\s+([\w.]+)\s+import\s+(?:\w+\s*,\s*)*\w*$/)
  const path=line.match(/^\s*(?:from|import)\s+((?:\w+\.)*)\w*$/)

  let candidates
  if(inString){
    if(last.quote.length!==1)return null
    let owner
    if(top?.opening==='['){
      // df['列']、df[['列1', '列2']] 和 df.loc[:, '列']。
      const outer=stack.at(-2)
      const bracket=outer?.opening==='['&&tokens[top.index-1]?.value==='['?outer:top
      const index=bracket.index-1
      owner=receiverAt(index)
      if(owner==='loc'&&tokens[index-1]?.value==='.'&&bracket.argStart>bracket.index+1)owner=receiverAt(index-2)
    }
    const keyIndex=prev==='='?tokens.length-2:top?.opening==='['&&tokens[top.index-1]?.value==='='?top.index-2:-1
    let fields=frames.get(owner)
    if(!fields&&fieldArgs.has(tokens[keyIndex]?.value)){
      const call=[...stack].reverse().find(t=>t.call)
      let input
      if(call)for(let i=call.index+1;i<tokens.length;i++){
        const value=receiverAt(i)
        if(tokens[i+1]?.value!=='='&&frames.has(value)){input=value;break}
      }
      fields=input?frames.get(input):context.fields
    }
    if(!fields)return null
    start=last.start+1
    // 自动补上的引号由编辑器保留；在字段中间补全时同时替换后半个字段。
    const tail=text.slice(offset).split('\n',1)[0],close=tail.indexOf(last.quote)
    if(close>=0)end+=close
    candidates=fieldItems(fields,name=>name.replaceAll('\\','\\\\').replaceAll(last.quote,'\\'+last.quote).replaceAll('\n','\\n').replaceAll('\r','\\r'))
  }else if(from||path){
    const module=from?from[1]:path[1].replace(/\.$/,'')
    const known=api[module]||api[modules[module.split('.').at(-1)]]
    candidates=(packages[module]||Object.keys(known||{})).map(name=>item(name,'Module',module||'Python 模块'))
  }else if(prev==='.'){
    const owner=receiverAt(tokens.length-2)
    let type=frames.has(owner)?'DataFrame':aliases[owner]
    if(owner===']'){
      const bracket=tokens.at(-4)?.value
      if(bracket==='['&&frames.has(receiverAt(tokens.length-5)))type='Series'
    }
    if(!type)return null
    candidates=Object.entries(api[type]||{}).map(([name,spec])=>item(name,spec.callable?'Method':'Property',name+spec.signature,spec.doc))
    if(frames.has(owner))for(const field of fieldItems(frames.get(owner)))if(/^[\p{L}_][\p{L}\p{N}_]*$/u.test(field.label))candidates.push(field)
  }else{
    candidates=[]
    if(top?.call&&top.argStart===tokens.length){
      candidates.push(...top.call.params.filter(name=>!top.used.has(name)).map(name=>item(name,'Property','函数参数','',text[end]==='='?name:name+'=')))
    }
    for(const [name,kind] of names)candidates.push(item(name,kind,'当前脚本'))
    for(const name of frames.keys())candidates.push(item(name,'Variable','数据表'))
    for(const name of Object.keys(aliases))candidates.push(item(name,'Module','Python 模块或对象'))
    for(const name of keywords)candidates.push(item(name,'Keyword','Python 关键字'))
    for(const name of builtins)candidates.push(item(name,'Function','Python 内置函数'))
  }
  const prefix=text.slice(start,offset).toLowerCase(),seen=new Set()
  const items=candidates.filter(c=>{
    if(seen.has(c.label)||!(c.label.toLowerCase().startsWith(prefix)||c.filterText?.toLowerCase().includes(prefix)))return false
    seen.add(c.label);return true
  })
  return {start,end,items}
}
