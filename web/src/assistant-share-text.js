import {h} from 'vue'

// 分享正文只识别有限标记。原文始终作为文本节点，不能决定元素名、属性或资源地址。
export function ShareInline({text}) {
  const children=[]
  let offset=0
  for(const match of text.matchAll(/\x60([^\x60\n]+)\x60|\*\*([^*\n]+)\*\*/g)){
    if(match.index>offset)children.push(text.slice(offset,match.index))
    children.push(match[1]?h('code',match[1]):h('strong',match[2]))
    offset=match.index+match[0].length
  }
  if(offset<text.length)children.push(text.slice(offset))
  return children
}

function cells(line){
  if(!line?.includes('|'))return []
  const row=line.trim().replace(/^\||(?<!\\)\|$/g,'')
  return row.split(/(?<!\\)\|/).map(cell=>cell.trim().replaceAll('\\|','|'))
}

export function parseShareText(text){
  // 仅判断是否为 JSON。保留原文中的长整数、小数精度和缩进。
  if(/^\s*[\[{]/.test(text)){
    try{
      JSON.parse(text)
      return [{type:'code',text}]
    }catch{ /* 非 JSON 的行按普通正文处理。 */ }
  }
  const blocks=[],lines=text.replace(/\r\n?/g,'\n').split('\n')
  let i=0,start=0
  function paragraph(){
    if(i>start)blocks.push({type:'paragraph',text:lines.slice(start,i).join('\n')})
  }
  while(i<lines.length){
    const fence=lines[i].match(/^\s*(\x60{3,}|~{3,})[^\x60~]*$/)
    const divider=lines[i].includes('|')?cells(lines[i+1]):[]
    const header=divider.length&&divider.every(cell=>/^:?-{3,}:?$/.test(cell))?cells(lines[i]):[]
    if(fence){
      paragraph()
      const begin=++i
      while(i<lines.length&&lines[i].trim()!==fence[1])i++
      blocks.push({type:'code',text:lines.slice(begin,i).join('\n')})
      if(i<lines.length)i++
    }else if(header.length&&header.length===divider.length){
      paragraph()
      const rows=[]
      i+=2
      while(i<lines.length){
        const row=cells(lines[i])
        if(row.length!==header.length)break
        rows.push(row)
        i++
      }
      const align=divider.map(cell=>cell.endsWith(':')?cell.startsWith(':')?'center':'right':'left')
      blocks.push({type:'table',header,rows,align})
    }else if(!lines[i].trim()){
      paragraph()
      i++
    }else{
      i++
      continue
    }
    start=i
  }
  paragraph()
  return blocks
}
