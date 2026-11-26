import {format} from 'jsonc-parser'

// 只调整空白，保留原始键、重复键和大整数的字面值。
export function formatServiceJson(text){
  try{JSON.parse(text)}catch{return null}
  const parts=[]
  let offset=0
  for(const edit of format(text,undefined,{tabSize:2,insertSpaces:true})){
    parts.push(text.slice(offset,edit.offset),edit.content)
    offset=edit.offset+edit.length
  }
  parts.push(text.slice(offset))
  return parts.join('')
}
