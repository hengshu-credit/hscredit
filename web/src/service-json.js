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

// 调试响应和调用记录共用同一展示规则，非 JSON 及 Base64 原样呈现。
export function serviceBody(text='',encoding='utf-8'){
  const formatted=text&&encoding==='utf-8'?formatServiceJson(text):null
  return {text:formatted??text,language:formatted===null?'plaintext':'json'}
}
