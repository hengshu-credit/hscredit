// 代码配色独立于页面主题，同一浏览器中的编辑器共享选择。
export const codeStyles={
  auto:{label:'跟随界面',theme:'hscredit'},
  light:{label:'浅色',theme:'vs'},
  dark:{label:'深色',theme:'vs-dark'},
  contrast:{label:'高对比度',theme:'hc-black'},
}
const storageKey='hscredit-code-style'
export const codeStyleEvent='hscredit-code-style-change'
let current='auto'
try{
  const saved=localStorage.getItem(storageKey)
  if(Object.hasOwn(codeStyles,saved))current=saved
}catch{/* 存储不可用时仍可切换配色。 */}
export const getCodeStyle=()=>current
export function setCodeStyle(value){
  if(!Object.hasOwn(codeStyles,value))return
  current=value
  try{localStorage.setItem(storageKey,value)}catch{}
  window.dispatchEvent(new Event(codeStyleEvent))
}
