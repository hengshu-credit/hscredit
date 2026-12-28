// 只向已握手的 Harness 窗口传递平台公开的主题值，不带浏览器偏好或业务数据。
const tokens=[
  'page','surface','soft','text','muted','border','line-soft','hover','mask','shadow',
  'accent','accent-text','accent-soft','brand','on-brand','on-primary','chart-secondary',
  'success','success-bg','warning','warning-bg','danger','danger-bg',
  'scrollbar-thumb','scrollbar-track','app-font','code-font','font-body','font-caption','font-title','font-section','radius',
]

export function assistantTheme(root=document.documentElement){
  const style=getComputedStyle(root)
  const vars=Object.fromEntries(tokens.map(key=>[key,style.getPropertyValue('--'+key).trim()]))
  return {dark:root.dataset.theme==='dark',vars,variation:style.fontVariationSettings}
}

// Web 和 DSH 的端口不同。复用平台静态资源，避免放宽字体目录或 API 的跨域限制。
export async function assistantFont(){
  const response=await fetch('/fonts/font.woff2',{cache:'force-cache'})
  if(!response.ok)throw new Error('平台字体加载失败')
  return response.arrayBuffer()
}
