// 旧任务的区间已保存为字符串，只展开数值分箱中的指数，保留类别名称与原始数据。
const decimal = new Intl.NumberFormat('en-US', {useGrouping:false, maximumSignificantDigits:21})
const exponent = /[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+/g

export function plainNumber(value) {
  const text = String(value)
  return /[eE]/.test(text) && Number.isFinite(Number(value)) ? decimal.format(value) : text
}

export function binLabel(value, kind) {
  return kind==='numeric' || kind==='text' ? String(value).replace(exponent, plainNumber) : value
}

export function tooltipText(value) {
  const span = document.createElement('span')
  span.textContent = String(value)
  span.style.whiteSpace = 'pre-wrap'
  return span
}

export function distributionAxes(labels, {right=30, top=30}={}) {
  return {
    grid:{left:65, right, top, bottom:64},
    xAxis:{type:'category', data:labels, axisLabel:{interval:'auto', rotate:0, margin:8, width:96, overflow:'truncate', hideOverlap:true}},
    dataZoom:[{type:'inside'}, {type:'slider', left:65, right, bottom:8, height:18, showDetail:false}],
  }
}
