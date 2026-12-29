import {h} from 'vue'

// 侧栏、页头和页面引用共用图标，尺寸和颜色由外层 el-icon 控制。
function menuIcon(d){
  return ()=>h('svg',{
    viewBox:'0 0 24 24',fill:'none',stroke:'currentColor','stroke-width':1.8,
    'stroke-linecap':'round','stroke-linejoin':'round','aria-hidden':'true',
  },[h('path',{d})])
}

export const Database=menuIcon(
  'M4 6a8 3.5 0 1 0 16 0a8 3.5 0 1 0-16 0 M4 6v12a8 3.5 0 0 0 16 0V6 M4 12a8 3.5 0 0 0 16 0'
)
export const ChartSearch=menuIcon(
  'M18.5 10.5a8 8 0 1 1-16 0a8 8 0 1 1 16 0 M16.2 16.2l5.3 5.3 M7 13v-2 M10.5 13V7 M14 13V9'
)
export const Target=menuIcon(
  'M13.5 3A9.5 9.5 0 1 0 21 10.5 M11 7.5a5 5 0 1 0 5.5 5.5 M11.5 12.5 17 7V5l3-3v2h2l-3 3h-2'
)
export const ModelCube=menuIcon(
  'M12 2l9 5v10l-9 5-9-5V7z M3 7l9 5 9-5 M12 12v10'
)
export const TestFlask=menuIcon(
  'M8 3h8 M10 3v6l-6.5 9.5A1.6 1.6 0 0 0 5 21h14a1.6 1.6 0 0 0 1.5-2.5L14 9V3 M7 13.5c4-2.5 6 2.5 10 0'
)
export const Workflow=menuIcon(
  'M2 9h6v6H2z M16 2.5h6v6h-6z M16 15.5h6v6h-6z M8 12h4 M16 5.5h-2a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h2'
)
export const CloudApi=menuIcon(
  'M5 18a4.6 4.6 0 0 1 .6-9 6.5 6.5 0 0 1 12.8 0 4.6 4.6 0 0 1 .6 9 M10 14l-3 3 3 3 M14 14l3 3-3 3'
)
export const Checklist=menuIcon(
  'M2.5 5.5l2 2 3.5-4 M11.5 5.5H21 M2.5 12l2 2 3.5-4 M11.5 12H21 M2.5 18.5l2 2 3.5-4 M11.5 18.5H21'
)
