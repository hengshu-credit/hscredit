import {Coin,Connection,Cpu,DataAnalysis,DataLine,EditPen,Filter,Folder,Grid,Histogram,Operation,ScaleToOriginal,Scissor,Share,Sort,Switch} from '@element-plus/icons-vue'

// 深浅模式分别取色，再少量混入主题色，保留各类目的主色和明度差。
function category(icon,light,dark){
  return {icon,color:`color-mix(in oklab,light-dark(${light},${dark}) 92%,var(--flow-palette-seed))`}
}
export const flowCategories={
  '数据获取':category(Coin,'#002fa7','#577aff'),'样本划分':category(Scissor,'#db3024','#ff5445'),
  '数据合并':category(Connection,'#00603e','#70dfa2'),
  '模型调参':category(Operation,'#aa4e12','#e49b63'),
  '特征工程':category(Operation,'#852ce3','#b26dff'),'数据挖掘':category(Histogram,'#a8bd10','#d4eb39'),
  '特征筛选':category(Filter,'#e53d93','#ff69b6'),'编码器':category(Switch,'#007d88','#46c3c7'),
  '分箱器':category(Grid,'#df8614','#ffc04d'),'分类模型':category(Cpu,'#501672','#9a59b8'),
  '回归模型':category(DataLine,'#5d83d9','#a6c7ff'),'概率校准':category(ScaleToOriginal,'#f18276','#ffa89a'),
  '图模型':category(Connection,'#501672','#9a59b8'),
  '评分转换':category(Sort,'#587809','#8eae48'),'规则':category(Share,'#920e42','#cf4474'),
  '分析报告':category(DataAnalysis,'#b488ca','#dfb8f0'),'自定义算子':{icon:EditPen,color:'var(--muted)'}
}
export const fallbackCategory={icon:Folder,color:'var(--muted)'}
export const categoryStyle=name=>flowCategories[name]||fallbackCategory
// 图学习器的任务由上游图数据决定，旧目录分组仍供历史画布和算子检索使用。
export const categoryName=spec=>spec.output==='graph_model'?'图模型':spec.category||spec.group
