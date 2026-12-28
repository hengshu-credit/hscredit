// 分组色来自品牌色卡。按感知色差依次取色，已有系列不因后续增加系列而换色。
import {contrast,mix} from './theme.js'

function oklab(hex){
  const [r,g,b]=[1,3,5].map(i=>{
    const x=parseInt(hex.slice(i,i+2),16)/255
    return x<=.04045?x/12.92:((x+.055)/1.055)**2.4
  })
  const l=Math.cbrt(.4122214708*r+.5363325363*g+.0514459929*b)
  const m=Math.cbrt(.2119034982*r+.6806995451*g+.1073969566*b)
  const s=Math.cbrt(.0883024619*r+.2817188376*g+.6299787005*b)
  return [.2104542553*l+.793617785*m-.0040720468*s,
    1.9779984951*l-2.428592205*m+.4505937099*s,
    .0259040371*l+.7827717662*m-.808675766*s]
}

const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])

export function seriesPalette(count,primary,surface,swatches=__HSCREDIT_SWATCHES__){
  if(!count)return []
  const colors=[primary]
  if(count===1)return colors
  const dark=contrast('#ffffff',surface)>contrast('#111827',surface)
  const ink=dark?'#ffffff':'#111827',minContrast=dark?4:3
  const candidates=[]
  // 保留原有 30 组的配色顺序，更多分组可使用中间色阶。
  const weights=count>30?[0,.2,.4,.6,.1,.3,.5,.7]:[0,.2,.4,.6]
  for(const color of new Set([primary,...swatches])){
    // 在深浅主题下补足小图例和散点的对比度，保留原色优先级。
    let base=color
    while(contrast(base,surface)<minContrast)base=mix(base,ink,.12)
    for(const [index,weight] of weights.entries()){
      const shade=weight?mix(base,ink,weight):base
      candidates.push({shade,lab:oklab(shade),derived:weight>0,extra:index>=4,gap:Infinity})
    }
  }
  while(colors.length<count){
    const last=oklab(colors.at(-1))
    let best,bestScore=0
    for(const candidate of candidates){
      candidate.gap=Math.min(candidate.gap,distance(candidate.lab,last))
      if(candidate.extra&&colors.length<30)continue
      // 给衍生色的得分设上限，优先用色差足够大的原卡颜色。
      const score=candidate.derived?Math.min(.105,candidate.gap*.85):candidate.gap
      if(score>bestScore||(score===bestScore&&candidate.gap>(best?.gap||0))){
        best=candidate
        bestScore=score
      }
    }
    if(!best)break
    colors.push(best.shade)
  }
  // 原色阶用完后，按固定间距轮换混合已选颜色，避免对数百个新色反复计算色差。
  if(colors.length<count){
    const baseCount=colors.length,used=new Set(colors.map(c=>c.toLowerCase()))
    for(let step=1;step<baseCount&&colors.length<count;step++){
      for(let i=0;i<baseCount&&colors.length<count;i++){
        const shade=mix(colors[i],colors[(i+step)%baseCount],.25)
        if(used.has(shade)||contrast(shade,surface)<minContrast)continue
        used.add(shade)
        colors.push(shade)
      }
    }
  }
  return colors
}

// 先取未筛选的全部类别，避免按散点的随机抽样顺序或单个子图的可见分组分配颜色。
export function groupNames(result){
  if(!result?.target)return []
  const names=new Set()
  for(const dist of result.distributions||[]){
    for(const row of dist.by_group||[])names.add(row['分组标签'])
  }
  for(const pair of result.pairs||[]){
    for(const row of pair.density||[])names.add(row['标签'])
  }
  for(const point of result.points||[])names.add(point.label)
  return [...names]
}

export function seriesColor(name,groups,good,bad){
  if(groups.has(name))return groups.get(name)
  if(name==='好样本')return good
  if(name==='坏样本'||name==='坏样本率')return bad
}

// 饼图通常按频数排序，堆叠图按类别顺序排列。按名称取色不改变图例和数据顺序。
export function categoryColors(names,palette){
  const order=[...new Set(names)].sort()
  return new Map(order.map((name,i)=>[name,palette[i]]))
}
