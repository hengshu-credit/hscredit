// Matplotlib 已按子树宽度排好列。这里按网页字号换行，逐层留出卡片和分支标签的空间。
const lineHeight=17, margin=16

// 先求出让指定卡片中心不动所需的偏移，整树视图再将其限制在可用留白内。
export function anchoredTreeView(layout,anchor){
  const node=layout.nodes.find(n=>n.node_id===anchor.id)
  if(!node)return null
  function axis(position,center,scroll,size){
    const delta=position+scroll-center*anchor.scale
    const offset=scroll+Math.max(0,-delta)
    return {padding:Math.max(0,delta),scroll:offset,min:Math.ceil(offset+size)}
  }
  const x=axis(anchor.x,node.x,anchor.left,anchor.width)
  const y=axis(anchor.y,node.y+node.height/2,anchor.top,anchor.height)
  return {x:x.padding-x.scroll,y:y.padding-y.scroll,left:x.scroll,top:y.scroll,style:{
    width:'max-content',minWidth:x.min+'px',minHeight:y.min+'px',
    paddingLeft:x.padding+'px',paddingTop:y.padding+'px',
  }}
}

export function fitTreeView(layout,width,height,zoom,anchor){
  const max=Math.min(width/layout.width,height/layout.height)
  const scale=Math.min(zoom==='fit'?max:zoom,max)
  const w=layout.width*scale,h=layout.height*scale
  const desired=anchor&&anchoredTreeView(layout,{...anchor,scale,width,height,left:0,top:0})
  const frameHeight=Math.min(height,Math.ceil(h+Math.max(0,desired?.y??0)))
  const clamp=(value,space)=>Math.max(0,Math.min(value??space/2,space))
  return {scale,max,width:w,height:h,frameHeight,
    x:clamp(desired?.x,width-w),y:clamp(desired?.y,frameHeight-h)}
}
function wrap(value,width,measure,limit){
  let text=String(value).replace(/\s+/g,' ').trim()
  const lines=[]
  while(measure(text)>width){
    // 超长字段保留结尾的区分信息和切点，完整条件始终可悬停查看。
    if(lines.length===limit-1){
      let tail=''
      for(const c of Array.from(text.slice(-width)).reverse()){
        if(measure('…'+c+tail)>width)break
        tail=c+tail
      }
      return [...lines,'…'+tail]
    }
    let line='',boundary=0
    for(const char of text){
      if(line&&measure(line+char)>width)break
      line+=char
      if(/[ _]/.test(char)||char==='.'&&!/\d\.$/.test(line))boundary=line.length
    }
    const end=boundary>line.length/2?boundary:line.length
    lines.push(text.slice(0,end).trimEnd())
    text=text.slice(end).trimStart()
  }
  return [...lines,text]
}

// 只缩短二叉树的长浮点切点，不改动类别名、区间、节点编号或返回的原值。
function threshold(node){
  const text=node.threshold_text
  return text?.length>10&&text.includes('.')&&Number.isFinite(Number(text))
    ?String(Number(Number(text).toPrecision(6))):text
}

function metrics(node,options){
  if(options.show_stats===false)return []
  const pct=n=>(100*n).toFixed(2)+'%'
  const rows=[
    ['样本总数',node.n_samples.toLocaleString('zh-CN')],
    ['样本占比',pct(node.sample_pct)],
    ['坏样本率',node.n_samples?pct(node.bad_rate):'—'],
    ['LIFT指标',node.n_samples?node.lift.toFixed(2):'—'],
  ]
  if(options.show_gini!==false)rows.unshift(['GINI指数',node.n_samples?node.gini.toFixed(4):'—'])
  return rows
}

export function decisionTreeLayout(tree,measure,options={}){
  const levels=[],byId=new Map()
  let width=178,columns=0
  for(const node of tree.nodes){
    const cut=threshold(node)
    const title=cut!==node.threshold_text?node.split_feature+' ≤ '+cut:node.condition
    byId.set(node.node_id,{...node,title,cut})
    width=Math.max(width,Math.min(238,Math.ceil(measure(title))+54))
    columns=Math.max(columns,node.column)
  }
  const nodes=[...byId.values()]
  for(const node of nodes){
    const level=levels[node.depth]??={header:32,gap:0}
    node.lines=wrap(node.title,width-52,measure,4)
    level.header=Math.max(level.header,node.lines.length*lineHeight+10)
    node.metrics=metrics(node,options)
    node.x=margin+width/2+node.column*(width+18)
  }
  const edges=tree.edges.map(edge=>{
    const source=byId.get(edge.source),target=byId.get(edge.target)
    const label=source.cut!==source.threshold_text?edge.label.replace(source.threshold_text,source.cut):edge.label
    const lines=wrap(label,width-24,measure,2)
    const labelWidth=Math.ceil(Math.max(...lines.map(measure)))+14
    const labelHeight=lines.length*lineHeight+4
    const level=levels[target.depth]
    level.gap=Math.max(level.gap,labelHeight+36)
    return {...edge,source,target,lines,labelWidth,labelHeight}
  })
  const rowCount=nodes[0].metrics.length
  const body=rowCount?10+rowCount*19:0
  let y=margin
  for(const level of levels){
    level.y=y+level.gap
    y=level.y+level.header+body
  }
  for(const node of nodes){
    const level=levels[node.depth]
    node.y=level.y
    // 同层只共享顶边和下一层的起点，叶子不继承长分裂条件撑高的标题。
    node.header=node.is_leaf?32:level.header
    node.height=node.header+body
  }
  for(const edge of edges){
    // 标签与子卡片对齐，避免多叉树的长类别组在父节点附近重叠。
    const {source,target}=edge
    edge.y=target.y-9-edge.labelHeight/2
    edge.path='M'+source.x+' '+(source.y+source.height)+' L'+target.x+' '+(edge.y-edge.labelHeight/2)+' V'+target.y
  }
  return {nodes,edges,levels:levels.length,cardWidth:width,width:Math.ceil(2*margin+width+columns*(width+18)),height:y+margin}
}
