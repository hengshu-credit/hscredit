// 为普通折线规划正交通道，横纵布局共享以流程方向为 x 轴的坐标系。
import {inputPorts,nodeSize,outputPorts,portPosition} from './flow-graph.js'

const clearance=8
const distance=(a,b)=>Math.abs(a.x-b.x)+Math.abs(a.y-b.y)
function rectangle(box,pad,vertical){
  const low={x:box.x-box.width/2-pad,y:box.y-box.height/2-pad}
  const high={x:box.x+box.width/2+pad,y:box.y+box.height/2+pad}
  return vertical?{left:low.y,right:high.y,top:low.x,bottom:high.x}:{left:low.x,right:high.x,top:low.y,bottom:high.y}
}
function intersects(a,b,r){
  if(a.x===b.x)return a.x>r.left&&a.x<r.right&&Math.max(a.y,b.y)>r.top&&Math.min(a.y,b.y)<r.bottom
  return a.y>r.top&&a.y<r.bottom&&Math.max(a.x,b.x)>r.left&&Math.min(a.x,b.x)<r.right
}
function simplify(points){
  const result=[]
  for(const p of points){
    const b=result.at(-1),a=result.at(-2)
    if(b&&p.x===b.x&&p.y===b.y)continue
    if(a&&((a.x===b.x&&b.x===p.x)||(a.y===b.y&&b.y===p.y)))result.pop()
    result.push(p)
  }
  return result
}
function segment(a,b){
  const horizontal=a.y===b.y
  return {horizontal,at:horizontal?a.y:a.x,low:horizontal?Math.min(a.x,b.x):Math.min(a.y,b.y),high:horizontal?Math.max(a.x,b.x):Math.max(a.y,b.y)}
}
function wireCost(a,b,wires){
  const s=segment(a,b)
  let cost=s.high-s.low
  for(const w of wires){
    if(w.horizontal===s.horizontal){
      if(w.at===s.at)cost+=2*Math.max(0,Math.min(s.high,w.high)-Math.max(s.low,w.low))
    }else if(w.at>s.low&&w.at<=s.high&&s.at>w.low&&s.at<w.high)cost+=w.crossingCost
  }
  return cost
}

function lowerBound(values,value){
  let low=0,high=values.length
  while(low<high){
    const mid=(low+high)>>1
    if(values[mid]<value)low=mid+1
    else high=mid
  }
  return low
}

// 同一行/列的相邻网格边共用障碍与交叉代价，避免每次从不同方向到达时重复扫描所有连线。
function trackCosts(coords,at,horizontal,boxes,wires){
  const costs=coords.slice(1).map((v,i)=>v-coords[i])
  for(const r of boxes){
    if(horizontal?(at<=r.top||at>=r.bottom):(at<=r.left||at>=r.right))continue
    costs.fill(Infinity,lowerBound(coords,horizontal?r.left:r.top),lowerBound(coords,horizontal?r.right:r.bottom))
  }
  for(const w of wires){
    if(horizontal!==w.horizontal){
      if(at<=w.low||at>=w.high)continue
      const i=lowerBound(coords,w.at)-1
      if(i>=0&&i<costs.length)costs[i]+=w.crossingCost
    }else if(w.at===at){
      const first=Math.max(0,lowerBound(coords,w.low)-1),last=Math.min(costs.length,lowerBound(coords,w.high))
      for(let i=first;i<last;i++)costs[i]+=2*Math.max(0,Math.min(coords[i+1],w.high)-Math.max(coords[i],w.low))
    }
  }
  return costs
}

// 常见的直连和单次绕行优先走短通道。多重障碍堵住通道时，再搜索矩形边界构成的网格。
function findPath(start,end,boxes,wires,limit,forwardOnly=false){
  const xs=new Set([start.x,end.x,(start.x+end.x)/2]),ys=new Set([start.y,end.y,(start.y+end.y)/2])
  for(const r of boxes){xs.add(r.left);xs.add(r.right);ys.add(r.top);ys.add(r.bottom)}
  const inside=p=>!limit||(p.x>=limit.left&&p.x<=limit.right&&p.y>=limit.top&&p.y<=limit.bottom)
  let best=null,bestCost=Infinity,bestWirePenalty=Infinity
  function consider(points){
    const path=simplify(points)
    let cost=(path.length-2)*18,penalty=0
    for(let i=1;i<path.length;i++){
      const a=path[i-1],b=path[i]
      if((forwardOnly&&b.x<a.x)||!inside(b)||boxes.some(r=>intersects(a,b,r)))return
      const segmentCost=wireCost(a,b,wires)
      penalty+=segmentCost-distance(a,b)
      cost+=segmentCost
      if(cost>=bestCost)return
    }
    bestCost=cost;bestWirePenalty=penalty;best=path
  }
  const mid=(start.x+end.x)/2
  if(start.y===end.y)consider([start,end])
  if(bestCost===distance(start,end))return best
  // 多条端口线共享层间空隙时，给中间的竖段留出彼此独立的通道。
  for(const x of [mid,mid-10,mid+10,start.x,end.x])
    consider([start,{x,y:start.y},{x,y:end.y},end])
  if(bestCost<=distance(start,end)+36)return best
  for(const y of ys)consider([start,{x:start.x,y},{x:end.x,y},end])
  if(bestWirePenalty===0)return best
  const x=[...xs].filter(v=>!limit||v>=limit.left&&v<=limit.right).sort((a,b)=>a-b)
  const y=[...ys].filter(v=>!limit||v>=limit.top&&v<=limit.bottom).sort((a,b)=>a-b)
  if(!inside(start)||!inside(end))return null
  // A* 的状态包含到达方向，以实际长度、折点和已有连线的交叉为代价。
  const heap=[],scores=new Map(),previous=new Map(),rows=[],columns=[]
  function push(entry){
    let i=heap.length
    heap.push(entry)
    while(i){
      const parent=(i-1)>>1
      if(heap[parent].rank<=entry.rank)break
      heap[i]=heap[parent];i=parent
    }
    heap[i]=entry
  }
  function pop(){
    const first=heap[0],last=heap.pop()
    if(heap.length){
      let i=0
      while(2*i+1<heap.length){
        let child=2*i+1
        if(child+1<heap.length&&heap[child+1].rank<heap[child].rank)child++
        if(heap[child].rank>=last.rank)break
        heap[i]=heap[child];i=child
      }
      heap[i]=last
    }
    return first
  }
  const state=(ix,iy,axis)=>2*(iy*x.length+ix)+axis
  const sx=x.indexOf(start.x),sy=y.indexOf(start.y),initial=state(sx,sy,0)
  scores.set(initial,0);push({ix:sx,iy:sy,axis:0,id:initial,cost:0,rank:distance(start,end)})
  while(heap.length){
    const here=pop()
    if(here.rank>=bestCost)return best
    if(scores.get(here.id)!==here.cost)continue
    const a={x:x[here.ix],y:y[here.iy]}
    if(a.x===end.x&&a.y===end.y){
      const path=[a]
      for(let id=here.id;previous.has(id);){
        id=previous.get(id)
        const cell=Math.floor(id/2)
        path.push({x:x[cell%x.length],y:y[Math.floor(cell/x.length)]})
      }
      return simplify(path.reverse())
    }
    for(const [dx,dy,axis] of [[1,0,0],[-1,0,0],[0,1,1],[0,-1,1]]){
      const ix=here.ix+dx,iy=here.iy+dy
      if(ix<0||iy<0||ix>=x.length||iy>=y.length)continue
      if(forwardOnly&&(dx<0||x[ix]>end.x))continue
      const b={x:x[ix],y:y[iy]}
      const track=axis===0?(rows[iy]??=trackCosts(x,y[iy],true,boxes,wires)):(columns[ix]??=trackCosts(y,x[ix],false,boxes,wires))
      const step=track[axis===0?Math.min(ix,here.ix):Math.min(iy,here.iy)]
      const id=state(ix,iy,axis),cost=here.cost+step+(axis===here.axis?0:18)
      if(cost>=(scores.get(id)??Infinity))continue
      scores.set(id,cost);previous.set(id,here.id)
      push({ix,iy,axis,id,cost,rank:cost+distance(b,end)})
    }
  }
  return best
}

export function routePolylines(graph,catalog){
  const vertical=graph.direction==='TB',orient=p=>vertical?{x:p.y,y:p.x}:p
  const groups=graph.groups||[],parent=new Map(),anchors=new Map(),walls=[],titles=new Map()
  for(const g of groups){
    for(const id of g.children)parent.set(id,g)
    const width=Math.min(g.width,Math.max(30,Array.from(g.title||'分组').length*13+10))
    titles.set(g.id,rectangle({x:g.x,y:g.y-g.height/2+14,width,height:22},1,vertical))
  }
  function ancestors(id){
    const set=new Set()
    for(let g=parent.get(id);g&&!set.has(g);g=parent.get(g.id))set.add(g)
    return set
  }
  for(const n of graph.nodes){
    const box={...n,...nodeSize(n)}
    walls.push({...rectangle(box,clearance,vertical),id:n.id})
    const ports={}
    for(const [side,list] of [['in',inputPorts(n,catalog,graph)],['out',outputPorts(n,catalog,graph)]]){
      ports[side]=new Map(list.map((p,i)=>[p.id,orient(portPosition(box,side,i,list.length,graph.direction))]))
    }
    anchors.set(n.id,ports)
  }
  const edges=graph.edges.map((e,index)=>({e,index,from:anchors.get(e.source)?.out.get(e.source_port||'out'),to:anchors.get(e.target)?.in.get(e.target_port||'in')}))
    .filter(link=>link.from&&link.to).sort((a,b)=>distance(a.from,a.to)-distance(b.from,b.to))
  const result=new Array(graph.edges.length),wires=[]
  for(const {e,index,from,to} of edges){
    const sourceGroups=ancestors(e.source),targetGroups=ancestors(e.target)
    const common=[...sourceGroups].find(g=>targetGroups.has(g))
    const boxes=[...walls]
    for(const g of groups){
      if(sourceGroups.has(g)||targetGroups.has(g))boxes.push(titles.get(g.id))
      else boxes.push(rectangle(g,4,vertical))
    }
    function lead(port,sign,id){
      for(const step of [16,clearance+1]){
        const p={x:port.x+sign*step,y:port.y}
        if(!boxes.some(r=>r.id!==id&&intersects(port,p,r)))return p
      }
    }
    const start=lead(from,1,e.source),end=lead(to,-1,e.target)
    if(!start||!end)continue
    // 汇入同一节点的多条线优先保持上下端口次序，即使需要多绕一个节点。
    const port=e.target_port||'in', bounds=common&&rectangle(common,-2,vertical)
    const occupied=wires.map(w=>({...w,crossingCost:w.target===e.target&&w.port!==port?Math.max(1024,2*distance(from,to)):96}))
    // 优先走向下游；同锚点允许汇合，只有绕障确实需要时才退回可折返的搜索。
    const path=(start.x<=end.x&&findPath(start,end,boxes,occupied,bounds,true))||findPath(start,end,boxes,occupied,bounds)
    if(!path)continue
    const points=simplify([from,...path,to])
    result[index]=points.map(orient)
    for(let i=1;i<points.length;i++)wires.push({...segment(points[i-1],points[i]),target:e.target,port})
  }
  return result
}
