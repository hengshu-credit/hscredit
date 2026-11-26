import test from 'node:test'
import assert from 'node:assert/strict'
import {arrangeNodes,nodeSize,portPosition} from '../src/flow-graph.js'
import {routePolylines} from '../src/flow-routing.js'

const catalog={data:{output:'frame'},labels:{output_ports:[{id:'out',type:'label_config'},{id:'data',type:'frame'}]},fields:{output:'frame',input_ports:[{id:'in'},{id:'in_2'},{id:'labels'}]},step:{inputs:['frame'],output:'frame'}}
function segments(path){return path.slice(1).map((p,i)=>[path[i],p])}
function hits([a,b],{x,y,width,height}){
  const left=x-width/2,right=x+width/2,top=y-height/2,bottom=y+height/2
  return a.x===b.x?a.x>left&&a.x<right&&Math.max(a.y,b.y)>top&&Math.min(a.y,b.y)<bottom:
    a.y>top&&a.y<bottom&&Math.max(a.x,b.x)>left&&Math.min(a.x,b.x)<right
}
function crosses([a,b],[c,d]){
  if(a.x===b.x&&c.y===d.y)return a.x>Math.min(c.x,d.x)&&a.x<Math.max(c.x,d.x)&&c.y>Math.min(a.y,b.y)&&c.y<Math.max(a.y,b.y)
  if(a.y===b.y&&c.x===d.x)return crosses([c,d],[a,b])
  return false
}
test('跨三层组的折线避开节点和标题，独立输入不会穿过同组的标签连线',()=>{
  for(const direction of ['LR','TB']){
    const graph={direction,nodes:['src','derive','rule','fields','split','model','report'].map((id,i)=>({id,op:({src:'data',rule:'labels',fields:'fields'})[id]||'step',x:i*40,y:30,...nodeSize()})),
      edges:[['src','derive'],['derive','fields'],['rule','fields','labels'],['fields','split'],['split','model'],['model','report']].map(([source,target,slot])=>({source,target,target_port:slot||'in'})),
      groups:[{id:'all',title:'整体流程',children:['prep','split','models']},{id:'prep',title:'特征工程',children:['rule','fields']},
        {id:'models',title:'模型',children:['model','output']},{id:'output',title:'报告',children:['report']}]}
    const edges=structuredClone(graph.edges),boxes=arrangeNodes(graph,catalog,direction)
    const paths=routePolylines(graph,catalog)
    for(const [i,e] of graph.edges.entries()){
      const path=paths[i]
      assert.ok(path?.length>=2,e.source+' → '+e.target)
      assert.deepEqual(path[0],portPosition(boxes.get(e.source),'out',0,e.source==='rule'?2:1,direction))
      for(const seg of segments(path)){
        assert.ok(seg[0].x===seg[1].x||seg[0].y===seg[1].y)
        for(const n of graph.nodes)assert.equal(hits(seg,n),false,e.source+' → '+e.target+' 穿过 '+n.id)
        for(const g of graph.groups)assert.equal(hits(seg,{x:g.x,y:g.y-g.height/2+14,width:g.title.length*12,height:18}),false)
      }
    }
    assert.ok(!segments(paths[1]).some(s=>segments(paths[2]).some(t=>crosses(s,t))))
    assert.deepEqual(graph.edges,edges)
    assert.deepEqual(arrangeNodes(graph,catalog,direction),boxes)
    assert.deepEqual(routePolylines(graph,catalog),paths)
  }
})
test('绕开不相关的组框，并为逆向回连保留进出端口的方向',()=>{
  const graph={direction:'LR',nodes:[{id:'a',op:'data',x:700,y:50},{id:'b',op:'step',x:80,y:50}],
    edges:[{source:'a',target:'b'}],groups:[{id:'other',title:'旁路',children:[],x:380,y:50,width:220,height:190}]}
  const [path]=routePolylines(graph,catalog)
  assert.ok(path[1].x>path[0].x)
  assert.ok(path.at(-2).x<path.at(-1).x)
  for(const s of segments(path))assert.equal(hits(s,graph.groups[0]),false)
})

test('大小不同的分组与节点按分叉端口排序，重新排版保持同一顺序',()=>{
  const spec={...catalog,split:{output_ports:[{id:'first'},{id:'last'}]}}
  for(const direction of ['LR','TB']){
    const g={direction,nodes:['s','a','b','c','end'].map((id,i)=>({id,op:i?'step':'split',x:i,y:i})),
      groups:[{id:'pair',title:'甲组',x:900,y:900,children:['a','b']}],
      edges:[{source:'s',source_port:'first',target:'a'},{source:'a',target:'b'},{source:'s',source_port:'last',target:'c'},
        {source:'c',target:'end'},{source:'b',target:'end'}]}
    const boxes=arrangeNodes(g,spec,direction),axis=direction==='LR'?'y':'x',size=direction==='LR'?'height':'width'
    assert.ok(boxes.get('pair')[axis]+boxes.get('pair')[size]/2<boxes.get('c')[axis]-boxes.get('c')[size]/2)
    assert.deepEqual(arrangeNodes(g,spec,direction),boxes)
  }
})
