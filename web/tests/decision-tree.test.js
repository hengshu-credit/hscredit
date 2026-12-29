import {test} from 'node:test'
import assert from 'node:assert/strict'
import {anchoredTreeView,decisionTreeLayout} from '../src/decision-tree.js'

const measure=text=>Array.from(text).reduce((width,c)=>width+(c.charCodeAt(0)>127?12:7),0)
const root={node_id:0,depth:0,column:0,n_samples:10,bad_rate:.2,sample_pct:1,gini:.32,lift:1,is_leaf:true,condition:'叶子节点'}

test('缩放后分裂或剪枝，滚动视口仍能放在原来的位置，节点中心不变',()=>{
  const anchor={id:5,x:330,y:225,left:660,top:45,width:960,height:620,scale:2.25}
  for(const [x,y] of [[45,10],[1340,520]]){
    const node={node_id:5,x,y,height:132}
    const {left,top,style}=anchoredTreeView({nodes:[node]},anchor)
    assert.equal(x*anchor.scale+parseFloat(style.paddingLeft)-left,anchor.x)
    assert.equal((y+node.height/2)*anchor.scale+parseFloat(style.paddingTop)-top,anchor.y)
    assert.ok(parseFloat(style.minWidth)>=left+anchor.width)
    assert.ok(parseFloat(style.minHeight)>=top+anchor.height)
  }
  assert.equal(anchoredTreeView({nodes:[]},anchor),null)
})

test('根剪枝保留唯一节点，统计开关只改变卡片内容与高度',()=>{
  const tree={nodes:[root],edges:[]}
  const full=decisionTreeLayout(tree,measure)
  assert.equal(full.levels,1)
  assert.equal(full.nodes[0].x,full.width/2)
  assert.deepEqual(full.nodes[0].metrics,[['GINI指数','0.3200'],['样本总数','10'],['样本占比','100.00%'],['坏样本率','20.00%'],['LIFT指标','1.00']])
  const noGini=decisionTreeLayout(tree,measure,{show_gini:false})
  assert.deepEqual(noGini.nodes[0].metrics,full.nodes[0].metrics.slice(1))
  const compact=decisionTreeLayout(tree,measure,{show_stats:false})
  assert.ok(compact.height<noGini.height&&noGini.height<full.height)
  assert.deepEqual(compact.nodes[0].metrics,[])
  assert.ok(!('lines' in root))
})

test('二叉树长切点在标题和分支上统一显示，保留完整条件、精度和缺失方向',()=>{
  const cut='0.15583351254463196'
  const condition='评分 ≤ '+cut,label='≤ '+cut+'（含缺失）'
  const tree={nodes:[{...root,is_leaf:false,column:.5,condition,threshold_text:cut,split_feature:'评分'},
    {...root,depth:1,node_id:2,column:1},{...root,depth:1,node_id:1,column:0}],
  edges:[{source:0,target:1,label},{source:0,target:2,label:'> '+cut}]}
  const {nodes,edges}=decisionTreeLayout(tree,measure)
  assert.equal(nodes[0].condition,condition)
  assert.deepEqual(nodes[0].lines,['评分 ≤ 0.155834'])
  assert.equal(edges[0].label,label)
  assert.deepEqual(edges[0].lines,['≤ 0.155834（含缺失）'])
  assert.equal(edges[0].target.node_id,1)
  assert.equal((nodes[1].x+nodes[2].x)/2,nodes[0].x)
})

test('多叉树按布局列和真实编号连接，长字段与长类别分支不覆盖相邻卡片',()=>{
  const title='SEON.email_details.'+'account_aggregates.personal.'.repeat(8)+'ecommerce.checked (3 路)'
  const category='商品组别（'+'百货、数码、家电、'.repeat(6)+'其他）或缺失'
  const tree={nodes:[{...root,is_leaf:false,column:1,condition:title},...[3,5,8].map((id,column)=>({...root,depth:1,column,node_id:id,n_samples:column}))],
    edges:[3,5,8].map((id,i)=>({source:0,target:id,label:i?'其他类别':category,manual:true}))}
  const {nodes,edges,width,height,cardWidth}=decisionTreeLayout(tree,measure)
  assert.equal(nodes[0].condition,title)
  assert.ok(nodes[0].lines.at(-1).endsWith('checked (3 路)'))
  assert.equal(edges[0].label,category)
  assert.ok(edges[0].lines.at(-1).endsWith('或缺失'))
  assert.equal(nodes[1].metrics.find(([label])=>label==='坏样本率')[1],'—')
  for(const edge of edges){
    assert.ok(edge.manual)
    assert.ok(edge.y-edge.labelHeight/2>edge.source.y+edge.source.height)
    assert.ok(edge.y+edge.labelHeight/2<edge.target.y)
    assert.ok(edge.labelWidth<cardWidth)
    assert.ok(edge.target.x+cardWidth/2<width&&edge.target.y+edge.target.height<height)
    assert.ok(edge.target.x-cardWidth/2>=0)
  }
  for(const node of nodes)for(const line of node.lines)assert.ok(measure(line)<=cardWidth-52)
})
