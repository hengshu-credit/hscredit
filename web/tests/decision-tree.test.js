import {test} from 'node:test'
import assert from 'node:assert/strict'
import {anchoredTreeView,decisionTreeLayout,fitTreeView,treePanelSize} from '../src/decision-tree.js'

const measure=text=>Array.from(text).reduce((width,c)=>width+(c.charCodeAt(0)>127?12:7),0)
const root={node_id:0,depth:0,column:0,n_samples:10,bad_count:2,bad_rate:.2,sample_pct:1,gini:.32,lift:1,risk_reject_ratio:null,is_leaf:true,condition:'叶子节点'}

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
  assert.deepEqual(full.nodes[0].metrics,[['GINI系数','0.3200'],['样本总数','10 (100.00%)'],['坏样本数','2 (20.00%)'],['LIFT指标','1.00'],['风险拒绝比','—']])
  assert.deepEqual(full.amountNodes,[])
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

test('订单和金额同一节点按各自的总体占比和节点坏率显示，标题和分支保持一致',()=>{
  const amount={n_samples:4087203,bad_count:580611,bad_rate:580611/4087203,sample_pct:1,gini:.2438,lift:1,risk_reject_ratio:null}
  const tree={nodes:[{...root,is_leaf:false,condition:'评分 ≤ 15',column:.5,amount},
    {...root,node_id:1,depth:1,n_samples:8,sample_pct:.8,bad_count:1,bad_rate:.125,lift:.625,gini:.21875,risk_reject_ratio:-1.875,
      amount:{...amount,n_samples:376908700000220.50,sample_pct:.25,bad_count:234.5,bad_rate:.001,risk_reject_ratio:1.75}},
    {...root,node_id:2,depth:1,column:1,n_samples:2,sample_pct:.2,bad_count:1,bad_rate:.5,
      amount:{...amount,n_samples:0,sample_pct:0,bad_count:0,bad_rate:0,risk_reject_ratio:0}}],
    edges:[{source:0,target:1,label:'≤ 15'},{source:0,target:2,label:'> 15'}]}
  const layout=decisionTreeLayout(tree,measure)
  const {nodes,amountNodes}=layout
  assert.deepEqual(nodes[1].metrics,[['GINI系数','0.2188'],['样本总数','8 (80.00%)'],['坏样本数','1 (12.50%)'],['LIFT指标','0.63'],['风险拒绝比','-187.50%']])
  assert.deepEqual(amountNodes[0].metrics,[['GINI系数','0.2438'],['样本总数','4,087,203.00 (100.00%)'],['坏样本数','580,611.00 (14.21%)'],['LIFT指标','1.00'],['风险拒绝比','—']])
  assert.equal(amountNodes[1].metrics[1][1],'376,908,700,000,220.50 (25.00%)')
  assert.deepEqual(amountNodes[1].metrics.at(-1),['风险拒绝比','175.00%'])
  assert.deepEqual(amountNodes[2].metrics.map(row=>row[1]),['—','0.00 (0.00%)','0.00 (—)','—','0.00%'])
  const geometry=row=>[row.node_id,row.x,row.y,row.header,row.height,row.lines]
  assert.deepEqual(nodes.map(geometry),amountNodes.map(geometry))
  for(const [cards,offset] of [[nodes,layout.orderOffset],[amountNodes,layout.amountOffset]]){
    for(const card of cards)for(const [label,value] of card.metrics){
      assert.ok(offset-4-measure(label+':')>-layout.cardWidth/2)
      assert.ok(offset+4+measure(value)<layout.cardWidth/2)
    }
  }
  const noStats=decisionTreeLayout(tree,measure,{show_stats:false})
  assert.deepEqual(noStats.amountNodes[0].metrics,[])
  assert.deepEqual(decisionTreeLayout(tree,measure,{show_gini:false}).amountNodes[0].metrics,amountNodes[0].metrics.slice(1))
})

test('对比依容器宽度切换左右和上下布局，全屏时为标题、间隔及边框预留空间',()=>{
  const layout={width:1800,height:800}
  for(const width of [360,780,1150,1680,2400])for(const compare of [true,false]){
    const size=treePanelSize(layout,width,774,compare,true)
    assert.equal(size.sideBySide,compare&&width>=1480)
    const view=fitTreeView(layout,size.width,size.height,'fit')
    const columns=size.sideBySide?2:1,rows=compare&&!size.sideBySide?2:1
    assert.ok((view.width+2)*columns+(columns-1)*12<=width+1e-6)
    assert.ok((view.height+2+(compare?34:0))*rows+(rows-1)*12<=774+1e-6)
  }
  assert.equal(treePanelSize({width:600},1180,620,true).sideBySide,true)
})

test('多叉树按布局列和真实编号连接，长字段与长类别分支不覆盖相邻卡片',()=>{
  const title='SEON.email_details.'+'account_aggregates.personal.'.repeat(8)+'ecommerce.checked (3 路)'
  const category='商品组别（'+'百货、数码、家电、'.repeat(6)+'其他）或缺失'
  const tree={nodes:[{...root,is_leaf:false,column:1,condition:title},...[3,5,8].map((id,column)=>({...root,depth:1,column,node_id:id,n_samples:column,bad_count:0}))],
    edges:[3,5,8].map((id,i)=>({source:0,target:id,label:i?'其他类别':category,manual:true}))}
  const {nodes,edges,width,height,cardWidth}=decisionTreeLayout(tree,measure)
  assert.equal(nodes[0].condition,title)
  assert.ok(nodes[0].lines.at(-1).endsWith('checked (3 路)'))
  assert.equal(edges[0].label,category)
  assert.ok(edges[0].lines.at(-1).endsWith('或缺失'))
  assert.equal(nodes[1].metrics.find(([label])=>label==='坏样本数')[1],'0 (—)')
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
