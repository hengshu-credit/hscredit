import test from 'node:test'
import assert from 'node:assert/strict'
import {effectScope,ref,nextTick} from 'vue'
import {beginTreeEdit,nodeEditDraft,treeEditPayload,treeEditRow} from '../src/tree-edits.js'
import {decisionTreeLayout,fitTreeView} from '../src/decision-tree.js'
import {useStrategyPreview} from '../src/strategy-preview.js'

const fields=[{name:'评分',kind:'numeric'},{name:'次数',kind:'numeric'},{name:'渠道',kind:'category'}]
test('图上重分裂只使用当前字段和条件，不继承旧的缺失分支序号和继续生长设置',()=>{
  const original=draft({feature:'次数',thresholds:[1,2,3],missing_branch:3,grow:true})
  const row=nodeEditDraft(original,'multiway')
  const parse=changes=>treeEditPayload({...row,...changes},'multiway',fields)
  assert.deepEqual(parse({values:'[10]'}),{action:'split',node:5,feature:'次数',thresholds:[10],missing_separate:true})
  assert.deepEqual(parse({feature:'渠道',categories:'[["甲"],["乙"]]'}),{action:'split',node:5,feature:'渠道',category_groups:[['甲'],['乙']],missing_separate:true})
  assert.deepEqual(parse({splitMode:'feature'}),{action:'split',node:5,feature:'次数',split_mode:'feature',missing_separate:true})
  assert.deepEqual(parse({splitMode:'auto'}),{action:'split',node:5,split_mode:'auto',missing_separate:true})
  assert.throws(()=>parse({values:''}),/阈值/)
  assert.deepEqual(parse({values:'[]'}),{action:'split',node:5,feature:'次数',thresholds:[],missing_separate:true})
  assert.equal(original.missingBranch,3)
  assert.equal(original.grow,true)
  const groups=nodeEditDraft(draft({feature:'渠道',category_groups:[['甲'],['乙']],missing_separate:true}),'multiway')
  assert.deepEqual(JSON.parse(groups.categories),[['甲'],['乙'],[null]])
  const binary=draft({feature:'评分',threshold:1,missing_left:true})
  assert.equal(nodeEditDraft(binary,'binary'),binary)
})
function draft(split){
  const rows=[]
  beginTreeEdit(rows,[],{action:'split',node:5,split})
  return rows[0]
}
test('二叉编辑使用真实精度，保留原特征的缺失方向，换字段或改用自动选点清除旧方向',()=>{
  const split={feature:'评分',threshold:0.15583351254463196,missing_left:true}
  const row=draft(split)
  assert.equal(row.values,String(split.threshold))
  assert.deepEqual(treeEditPayload(row,'binary',fields),{action:'split',node:5,...split})
  row.values='0'
  assert.deepEqual(treeEditPayload(row,'binary',fields),{action:'split',node:5,...split,threshold:0})
  assert.equal(treeEditPayload({...row,feature:'次数'},'binary',fields).missing_left,undefined)
  assert.equal(treeEditPayload({...row,splitMode:'feature'},'binary',fields).missing_left,undefined)
})

test('多叉节点按原始数值数组和类别组回填，代码编辑器支持多行格式与旧草稿',()=>{
  const numeric={feature:'次数',thresholds:[-2.5,0,3.1298574],missing_branch:1}
  const row=draft(numeric)
  assert.deepEqual(JSON.parse(row.values),numeric.thresholds)
  const parse=values=>treeEditPayload({...row,values},'multiway',fields)
  assert.deepEqual(parse(JSON.stringify(numeric.thresholds,null,2)),{action:'split',node:5,...numeric})
  assert.deepEqual(parse(' -2.5，0, 3.1298574 ').thresholds,numeric.thresholds)
  for(const invalid of ['[2,2]','[]','[0,]','[null]','[true]','["1"]','[1e500]','[[1]]','[3,1]'])assert.throws(()=>parse(invalid))
  const category={feature:'渠道',category_groups:[['甲'],[null],['乙','丙']],missing_separate:true}
  const categories=draft(category)
  assert.deepEqual(JSON.parse(categories.categories),category.category_groups)
  assert.deepEqual(treeEditPayload(categories,'multiway',fields),{action:'split',node:5,...category})
})

test('同一层的短叶标题只占一行，整树在不同窗口和缩放比例下全部可见',()=>{
  const base={n_samples:10,sample_pct:.5,bad_rate:.1,lift:1,gini:.18}
  const node=(node_id,depth,column,is_leaf)=>({...base,node_id,depth,column,is_leaf,condition:is_leaf?'叶子节点':'较长的特征名'.repeat(10)+' ≤ 1.5'})
  const tree={nodes:[node(0,0,1),node(1,1,0,true),node(2,1,1.5),node(3,2,1,true),node(4,2,2,true)],
    edges:[[0,1],[0,2],[2,3],[2,4]].map(([source,target])=>({source,target,label:'分支'}))}
  const layout=decisionTreeLayout(tree,text=>text.length*12)
  const leaf=layout.nodes[1],branch=layout.nodes[2]
  assert.equal(leaf.lines.length,1)
  assert.equal(leaf.header,32)
  assert.ok(leaf.header<branch.header&&leaf.height<branch.height)
  for(const [w,h] of [[360,440],[860,620],[2100,900]])for(const zoom of [1,.5,3,'fit']){
    const v=fitTreeView(layout,w,h,zoom,{id:2,x:w-10,y:10})
    assert.ok(v.x>=0&&v.y>=0&&v.x+v.width<=w+1e-6&&v.y+v.height<=v.frameHeight+1e-6&&v.frameHeight<=h)
  }
})

test('多叉树撤销和重做恢复原始切点与缺失开关，保留规范化请求中省略的末尾 null',async t=>{
  const scope=effectScope()
  t.after(()=>scope.stop())
  const config=ref({strategy_mode:'multiway',tree_edits:[]})
  let rows=[],requests=0
  const snapshot=()=>rows.map(row=>({...row}))
  const restore=(edits,source)=>{
    rows=source
    config.value.tree_edits=rows.map(row=>treeEditPayload(row,'multiway',fields))
    assert.deepEqual(config.value.tree_edits,edits)
  }
  const api=async()=>({tree:{nodes:[{node_id:0}]},version:++requests})
  const state=scope.run(()=>useStrategyPreview(config,api,undefined,snapshot))
  const row=nodeEditDraft(draft({feature:'评分',thresholds:[1,2,12],missing_separate:false}),'multiway')
  const apply=async item=>{
    const edits=[treeEditPayload(item,'multiway',fields)]
    await state.applyTreeEdits(edits,new AbortController().signal,()=>restore(edits,[item]))
  }
  await apply(row)
  await apply({...row,values:'[1, 2, 12, null]'})
  assert.deepEqual(config.value.tree_edits[0].thresholds,[1,2,12])
  await state.history.value.restore('undo',restore)
  assert.equal(rows[0].values,'[1,2,12]')
  assert.equal(config.value.tree_edits[0].missing_separate,false)
  await state.history.value.restore('redo',restore)
  assert.equal(rows[0].values,'[1, 2, 12, null]')
  assert.equal(config.value.tree_edits[0].missing_separate,true)
  assert.equal(requests,2)
})

test('手工调整按新顺序预检，首个失效节点定位到行，纠正和应用时只采用最新结果',async t=>{
  const scope=effectScope()
  t.after(()=>scope.stop())
  const config=ref({strategy_mode:'multiway',dataset_id:'A',tree_edits:[]})
  const proposed=ref(null),calls=[]
  const parent={action:'split',node:0,feature:'次数',thresholds:[1,2]}
  const child={action:'prune',node:4}
  const api=async(path,{body})=>{
    const edits=JSON.parse(body).tree_edits
    calls.push(edits)
    if(edits[0]?.node===4)throw Error('第 1 行手工调整失败：节点 4 不存在')
    return {tree:{nodes:[{node_id:0}]},version:calls.length}
  }
  const state=scope.run(()=>useStrategyPreview(config,api,undefined,undefined,()=>proposed.value))
  const wait=()=>new Promise(resolve=>setTimeout(resolve,450))
  await wait()
  const current=state.result.value
  assert.equal(current.version,1)
  proposed.value=[child,parent]
  await nextTick()
  assert.equal(state.checking.value,true)
  await wait()
  assert.deepEqual(state.editFailure.value,{index:0,message:'节点 4 不存在'})
  assert.equal(state.result.value,current)
  assert.equal(state.history.value.canUndo,false)
  proposed.value=[parent,child]
  await nextTick()
  assert.equal(state.editFailure.value,null)
  await wait()
  assert.equal(state.checking.value,false)
  assert.equal(state.result.value,current)
  await state.applyTreeEdits(proposed.value,new AbortController().signal,()=>{
    config.value.tree_edits=proposed.value
    proposed.value=null
  })
  assert.equal(state.result.value.version,3)
  assert.equal(state.history.value.canUndo,true)
  assert.deepEqual(calls,[[],[child,parent],[parent,child]])
})

test('调整未完成、放弃草稿或校验响应过期时，保留原树且不显示旧错误',async t=>{
  const scope=effectScope()
  t.after(()=>scope.stop())
  const config=ref({strategy_mode:'binary',tree_edits:[]})
  const proposed=ref(null)
  const edits=[{action:'prune',node:2}]
  let reject,signal,calls=0
  const api=async(path,options)=>{
    calls++
    if(!JSON.parse(options.body).tree_edits.length)return {tree:{nodes:[{node_id:0}]}}
    signal=options.signal
    return new Promise((resolve,fail)=>{reject=fail})
  }
  const state=scope.run(()=>useStrategyPreview(config,api,undefined,undefined,()=>proposed.value))
  proposed.value=edits
  await nextTick()
  proposed.value=null
  await new Promise(resolve=>setTimeout(resolve,450))
  assert.equal(calls,1)
  const previous=state.result.value
  proposed.value=edits
  await nextTick()
  const applying=state.applyTreeEdits(edits,new AbortController().signal,()=>assert.fail('不能提交旧草稿'))
  proposed.value=null
  await nextTick()
  assert.ok(signal.aborted)
  reject(Error('第 1 行手工调整失败：无效编号'))
  await assert.rejects(applying,/无效编号/)
  assert.equal(state.editFailure.value,null)
  assert.equal(state.checking.value,false)
  assert.equal(state.result.value,previous)
  assert.equal(calls,2)
})

test('撤销和重做同步恢复表单和统计快照，失败不入栈，新分裂清空重做，切换样本清空历史',async t=>{
  const scope=effectScope()
  t.after(()=>scope.stop())
  const config=ref({strategy_mode:'binary',dataset_id:'A',tree_edits:[]})
  const calls=[]
  const api=async(path,{body})=>{
    const edits=JSON.parse(body).tree_edits
    calls.push(edits)
    if(edits.at(-1)?.node===99)throw Error('无效节点')
    return {tree:{nodes:[{node_id:0}]},rows:[{次数:edits.length}]}
  }
  const state=scope.run(()=>useStrategyPreview(config,api))
  const restore=items=>{config.value.tree_edits=items.map(treeEditRow).map(row=>treeEditPayload(row,'binary',fields))}
  const edit=item=>state.applyTreeEdit(item,new AbortController().signal,()=>restore([...config.value.tree_edits,item]))
  const move=direction=>state.history.value.restore(direction,restore)
  await new Promise(resolve=>setTimeout(resolve,300))
  const original=state.result.value
  const split={action:'split',node:0,feature:'评分',threshold:0,missing_left:true}
  await edit(split)
  const first=state.result.value
  await edit({action:'prune',node:0})
  const second=state.result.value
  assert.equal(second.rows[0].次数,2)
  await move('undo')
  assert.equal(state.result.value,first)
  assert.deepEqual(config.value.tree_edits,[split])
  await move('undo')
  assert.equal(state.result.value,original)
  assert.equal(state.history.value.canUndo,false)
  await move('redo')
  await move('redo')
  assert.equal(state.result.value,second)
  await move('undo')
  assert.equal(calls.length,3)
  await assert.rejects(edit({action:'prune',node:99}),/无效节点/)
  assert.ok(state.history.value.canRedo)
  await edit({...split,threshold:2})
  assert.equal(state.history.value.canRedo,false)
  config.value.dataset_id='B'
  await nextTick()
  assert.equal(state.history.value.canUndo,false)
})
