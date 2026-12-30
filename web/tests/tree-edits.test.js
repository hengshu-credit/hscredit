import test from 'node:test'
import assert from 'node:assert/strict'
import {appendTreeEdit,beginTreeEdit,nodeEditDraft,restoreTreeRows,setTreeSeparation,setTreeSplitInput,splitModeGroup,treeEditPayload,treeEditRow,treeRowNumbers,treeSeparation,treeSplitChoice,treeEditFailure,treeEditNotices} from '../src/tree-edits.js'

const fields = [{name:'评分', kind:'numeric'}, {name:'布尔', kind:'numeric', dtype:'boolean'}]
const split = {action:'split', node:2, feature:'评分', values:'0', categories:''}

test('旧草稿回放保留原生编号，新操作和空白行只按新的图上编号定位',()=>{
  const rows=[{...split,id:1,node:26,values:'[1,2,12,null]'},{id:2,node:26,action:'prune'},{id:3,node:null,action:'split'}]
  const restored=restoreTreeRows(rows,true)
  assert.equal(rows[0].nativeNode,undefined)
  assert.equal(restored[2].nativeNode,undefined)
  assert.equal(restoreTreeRows(rows,false),rows)
  for(const row of restored.slice(0,2)){
    const edit=treeEditPayload(row,'multiway',fields)
    assert.equal(edit.node,26)
    assert.equal(edit.node_order,'native')
    assert.deepEqual(treeEditPayload(treeEditRow(edit,0),'multiway',fields),edit)
  }
  const edits=restored.slice(0,2)
  beginTreeEdit(edits,[...edits],{action:'prune',node:7})
  assert.deepEqual(treeEditPayload(edits[2],'multiway',fields),{action:'prune',node:7})
})

test('层序号变化或复用时按行标识显示新编号，只回填仍在图中的同一个节点',()=>{
  const previous={...split,id:1,node:10,values:'[1,2,12,null]',missing:'bins'}
  const removed={...split,id:2,node:6,values:'[1,2,12]',missing:'learn'}
  const rows=[previous,removed]
  const nodes=[{step:10,current:6},{step:6,current:null}]
  assert.deepEqual(treeRowNumbers([removed,previous],rows,nodes),[nodes[1],nodes[0]])
  assert.deepEqual(treeRowNumbers([{...removed,node:1}],rows,nodes),[undefined])
  assert.deepEqual(treeRowNumbers([{...previous,nativeNode:true}],rows,nodes),[undefined])
  const edit={action:'split',node:6,split:{feature:'评分',thresholds:[1,2,12],missing_separate:true}}
  const next=[...rows]
  beginTreeEdit(next,rows,edit,nodes)
  assert.equal(next.at(-1).values,previous.values)
  assert.equal(next.at(-1).node,6)
  const reused=[removed]
  beginTreeEdit(reused,[removed],{...edit,split:{feature:'评分',thresholds:[1,2,12],missing_branch:0}},[nodes[1]])
  assert.equal(nodeEditDraft(reused.at(-1),'multiway').missing,'bins')
})

test('调整表按当前行序提示覆盖，保留合法的重分裂、剪枝、继续生长和切点修改',()=>{
  const rows=['[1,2,12]','[1,2,12,null]','[null,1,2,12]'].map((values,id)=>({...split,id,values}))
  const errors=['','','']
  assert.deepEqual(treeEditNotices(rows,errors),['第 2 行将替换此分裂','第 3 行将替换此分裂',''])
  assert.deepEqual(errors,['','',''])
  for(const next of [{action:'prune'},{splitMode:'grow'},{splitMode:'thresholds'},{node:3}]){
    assert.deepEqual(treeEditNotices([rows[0],{...rows[1],...next}],[]),['',''])
  }
  assert.deepEqual(treeEditNotices(rows,['','阈值不合法','']),['','阈值不合法',''])
  assert.deepEqual(treeEditFailure('策略预览失败：第 2 行手工调整失败：节点 5 不存在'),{index:1,message:'节点 5 不存在'})
  assert.deepEqual(treeEditFailure('第 1 行手工调整缺少字段：分裂字段'),{index:0,message:'缺少字段：分裂字段'})
  assert.equal(treeEditFailure('请先配置主标签'),null)
})

test('多叉手工切点前置或中间标记合并、末尾标记独立，单独标记只区分缺失',()=>{
  const row=nodeEditDraft(split,'multiway')
  const parse=values=>treeEditPayload({...row,values},'multiway',fields)
  const base={action:'split',node:2,feature:'评分'}
  for(const text of ['[null]','[]','[None]','[np.nan]','[""]']){
    assert.deepEqual(parse(text),{...base,thresholds:[],missing_separate:true})
  }
  assert.deepEqual(parse('[1,2,12]'),{...base,thresholds:[1,2,12],missing_separate:true})
  for(const index of [0,1,2,3]){
    const thresholds=[1,2,12]
    thresholds.splice(index,0,null)
    const edit=parse(JSON.stringify(thresholds))
    assert.deepEqual(edit,index===3?{...base,thresholds:[1,2,12],missing_separate:true}:{...base,thresholds})
    assert.deepEqual(treeEditPayload(treeEditRow(edit,0),'multiway',fields),edit)
    const previous={...row,values:JSON.stringify(thresholds)}
    const rows=[previous]
    const current={feature:'评分',thresholds:[1,2,12],...(index===3?{missing_separate:true}:{missing_branch:index})}
    beginTreeEdit(rows,[previous],{action:'split',node:2,split:current})
    assert.deepEqual(JSON.parse(nodeEditDraft(rows.at(-1),'multiway').values),thresholds)
  }
  assert.deepEqual(parse('[1,"",2,12]'),parse('[1,null,2,12]'))
  assert.deepEqual(parse('[1,np.nan,2,12]'),parse('[1,null,2,12]'))
  assert.throws(()=>parse('[1,null,2,null]'),/分裂阈值.*最多包含一个缺失标记/)
  for(const text of ['','[1,null,2,null]','[1,"",null]','[1,"null",2]','[null,1,1]'])assert.throws(()=>parse(text))
})

test('独立缺失默认开启，手动切换与切点标记同步，输入中的空数组不覆盖原选择',()=>{
  const row=nodeEditDraft(split,'multiway')
  const input=text=>setTreeSplitInput(row,'values',text)
  const parse=()=>treeEditPayload(row,'multiway',fields)
  const state=()=>treeSeparation(row,false)
  input('[1,2,12]')
  assert.deepEqual(state(),{enabled:true,fixed:false})
  assert.equal(parse().missing_separate,true)
  setTreeSeparation(row,false,false)
  assert.equal(parse().missing_separate,false)
  for(const text of ['[]','[null]']){
    input(text)
    assert.deepEqual(state(),{enabled:true,fixed:true})
    assert.deepEqual(parse().thresholds,[])
    assert.equal(parse().missing_separate,true)
  }
  input('[1,2,12]')
  assert.equal(state().enabled,false)
  input('[1,2,12,null]')
  assert.deepEqual(state(),{enabled:true,fixed:false})
  assert.equal(parse().missing_separate,true)
  setTreeSeparation(row,false,false)
  assert.deepEqual(JSON.parse(row.values),[1,2,12])
  assert.equal(parse().missing_separate,false)
  setTreeSeparation(row,false,true)
  input('[1,null,2,12]')
  assert.equal(state().enabled,false)
  assert.deepEqual(parse().thresholds,[1,null,2,12])
  setTreeSeparation(row,false,true)
  assert.deepEqual(parse().thresholds,[1,2,12])
  assert.equal(parse().missing_separate,true)
  assert.equal(row.grow,false)
})

test('自动合并到最左或最右箱后重新编辑，保留关闭状态，不把模型的选择固化成标记',()=>{
  const saved=treeEditRow({node:2,feature:'评分',thresholds:[1,2,12],missing_separate:false},0)
  for(const missing_branch of [0,3]){
    const rows=[saved]
    beginTreeEdit(rows,[saved],{node:2,action:'split',split:{feature:'评分',thresholds:[1,2,12],missing_branch}})
    const row=nodeEditDraft(rows.at(-1),'multiway')
    assert.equal(treeSeparation(row,false).enabled,false)
    assert.deepEqual(JSON.parse(row.values),[1,2,12])
    assert.deepEqual(treeEditPayload(row,'multiway',fields),treeEditPayload(saved,'multiway',fields))
    for(const splitMode of ['feature','auto']){
      assert.equal(treeEditPayload({...row,splitMode},'multiway',fields).missing_separate,false)
    }
  }
})

test('旧缺失操作仍可重放，多叉编辑时映射到手动模式并按新输入更新',()=>{
  const original={action:'split',node:0,split_mode:'missing',feature:'评分',grow:true}
  const saved=treeEditRow(original,0)
  assert.equal(treeSplitChoice(saved,'binary'),'missing')
  assert.equal(treeSplitChoice(saved,'multiway'),'manual')
  assert.deepEqual(treeEditPayload(saved,'multiway',fields),original)
  const row=nodeEditDraft(saved,'multiway')
  assert.equal(row.values,'[null]')
  setTreeSplitInput(row,'values','[1,2,12,null]')
  assert.deepEqual(treeEditPayload(row,'multiway',fields),{action:'split',node:0,feature:'评分',thresholds:[1,2,12],missing_separate:true})
})

test('多叉类别区分空字符串与缺失，标记位置决定合并或独立分组',()=>{
  const columns=[{name:'渠道',kind:'category'}]
  const row=nodeEditDraft({...split,feature:'渠道'},'multiway')
  const base={action:'split',node:2,feature:'渠道'}
  const parse=categories=>treeEditPayload({...row,categories},'multiway',columns)
  assert.deepEqual(parse('[["甲"],[""]]'),{...base,category_groups:[['甲'],['']],missing_separate:true})
  assert.deepEqual(parse('[["甲",null],[""]]'),{...base,category_groups:[['甲',null],['']]})
  assert.deepEqual(parse('[["甲"],[null],[""]]'),{...base,category_groups:[['甲'],[null],['']]})
  assert.deepEqual(parse('[null]'),{...base,split_mode:'missing'})
  assert.throws(()=>parse('[["甲",null],[null],[""]]'))
  setTreeSplitInput(row,'categories','[["甲"],[null],[""]]')
  assert.equal(treeSeparation(row,true).enabled,true)
  setTreeSeparation(row,true,false)
  assert.deepEqual(parse(row.categories),{...base,category_groups:[['甲'],['']],missing_separate:false})
  assert.deepEqual(parse('[["甲"],[""],[null]]'),{...base,category_groups:[['甲'],[''],[null]]})
  setTreeSplitInput(row,'categories','[["甲",null],[""]]')
  assert.equal(treeSeparation(row,true).enabled,false)
  setTreeSeparation(row,true,true)
  assert.deepEqual(parse(row.categories),{...base,category_groups:[['甲'],['']],missing_separate:true})
})

test('继续分裂开关默认关闭，只对当前多叉分裂生效，历史操作仍可重放',()=>{
  const rows=[]
  appendTreeEdit(rows,'split',0)
  const row=rows[0]
  assert.equal(row.grow,false)
  Object.assign(row,{splitMode:'missing',feature:'评分',grow:true})
  const edit=treeEditPayload(row,'multiway',fields)
  assert.equal(edit.grow,true)
  const saved=treeEditRow(edit,0)
  assert.equal(saved.grow,true)
  assert.equal(nodeEditDraft(saved,'multiway').grow,false)
  assert.equal(saved.grow,true)
  appendTreeEdit(rows,'split',1)
  assert.equal(rows[1].grow,false)
  row.grow=false
  assert.deepEqual(treeEditPayload(row,'multiway',fields),{action:'split',node:0,feature:'评分',split_mode:'missing'})
})

test('二叉树仅按缺失分裂时清除旧切点和方向，节点回填后仍能继续手工分裂',()=>{
  const row={...split,splitMode:'missing',missingLeftField:'评分'}
  const payload={action:'split',node:2,feature:'评分',split_mode:'missing'}
  assert.deepEqual(treeEditPayload(row,'binary',fields),payload)
  assert.deepEqual(treeEditPayload(treeEditRow(payload,0),'binary',fields),payload)
  assert.throws(()=>treeEditPayload({...row,feature:''},'binary',fields),/分裂字段/)
  assert.throws(()=>treeEditPayload(row,'multiway',fields),/分裂方式/)
  const rows=[treeEditRow(payload,0)]
  beginTreeEdit(rows,[...rows],{action:'split',node:3})
  Object.assign(rows[1],{feature:'评分',values:'0.18'})
  assert.deepEqual(treeEditPayload(rows[1],'binary',fields),{action:'split',node:3,feature:'评分',threshold:0.18})
})

test('多叉区分缺失仅发送当前节点、字段和可选的继续分裂设置',()=>{
  const row={...split,splitMode:'missing',missing:'branch',missingBranch:5,values:'[1,2]',categories:'[["甲"]]'}
  const expected={action:'split',node:2,feature:'评分',split_mode:'missing'}
  const parse=item=>treeEditPayload(item,'multiway',fields)
  assert.deepEqual(parse(row),expected)
  assert.deepEqual(parse({...row,grow:true}),{...expected,grow:true})
  assert.deepEqual(parse({...row,feature:'布尔'}),{...expected,feature:'布尔'})
  assert.deepEqual(parse(treeEditRow({...expected,grow:true},0)),{...expected,grow:true})
  assert.throws(()=>parse({...row,feature:''}),/分裂字段/)
})

test('多叉切点中的 null 可以指定缺失分支，回填时区分用户标记和自动学习的方向',()=>{
  const edit={action:'split',node:0,feature:'评分',thresholds:[-1,null,3]}
  const previous=treeEditRow(edit,0)
  const parse=values=>treeEditPayload({...previous,values},'multiway',fields)
  assert.deepEqual(parse(previous.values),edit)
  assert.deepEqual(parse('[null,1]'),{...edit,thresholds:[null,1]})
  assert.deepEqual(parse('[1,null]'),{...edit,thresholds:[1],missing_separate:true})
  assert.deepEqual(parse('[null]'),{action:'split',node:0,feature:'评分',thresholds:[],missing_separate:true})
  for(const invalid of ['[null,null]','[null,1,null]','[1,null,1]','[2,null,1]','[false,null,1]'])assert.throws(()=>parse(invalid))
  const applied=[previous]
  for(const branch of [0,1]){
    const rows=[...applied]
    beginTreeEdit(rows,applied,{action:'split',node:0,split:{feature:'评分',thresholds:[-1,3],missing_branch:branch}})
    assert.deepEqual(JSON.parse(rows.at(-1).values),branch===1?edit.thresholds:[-1,3])
  }
  const categories={action:'split',node:1,feature:'布尔',category_groups:[[false,null],[true]]}
  const rows=[treeEditRow(categories,0)]
  beginTreeEdit(rows,[...rows],{action:'split',node:1,split:{feature:'布尔',category_groups:[[false],[true]],missing_branch:0}})
  assert.deepEqual(JSON.parse(rows.at(-1).categories),categories.category_groups)
})

test('节点弹窗的三个互斥选项保留多叉树的调整切点和继续生长操作',()=>{
  const groups={manual:'manual',feature:'feature',auto:'auto',thresholds:'manual',grow:'auto'}
  for(const [choice,group] of Object.entries(groups)){
    const row={...split,splitMode:choice}
    const payload=treeEditPayload(row,'multiway',fields)
    assert.equal(payload.split_mode??'manual',choice)
    assert.equal(splitModeGroup(treeEditRow(payload,0).splitMode),group)
    assert.equal('thresholds' in payload,group==='manual')
    assert.equal('feature' in payload,['manual','feature'].includes(choice))
  }
})

test('从拟合树选取根节点和跳号子节点，草稿与已应用的调整隔离',()=>{
  const rows=[],applied=[]
  assert.equal(beginTreeEdit(rows,applied,{node:0,action:'prune'}),1)
  assert.deepEqual(treeEditPayload(rows[0],'binary',fields),{action:'prune',node:0})
  assert.deepEqual(applied,[])
  applied.push({...rows[0]})
  assert.equal(beginTreeEdit(rows,applied,{node:17,action:'split'}),2)
  assert.equal(rows[1].node,17)
  assert.throws(()=>treeEditPayload(rows[1],'multiway',fields),/分裂字段/)
  Object.assign(rows[1],{feature:'评分',values:'5,10'})
  assert.deepEqual(treeEditPayload(rows[1],'multiway',fields),{action:'split',node:17,feature:'评分',thresholds:[5,10],missing_separate:true})
  assert.equal(applied.length,1)
})

test('点图补填空编号并保留分裂配置，重复选择同一节点不重复添加',()=>{
  const rows=[]
  const id=appendTreeEdit(rows,'split')
  assert.equal(rows[0].node,null)
  Object.assign(rows[0],{feature:'评分',values:'0'})
  for(let i=0;i<2;i++)assert.equal(beginTreeEdit(rows,[],{node:0,action:'split'}),id)
  assert.equal(rows.length,1)
  assert.deepEqual(treeEditPayload(rows[0],'binary',fields),{action:'split',node:0,feature:'评分',threshold:0})
})

test('未应用的操作会改变节点编号，点图不覆盖草稿或对旧编号叠加操作',()=>{
  const rows=[{...split,id:3}]
  const before=JSON.stringify(rows)
  assert.equal(beginTreeEdit(rows,[],{node:5,action:'prune'}),null)
  assert.equal(beginTreeEdit(rows,[{...rows[0],node:1}],{node:2,action:'split'}),null)
  assert.equal(JSON.stringify(rows),before)
})

test('分裂草稿保留零阈值，拒绝空阈值和失效字段', () => {
  const parse = overrides => treeEditPayload({...split, ...overrides}, 'binary', fields)
  assert.deepEqual(parse({}), {action:'split', node:2, feature:'评分', threshold:0})
  for (const values of ['', ' ', '2,', '0,5', 'Infinity']) assert.throws(() => parse({values}), /阈值/)
  assert.throws(() => parse({feature:'失效字段'}), /分析字段/)
  assert.throws(() => parse({node:null}), /节点编号/)
})

test('多叉分裂只提交所选字段对应的规则，剪枝只提交节点', () => {
  const parse = overrides => treeEditPayload({...split, ...overrides}, 'multiway', fields)
  assert.deepEqual(parse({values:'0， 5'}).thresholds, [0, 5])
  assert.throws(() => parse({values:'2,1'}), /递增/)
  const groups = {feature:'布尔', categories:'[[true],[false,null]]'}
  assert.deepEqual(parse(groups), {action:'split', node:2, feature:'布尔', category_groups:[[true],[false,null]]})
  assert.throws(() => parse({...groups, categories:'[true]'}), /类别组/)
  assert.deepEqual(parse({...groups, action:'prune'}), {action:'prune', node:2})
})

test('自动分裂清除其他方式的残留字段和切点，空节点不触发剪枝',()=>{
  for(const mode of ['binary','multiway']){
    const parse=overrides=>treeEditPayload({...split,...overrides},mode,fields)
    assert.deepEqual(parse({splitMode:'auto'}),{action:'split',node:2,split_mode:'auto'})
    assert.deepEqual(parse({splitMode:'feature'}),{action:'split',node:2,split_mode:'feature',feature:'评分'})
    assert.throws(()=>parse({splitMode:'feature',feature:''}),/分析字段/)
    assert.throws(()=>parse({action:'prune',node:undefined}),/节点编号/)
    assert.throws(()=>parse({action:'prune',node:null}),/节点编号/)
  }
})

test('多叉缺失配置、修改原切点和继续生长可在画布还原并重新提交',()=>{
  const parse=row=>treeEditPayload(row,'multiway',fields)
  for(const value of [
    {action:'split',node:0,feature:'评分',thresholds:[],missing_separate:true},
    {action:'split',node:1,split_mode:'thresholds',thresholds:[0,2],missing_branch:2,grow:true},
    {action:'split',node:2,split_mode:'grow'},
    {action:'split',node:3,split_mode:'auto',missing_separate:false},
    {action:'split',node:4,split_mode:'feature',feature:'评分'},
    {action:'prune',node:5},
  ])assert.deepEqual(parse(treeEditRow(value,0)),value)
  assert.throws(()=>parse({...split,missing:'branch',missingBranch:2}),/分支序号/)
  assert.throws(()=>treeEditPayload({...split,splitMode:'grow'},'binary',fields),/分裂方式/)
})
