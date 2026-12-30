import test from 'node:test'
import assert from 'node:assert/strict'
import {appendTreeEdit,beginTreeEdit,splitModeGroup,treeEditPayload,treeEditRow} from '../src/tree-edits.js'

const fields = [{name:'评分', kind:'numeric'}, {name:'布尔', kind:'numeric', dtype:'boolean'}]
const split = {action:'split', node:2, feature:'评分', values:'0', categories:''}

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
  assert.deepEqual(treeEditPayload(rows[1],'multiway',fields),{action:'split',node:17,feature:'评分',thresholds:[5,10]})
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
