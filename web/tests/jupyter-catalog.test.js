import assert from 'node:assert/strict'
import test from 'node:test'
import {reactive} from 'vue'
import {datasetCatalog} from '../src/jupyter.js'
import {assetHierarchy,datasetHierarchy} from '../src/split-editor.js'
import {datasetRows} from '../../hscredit/resources/jupyter/labextensions/hscredit-snippets/static/dataset-tree.js'

const option=(id,name,children=[],isGroup=false)=>({id,name,isGroup,children})

test('沿用资产树的方案和虚拟分组，带斜杠的名称不拆分，可读中间组保留真实标识',()=>{
  const source={id:'s',name:'一月/二月',rows:100}
  const tree={
    type:'condition',rules:[{action:{type:'exclude'}}],
    otherwise:{type:'split',label:'存量/新客',config:{parts:[{name:'输出'}]},children:[{type:'dataset',name:'输出'}]},
  }
  const split=plan_id=>({plan_id,part_index:0,config:{tree},output_name:'输出'})
  const group={
    id:'g',parent_id:'s',name:'实体组',group_path:['otherwise'],splitting:split('b'),revision:3,rows:20,
    columns:[{name:'分数',kind:'numeric',values:[{value:720}],missing:0}],
  }
  const rows=[
    source,
    {id:'dev',name:'开发样本',parent_id:'s',splitting:split('a')},
    {id:'oot',name:'时间外样本',parent_id:'s',splitting:split('b')},
    group,
  ]
  const roots=reactive(assetHierarchy(datasetHierarchy(rows)))
  const catalog=datasetCatalog(roots,reactive(group))
  assert.deepEqual(catalog.options,[option('s','一月/二月',[
    option('group:s:a','方案 1 · 按条件',[
      option('group:s:a["otherwise"]','存量/新客',[option('dev','开发样本')],true),
    ],true),
    option('group:s:b','方案 2 · 按条件',[
      option('g','实体组',[option('oot','时间外样本')]),
    ],true),
  ])])
  assert.deepEqual(catalog.selected,{id:'g',revision:3,rows:20,kind:undefined,columns:[{name:'分数',kind:'numeric'}]})
  assert.deepEqual(structuredClone(catalog),catalog)
})

test('不同源的同名子集按 ID 区分，子集再划分仍挂在本级，选中项不携带样例或处理配置',()=>{
  const child=(id,parent_id,name)=>({id,parent_id,name,splitting:{plan_id:id,part_index:0}})
  const selected={...child('b1','b','训练集'),rows:9,kind:'table',columns:[{name:'客户',kind:'category',values:['示例']}]}
  const roots=assetHierarchy(datasetHierarchy([
    {id:'a',name:'首期'},{id:'b',name:'二期'},child('a1','a','训练集'),child('a2','a1','折 1'),selected,
  ]))
  const catalog=datasetCatalog(roots,selected)
  assert.deepEqual(catalog.options,[
    option('a','首期',[option('a1','训练集',[option('a2','折 1')])]),
    option('b','二期',[option('b1','训练集')]),
  ])
  assert.deepEqual(catalog.selected,{id:'b1',revision:1,rows:9,kind:'table',columns:[{name:'客户',kind:'category'}]})
})

test('空目录、无选中项及无字段的图数据集均可展示',()=>{
  assert.deepEqual(datasetCatalog([]),{options:[],selected:undefined})
  const graph={id:'graph',name:'客户关系',kind:'graph',rows:3,columns:[]}
  assert.deepEqual(datasetCatalog([graph],null),{options:[option('graph','客户关系')],selected:null})
  assert.deepEqual(datasetCatalog([graph],graph).selected,{id:'graph',revision:1,kind:'graph',rows:3,columns:[]})
})

test('树的折叠状态由节点 ID 控制，菜单只显示本级名称，完整路径保留在提示中',()=>{
  const roots=[
    option('a','原表/一月',[option('group','方案 1',[option('x','训练集')],true)]),
    option('b','原表/二月',[option('y','训练集')]),
  ]
  const rows=datasetRows(roots,new Set())
  assert.deepEqual(rows.map(row=>[row.level,row.item.name]),[
    [1,'原表/一月'],[2,'方案 1'],[3,'训练集'],[1,'原表/二月'],[2,'训练集'],
  ])
  assert.equal(rows[2].path,'原表/一月 / 方案 1 / 训练集')
  assert.equal(rows[2].parent,rows[1])
  assert.equal(rows[4].parent,rows[3])
  assert.deepEqual(datasetRows(roots,new Set(['group'])).map(row=>row.item.id),['a','group','b','y'])
  assert.deepEqual(datasetRows(roots,new Set(['a'])).map(row=>row.item.id),['a','b','y'])
  assert.deepEqual(datasetRows([],new Set()),[])
})
