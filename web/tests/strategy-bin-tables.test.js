import test from 'node:test'
import assert from 'node:assert/strict'
import {binTablePanes,binTableValue} from '../src/strategy-bin-tables.js'

const first={分箱:0,分箱标签:'相同显示区间',样本总数:3,样本占比:.75,坏样本率:1/3,分档KS值:.5,累计风险拒绝比:null,累积好样本数:2,原始指标IV值:.131}
const last={...first,分箱:-1,样本总数:1,样本占比:.25,坏样本率:1,累积好样本数:2}
const value=(pane,i,j,label)=>pane.rows[i][pane.columns.filter(c=>c.children)[j].children.find(c=>c.label===label).key]

test('单标签完整保留原始及累计指标，缺失箱按编号展示，未配置金额不出现第二张表',()=>{
  const panes=binTablePanes([{label:'FPD',order:{rows:[first,last]}}])
  assert.equal(panes.length,1)
  const [pane]=panes
  assert.equal(pane.basis,'order')
  assert.deepEqual(pane.rows.map(row=>row.分箱),[0,-1])
  assert.equal(value(pane,0,0,'原始指标IV值'),.131)
  assert.equal(value(pane,1,0,'累积好样本数'),2)
  assert.equal(value(pane,1,0,'累计风险拒绝比'),null)
})

test('多标签按箱号对齐，重复显示名、斜线和不同有效样本量不覆盖，订单和金额分开',()=>{
  const tables=[
    {label:'MOB1>7',order:{rows:[first,last]},amount:{rows:[{...first,样本总数:123.45},last]}},
    {label:'次标签 / 3',order:{rows:[last,{...first,样本总数:2}]},amount:{rows:[last,{...first,样本总数:100.1}]}},
  ]
  const [orders,amounts]=binTablePanes(tables,'rows',()=> '同名')
  assert.equal(value(orders,0,0,'样本总数'),3)
  assert.equal(value(orders,0,1,'样本总数'),2)
  assert.equal(value(amounts,0,0,'金额合计'),123.45)
  assert.equal(value(amounts,0,1,'金额合计'),100.1)
  assert.equal(value(amounts,1,1,'金额坏率'),1)
  assert.equal(binTableValue('金额合计',12345.6),'12,345.60')
  assert.equal(binTableValue('金额坏率',.125),'12.50%')
  assert.equal(binTableValue('累计风险拒绝比',-.15),'-15.00%')
  assert.equal(binTableValue('原始分档IV值',0.0001234),'0.000123')
  assert.equal(binTableValue('坏样本金额',null),'—')
})

test('二维轴、合并表和网格按各自数据取值，空格保留，合并编号不作为逐格主键',()=>{
  const grid=[{...first,二维分箱:4,特征1标签:'甲'},{...first,分箱:1,二维分箱:4,特征1标签:'乙',样本总数:0,坏样本率:null}]
  const tables=[{label:'主标签',order:{rows:[first],grid,marginals:[[last],[first]]}}]
  const [cells]=binTablePanes(tables,'grid')
  assert.equal(cells.rows.length,2)
  assert.equal(cells.rows[1].二维分箱,4)
  assert.equal(cells.rows[1].特征1标签,'乙')
  assert.equal(value(cells,1,0,'样本总数'),0)
  assert.equal(value(cells,1,0,'坏样本率'),null)
  assert.equal(value(binTablePanes(tables,0)[0],0,0,'样本总数'),1)
  assert.equal(value(binTablePanes(tables,1)[0],0,0,'样本总数'),3)
})
