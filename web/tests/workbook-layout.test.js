import test from 'node:test'
import assert from 'node:assert/strict'
import {reportBlocks} from '../src/workbook-layout.js'
import {metricFill} from '../src/report-format.js'

const cell = (row,col,text,options={}) => ({row,col,text,bold:false,numeric:false,rowspan:1,colspan:1,...options})
test('报告保留完整长规则与链接，虚拟列数按合并范围和间隔计算',()=>{
  const field='SEON.email_details.account_aggregates.personal.email_service.checked'
  const expression='`'+field+'` <= 2.5 | `'+field+'`.isna()'
  const target='First Instalment Overdue Days (original due date)（首期逾期天数） > 15'
  const link={sheet:'分箱详情',col:'B',row:10}
  const [block]=reportBlocks({first_row:1,rows:[[],[]],cells:[
    cell(1,65,'组合策略',{bold:true,colspan:2}),cell(1,67,'目标标签',{bold:true}),
    cell(2,65,expression,{colspan:2,link}),cell(2,67,target),
    cell(1,69,'命中数',{bold:true}),cell(2,69,'6,618',{numeric:true}),
  ]})
  assert.deepEqual(block.tables.map(t=>[t.left,t.columnCount]),[[65,3],[69,1]])
  const cells=block.tables[0].rows[1].cells
  assert.deepEqual(cells.map(c=>c.text),[expression,target])
  assert.deepEqual(cells[0].link,link)
})

test('旧报告的 KS 行、分档列和跨页父表头补色，保留原工作簿的色阶与空值',()=>{
  const head=(r,c,text,colspan=1)=>cell(r,c,text,{bold:true,colspan})
  const [table]=reportBlocks({first_row:51,rows:[[]],header_context:{first_row:4,last_row:5,cells:[
    head(4,1,'模型'),head(4,2,'KS',2),head(4,4,'AUC'),head(4,5,'分档KS值'),
    head(5,1,'模型名称'),head(5,2,'训练'),head(5,3,'测试'),head(5,4,'训练'),
  ]},cells:[
    cell(51,1,'逻辑回归'),cell(51,2,'0.25',{numeric:true}),cell(51,3,'19.50%',{numeric:true}),
    cell(51,4,'0.7',{numeric:true}),cell(51,5,'0.33',{numeric:true,fill:'#ffccff'}),
  ]})
  const ks=value=>metricFill('#E52DD0',value)
  assert.deepEqual(table.rows.at(-1).cells.map(c=>c.metricStyle),[undefined,ks(.25),ks(.195),undefined,undefined])
  assert.equal(table.rows.at(-1).cells[4].fill,'#ffccff')
  const [metrics]=reportBlocks({first_row:1,rows:[[],[],[]],cells:[
    head(1,1,'统计项'),head(1,2,'训练'),head(1,3,'验证'),cell(2,1,'KS'),cell(2,2,'30%',{numeric:true}),
    cell(3,1,'AUC'),cell(3,2,'60%',{numeric:true}),
  ]})
  assert.deepEqual(metrics.rows[1].cells.map(c=>c.metricStyle),[undefined,ks(.3),undefined])
  assert.equal(metrics.rows[2].cells[1].metricStyle,undefined)
  assert.equal(metrics.rows[2].cells[1].bar,undefined)
})

test('工作簿区分新旧分位列，只给没有自带格式的比率补色',()=>{
  const block=names=>reportBlocks({first_row:1,rows:[[],[]],cells:[
    ...names.map((name,index)=>cell(1,index+1,name,{bold:true})),
    cell(2,1,'0.50',{numeric:true}),cell(2,2,'15.00%',{numeric:true}),
    cell(2,3,'0.25',{numeric:true}),cell(2,4,'0.50',{numeric:true,bar:{from:0,to:50,color:'#2639E9'}}),
  ]})[0].rows[1].cells
  const current=block(['Q25','25%','零值率','重复率'])
  assert.deepEqual(current.map(c=>c.metricStyle),[undefined,metricFill('#BADC58',.15),metricFill('#FE7715',.25),undefined])
  assert.equal(current[3].bar.to,50)
  assert.equal(block(['25%','50%','零值率','重复率'])[1].metricStyle,undefined)
})
test('报告目录合并标题、跨行列的表头、图版按原顺序呈现', () => {
  const page = {first_row:1, rows:Array(12).fill([]), pictures:[{row:11,col:2,index:0}],
    cells:[cell(2,2,'评估报告',{bold:true,colspan:4}),cell(4,2,'指标',{bold:true,rowspan:2}),
      cell(4,3,'MOB6',{bold:true,colspan:2}),cell(5,3,'训练',{bold:true}),cell(5,4,'测试',{bold:true}),
      cell(6,2,'AUC'),cell(6,3,'0.81',{numeric:true}),cell(6,4,'0.77',{numeric:true})]}
  const blocks = reportBlocks(page)
  assert.deepEqual(blocks.map(b=>b.type),['heading','table','pictures'])
  assert.deepEqual(blocks[1].rows.map(r=>r.cells.map(c=>c.text)),[['指标','MOB6'],['训练','测试'],['AUC','0.81','0.77']])
  assert.deepEqual(blocks[1].rows.map(r=>r.header),[true,true,false])
  assert.equal(blocks[1].rows[0].cells[0].rowspan,2)
  assert.equal(blocks[2].pictures[0].row,11)
})

test('页内有效数据靠原列对齐，空白间隔单独分段', () => {
  const page = {first_row:51, rows:Array(8).fill([]), pictures:[],
    cells:[cell(51,32,'样本量'),cell(52,33,'42',{numeric:true}),cell(57,32,'说明')]}
  const blocks = reportBlocks(page)
  assert.deepEqual(blocks[0].rows.map(r=>r.cells.map(c=>c.text)),[['样本量',''],['','42']])
  assert.equal(blocks[1].type,'paragraph')
})

test('图版对齐本章节表格的左边，纯图片章节使用原锚点',()=>{
  const page={first_row:1,rows:Array(14).fill([]),cells:[
    cell(1,1,'第一节',{bold:true}),cell(4,3,'值'),cell(4,6,'份额'),cell(5,3,'50'),cell(5,6,'25%'),
    cell(8,1,'第二节',{bold:true}),cell(10,2,'样本'),cell(10,3,'时间'),
    cell(12,1,'附图',{bold:true}),
  ],pictures:[{row:2,col:1,index:0},{row:2,col:7,index:1},{row:6,col:9,index:2},{row:9,col:5,index:3},{row:14,col:4,index:4}]}
  const pictures=reportBlocks(page).filter(block=>block.type==='pictures')
  assert.deepEqual(pictures.map(block=>block.left),[3,3,2,4])
  assert.deepEqual(pictures[0].pictures.map(p=>p.index),[0,1])
})

test('并列分箱独立保留口径标题，两级表头按父指标拆开旧版跨组合并', () => {
  const head=(r,c,text,colspan=1)=>cell(r,c,text,{bold:true,colspan})
  const page={first_row:1, rows:Array(6).fill([]), cells:[
    head(1,2,'2、模型尾部区分能力',7),head(2,2,'订单口径',3),head(2,6,'金额口径',3),
    head(4,2,'数据集'),head(4,3,'KS'),head(4,4,'AUC'),head(4,6,'数据集'),head(4,7,'KS'),head(4,8,'AUC'),
    head(5,2,'样本'),head(5,3,'MOB6',2),head(5,6,'样本'),head(5,7,'MOB6',2),
    cell(6,2,'训练'),cell(6,3,'0.3'),cell(6,4,'0.7'),cell(6,6,'训练'),cell(6,7,'0.2'),cell(6,8,'0.6'),
  ]}
  const [section, parallel] = reportBlocks(page)
  assert.equal(section.type,'heading')
  assert.equal(parallel.type,'parallel')
  assert.deepEqual(parallel.tables.map(t=>t.left),[2,6])
  for (const [i,t] of parallel.tables.entries()) {
    assert.equal(t.rows[0].cells[0].text,i===0?'订单口径':'金额口径')
    assert.deepEqual(t.rows[2].cells.map(c=>[c.text,c.colspan]),[['样本',1],['MOB6',1],['MOB6',1]])
    assert.equal(t.rows[3].header,false)
  }
})

test('跨页分箱保留前页的口径和多层表头', () => {
  const head=(r,c,text,colspan=1)=>cell(r,c,text,{bold:true,colspan})
  const page={first_row:51,rows:[[]],cells:[cell(51,2,'10'),cell(51,3,'0.12')],header_context:{
    first_row:45,last_row:46,cells:[head(45,2,'订单口径',2),head(46,2,'样本数'),head(46,3,'坏样本率')],
  }}
  const [table]=reportBlocks(page)
  assert.deepEqual(table.rows.map(r=>r.row),[45,46,51])
  assert.deepEqual(table.rows.map(r=>r.header),[true,true,false])
  assert.deepEqual(table.sections.map(s=>[s.tag,s.rows.map(r=>r.row)]),[['thead',[45,46]],['tbody',[51]]])
})

test('固定表头只含开头的连续标题，加粗合计行和跨界合并单元格保持原位',()=>{
  const header=(row,col,text)=>cell(row,col,text,{bold:true})
  const [regular,merged]=reportBlocks({first_row:1,rows:Array(6).fill([]),cells:[
    header(1,1,'规则'),header(1,2,'命中数'),cell(2,1,'规则一'),cell(2,2,'30'),
    header(3,1,'合计'),header(3,2,'30'),
    cell(5,1,'合并字段',{bold:true,rowspan:2}),header(5,2,'计数'),cell(6,2,'12'),
  ]})
  assert.deepEqual(regular.sections.map(s=>[s.tag,s.rows.map(r=>r.row)]),[['thead',[1]],['tbody',[2,3]]])
  assert.deepEqual(merged.sections.map(s=>s.tag),['tbody'])
  assert.equal(merged.rows[0].cells[0].rowspan,2)
})

test('三级表头仅为有下一级的标题添加分组标记，跨行叶标题独立显示', () => {
  const header=(row,col,text,colspan=1,rowspan=1)=>cell(row,col,text,{bold:true,colspan,rowspan})
  const page={first_row:51,rows:[[]],header_context:{first_row:44,last_row:46,cells:[
    header(44,2,'数据集',1,3),header(44,3,'样本数',4),header(44,7,'样本率',2),
    header(45,3,'好样本',2),header(45,5,'坏样本',2),header(45,7,'坏样本率',2),
    ...Array.from({length:6},(_,i)=>header(46,3+i,i%2?'MOB1_30+':'MOB6_30+')),
  ]},cells:[cell(51,2,'训练集'),...Array.from({length:6},(_,i)=>cell(51,3+i,'10',{numeric:true}))]}
  const [table]=reportBlocks(page)
  assert.deepEqual(table.rows.map(row=>row.groupedHeader),[true,true,true,false])
  assert.deepEqual(table.sections.map(s=>[s.tag,s.rows.length]),[['thead',3],['tbody',1]])
  assert.deepEqual(table.rows.map(row=>row.cells.filter(c=>c.groupLabel).map(c=>c.text)),[['样本数','样本率'],['好样本','坏样本','坏样本率'],[],[]])
})

test('单列表头跟随数据对齐，保留组标题及工作簿正文样式', () => {
  const page={first_row:11,rows:[[],[]],header_context:{first_row:4,last_row:5,cells:[
    cell(4,2,'模型性能',{bold:true,colspan:3,align:'center'}),
    cell(5,2,'统计项',{bold:true,align:'center'}),cell(5,3,'训练集',{bold:true}),cell(5,4,'测试集',{bold:true}),
  ]},cells:[
    cell(11,2,'AUC',{align:'left'}),cell(11,3,'58.4%',{align:'center',numeric:true}),cell(11,4,'56.5%',{numeric:true}),
    cell(12,2,'PSI',{align:'left'}),cell(12,3,'—',{align:'center'}),cell(12,4,'\\'),
  ]}
  const [table]=reportBlocks(page)
  assert.equal(table.rows[0].cells[0].align,'left')
  for(const row of table.rows.slice(1)) assert.deepEqual(row.cells.map(c=>c.align),['left','center','right'])
})
