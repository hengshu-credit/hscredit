import test from 'node:test'
import assert from 'node:assert/strict'
import {createSSRApp,h,ref} from 'vue'
import {renderToString} from '@vue/server-renderer'
import {COLS,columnWindows,pageAt,joinWindows,useWorkbookViewport} from '../src/workbook-viewport.js'
import {reportBlocks} from '../src/workbook-layout.js'

test('超出首个数据窗口的工作表会启用可滚动的完整列宽',async()=>{
  for(const width of [COLS,COLS+1,86]){
    const app=createSSRApp({async setup(){
      const data={width,height:1,first_row:1,first_col:1,rows:[[]],columns:['A'],cells:[],pictures:[]}
      const viewport=useWorkbookViewport(ref(null),async()=>data)
      await viewport.showSheet(data)
      assert.equal(viewport.wide.value,width>COLS)
      return ()=>h('div')
    }})
    await renderToString(app)
  }
})

test('长字段列加宽后，下一列和最后一列的跳转位置包含相同增量',async()=>{
  const app=createSSRApp({async setup(){
    const viewport=useWorkbookViewport(ref(null),async()=>{})
    await viewport.showSheet({width:108,height:1,first_row:1,first_col:1,rows:[[]],columns:['A','B'],cells:[{col:2,colspan:1,text:'特征名',bold:true}],pictures:[]})
    assert.equal(viewport.columnLeft(2),136)
    assert.equal(viewport.columnLeft(3),472)
    assert.equal(viewport.columnLeft(109),108*136+200)
    return ()=>h('div')
  }})
  await renderToString(app)
})

test('滚动按可见列取数，直接拖到远端无需读中间列；页码按实际页高定位',()=>{
  assert.deepEqual(columnWindows(0,800,86),[1])
  assert.deepEqual(columnWindows(136*46,800,86),[37,49])
  assert.deepEqual([0,840,1220,99999].map(y=>pageAt([0,840,1220,3000],y)),[1,2,3,3])
})

test('不足一屏的末页在触底后选中，图片延迟展开仍可看到最后一行',async()=>{
  const app=createSSRApp({async setup(){
    const data={width:1,height:57,first_row:1,first_col:1,rows:Array(50).fill([]),columns:['A'],cells:[],pictures:[]}
    const pane={scrollTop:0,scrollLeft:0,clientWidth:800,clientHeight:480,scrollTo(x,y){this.scrollTop=Math.min(y,800);this.scrollLeft=x}}
    const viewport=useWorkbookViewport(ref(pane),async()=>({...data,first_row:51,rows:Array(7).fill([])}))
    const paper={offsetHeight:280,isConnected:true,getBoundingClientRect:()=>({top:0}),querySelectorAll:()=>[]}
    await viewport.showSheet(data)
    await viewport.measure({first:2,last:2},paper)
    await viewport.goTo(2)
    assert.equal(viewport.currentPage.value,2)
    await viewport.measure({first:2,last:2},{...paper,offsetHeight:350})
    assert.equal(pane.scrollTop,870)
    assert.equal(viewport.currentPage.value,2)
    await viewport.goTo(1)
    assert.equal(viewport.currentPage.value,1)
    return ()=>h('div')
  }})
  await renderToString(app)
})

test('按行定位会在图表加载后校正目标位置，用户主动滚动后不再回跳',async()=>{
  const app=createSSRApp({async setup(){
    const data={width:1,height:50,first_row:1,first_col:1,rows:Array(50).fill([]),columns:['A'],cells:[],pictures:[]}
    let offset=150
    const target={getBoundingClientRect:()=>({top:offset-pane.scrollTop})}
    const pane={scrollTop:0,scrollLeft:0,clientWidth:800,clientHeight:480,scrollTo(x,y){this.scrollTop=y},getBoundingClientRect:()=>({top:0}),querySelector:()=>target}
    const viewport=useWorkbookViewport(ref(pane),async()=>data)
    const paper={offsetHeight:1100,isConnected:true,getBoundingClientRect:()=>({top:0}),querySelectorAll:()=>[]}
    await viewport.showSheet(data)
    await viewport.goTo(1,null,12)
    assert.equal(pane.scrollTop,150)
    offset=250
    await viewport.measure({first:1,last:1},paper)
    assert.equal(pane.scrollTop,250)
    viewport.releaseAnchor()
    offset=300
    await viewport.measure({first:1,last:1},{...paper,offsetHeight:1150})
    assert.equal(pane.scrollTop,250)
    return ()=>h('div')
  }})
  await renderToString(app)
})

test('普通表的翻页与行跳转保留横向位置，按整组表头的实际高度让出空间',async()=>{
  const app=createSSRApp({async setup(){
    const data={width:8,height:120,first_row:1,first_col:1,rows:Array(50).fill([]),columns:['A'],cells:[],pictures:[]}
    const pane={scrollTop:0,scrollLeft:0,clientWidth:800,clientHeight:480,scrollTo(x,y){this.scrollTop=y;this.scrollLeft=x},getBoundingClientRect:()=>({top:20})}
    const viewport=useWorkbookViewport(ref(pane),async page=>({...data,first_row:(page-1)*50+1}))
    const table={tHead:{offsetHeight:72,contains:el=>el===header},getBoundingClientRect:()=>({top:120-pane.scrollTop})}
    const header={closest:()=>table,getBoundingClientRect:()=>({top:20})}
    const row={dataset:{row:'51'},closest:()=>table,getBoundingClientRect:()=>({top:1920-pane.scrollTop})}
    pane.querySelector=selector=>selector.includes('"51"')?row:header
    await viewport.showSheet(data)
    await viewport.measure({first:1,last:2},{offsetHeight:3600,isConnected:true,getBoundingClientRect:()=>({top:20}),querySelectorAll:()=>[row]})
    pane.scrollLeft=560
    await viewport.goTo(2)
    assert.equal(pane.scrollLeft,560)
    assert.equal(pane.scrollTop,1828)
    await viewport.goTo(2,null,51)
    assert.equal(pane.scrollLeft,560)
    assert.equal(row.getBoundingClientRect().top,20+72)
    await viewport.goTo(1,null,1)
    assert.equal(pane.scrollTop,100)
    return ()=>h('div')
  }})
  await renderToString(app)
})

test('点击表内链接时，用工作表的横向轨道定位到并排右表，后续重排不重复累加',async()=>{
  const app=createSSRApp({async setup(){
    const data={width:10,height:50,first_row:1,first_col:1,rows:Array(50).fill([]),columns:['A'],cells:[],pictures:[]}
    const pane={scrollTop:0,scrollLeft:0,clientWidth:800,clientHeight:480,scrollTo(x,y){this.scrollTop=y;this.scrollLeft=x},getBoundingClientRect:()=>({top:20})}
    const viewport=useWorkbookViewport(ref(pane),async()=>data)
    const tables={getBoundingClientRect:()=>({left:240-pane.scrollLeft})}
    const table={tHead:{offsetHeight:34,contains:()=>false}}
    const cell={dataset:{col:7},colSpan:1,closest:name=>name==='table'?table:tables,getBoundingClientRect:()=>({left:1240-pane.scrollLeft,top:350-pane.scrollTop})}
    pane.querySelectorAll=()=>[cell]
    await viewport.showSheet(data)
    await viewport.goTo(1,7,9)
    assert.equal(pane.scrollLeft,1000)
    assert.equal(pane.scrollTop,296)
    await viewport.measure({first:1,last:1},{offsetHeight:1820,isConnected:true,getBoundingClientRect:()=>({top:20}),querySelectorAll:()=>[]})
    assert.equal(pane.scrollLeft,1000)
    return ()=>h('div')
  }})
  await renderToString(app)
})

test('阅读区超出窗口时表头避开顶部导航，底部滚动条双向同步，恢复高度后不重复显示',async()=>{
  const app=createSSRApp({async setup(){
    const data={width:10,height:50,first_row:1,first_col:1,rows:Array(50).fill([]),columns:['A'],cells:[],pictures:[]}
    const rect={top:-100,bottom:1000}
    const style=()=>({setProperty(name,value){this[name]=value}})
    const nav={getBoundingClientRect:()=>({bottom:60})}
    const pane={scrollTop:0,scrollLeft:0,clientWidth:800,scrollWidth:1800,clientHeight:1100,
      ownerDocument:{defaultView:{innerHeight:800}},style:style(),getBoundingClientRect:()=>rect,
      closest:name=>name==='.top-layout'?{querySelector:()=>nav}:null,
      scrollTo(x,y){this.scrollLeft=x;this.scrollTop=y}}
    const viewport=useWorkbookViewport(ref(pane),async()=>data)
    const bar=viewport.edgeBar.value={hidden:true,style:style(),scrollLeft:0}
    await viewport.showSheet(data)
    assert.equal(pane.style['--clipped-top'],'160px')
    assert.equal(bar.hidden,false)
    assert.equal(bar.style.width,'800px')
    assert.equal(bar.style['--scroll-width'],'1800px')
    bar.scrollLeft=570
    viewport.scrollEdge()
    assert.equal(pane.scrollLeft,570)
    pane.scrollLeft=100
    await viewport.goTo(1)
    assert.equal(bar.scrollLeft,100)
    rect.top=120;rect.bottom=650
    await viewport.goTo(1)
    assert.equal(bar.hidden,true)
    assert.equal(pane.style['--clipped-top'],'0px')
    return ()=>h('div')
  }})
  await renderToString(app)
})
test('切换工作表后，上一张表迟到的分页不能写入新表',async()=>{
  const first={sheet:'策略迭代',width:1,height:51,first_row:1,first_col:1,rows:Array(50).fill([]),columns:['A'],cells:[],pictures:[]}
  const second={...first,sheet:'变量分箱'}
  const app=createSSRApp({async setup(){
    let finishPage, oldSignal
    const viewport=useWorkbookViewport(ref(null),(page,col,signal)=>{
      assert.equal(page,2)
      oldSignal=signal
      return new Promise(resolve=>{finishPage=resolve})
    })
    await viewport.showSheet(first)
    const loading=viewport.refresh()
    assert.equal(viewport.papers.value[0].last,1)
    await viewport.showSheet(second)
    assert.ok(oldSignal.aborted)
    finishPage({...first,first_row:51,rows:[[]]})
    await loading
    assert.equal(viewport.meta.value.sheet,'变量分箱')
    assert.equal(viewport.papers.value[0].last,1)
    assert.equal(viewport.pending.value,0)
    return ()=>h('div')
  }})
  await renderToString(app)
})
test('相邻窗口衔接后只保留一个合并表头，跨行分页时保留本页跨度',()=>{
  const base={first_row:51,rows:Array(50).fill([]),columns:Array(12).fill(''),pictures:[]}
  const cell={row:51,text:'评估',merge:[11,45,14,52],rowspan:2,colspan:2}
  const result=joinWindows([{...base,first_col:1,cells:[{...cell,col:11}]},{...base,first_col:13,cells:[{...cell,col:13}]}])
  assert.equal(result.cells.length,1)
  assert.deepEqual([result.cells[0].col,result.cells[0].rowspan,result.cells[0].colspan],[11,2,4])
})

test('跨行窗口的矩阵只显示一次表头，稀疏行和跨页合并保留，真实空行分表',()=>{
  const cell=(row,col,text,options={})=>({row,col,text,colspan:1,rowspan:1,...options})
  const header=[cell(49,65,'甲',{bold:true}),cell(49,66,'乙',{bold:true})]
  const merged={merge:[65,50,65,51],rowspan:1}
  const base={first_col:65,columns:['BM','BN'],pictures:[]}
  const parts=[
    {...base,first_row:1,rows:Array(50).fill([]),cells:[...header,cell(50,65,'样本',merged),cell(50,66,'1')]},
    {...base,first_row:51,rows:Array(6).fill([]),header_context:{first_row:49,last_row:49,cells:header},
      data_rows:[51,52,53,55,56],cells:[cell(51,65,'样本',merged),cell(51,66,'2'),cell(53,66,'3'),
        cell(55,65,'另一张表',{bold:true}),cell(55,66,'值',{bold:true}),cell(56,66,'4')]},
  ]
  const [matrix,other]=reportBlocks(joinWindows(parts))
  assert.deepEqual(matrix.rows.map(r=>r.row),[49,50,51,52,53])
  assert.deepEqual(matrix.rows.filter(r=>r.header).map(r=>r.row),[49])
  assert.equal(matrix.rows[1].cells[0].rowspan,2)
  assert.deepEqual(matrix.rows[2].cells.map(c=>c.text),['2'])
  assert.deepEqual(matrix.rows[3].cells.map(c=>c.text),['',''])
  assert.deepEqual(other.rows.map(r=>r.row),[55,56])
})
