import assert from 'node:assert/strict'
import test from 'node:test'
import {effectScope,nextTick,shallowRef} from 'vue'
import {correlationAxes} from '../src/correlation-chart.js'
import {correlationTableLayout,heatmapLayout,useCorrelationViewport} from '../src/correlation-viewport.js'

const screen={width:1254,height:648,left:0,top:0}
const names=n=>Array.from({length:n},(_,i)=>'字段'+i)

test('热力图小矩阵、单列、宽屏、窄屏均使用正方形色块，横坐标垂直显示',()=>{
  for(const [r,c,width] of [[3,3,2880],[18,1,430],[1,242,3520],[242,242,320],[8516,8516,1450]]){
    const layout=heatmapLayout(r,c,{...screen,width})
    const {x,y,side}=layout
    const rows=names(y.end),columns=names(x.end)
    const {grid,xAxis,yAxis}=correlationAxes(layout,{rows,columns},name=>'中文'+name)
    assert.equal(grid.containLabel,false)
    assert.equal(grid.width/xAxis.data.length,side)
    assert.equal(grid.height/yAxis.data.length,side)
    assert.ok(grid.left+grid.width<=width)
    assert.equal(xAxis.axisLabel.rotate,90)
    assert.equal(xAxis.axisLabel.interval,0)
    assert.equal(xAxis.axisLabel.formatter(columns[0]),'中文字段0')
    assert.equal(yAxis.inverse,true)
    const end=heatmapLayout(r,c,{...screen,width,left:x.overflow,top:y.overflow})
    assert.equal(end.x.end,c)
    assert.equal(end.y.end,r)
    assert.deepEqual(end.grid,grid)
  }
})

test('拖高热力图增加可见行，长标签、色阶和横向滚动条保留空间',()=>{
  const labels={rows:{width:214,lines:4},columns:{width:220,lines:3}}
  const measure=(height,top=0)=>heatmapLayout(242,242,{...screen,width:2500,height,top},labels)
  const initial=measure(758)
  assert.equal(initial.height,768)
  assert.equal(initial.minHeight,58+220+initial.side+10)
  const small=measure(initial.minHeight-10)
  assert.equal(small.y.end,1)
  assert.equal(small.grid.height,small.side)
  const tall=measure(1130,initial.side*25)
  assert.equal(tall.y.start,25)
  assert.ok(tall.grid.height>480)
  assert.ok(tall.y.end-tall.y.start>initial.y.end)
  assert.equal(tall.height,initial.height)
  assert.equal(tall.side,initial.side)
  assert.deepEqual(tall.x,initial.x)
  assert.ok(tall.grid.top+tall.grid.height+labels.columns.width+50<=1130)
  const last=measure(1130,tall.y.overflow)
  assert.equal(last.y.end,242)
  assert.equal(last.y.start*last.side,last.y.overflow)
})

test('小矩阵手动拉高时同步放大正方形色块，恢复默认高度后格宽不漂移',()=>{
  const measure=height=>heatmapLayout(4,4,{...screen,height})
  const initial=measure(4*56+168)
  const tall=measure(initial.height+160)
  assert.equal(tall.side,initial.side+40)
  assert.equal(tall.grid.height,tall.grid.width)
  assert.equal(tall.height,initial.height)
  assert.deepEqual(measure(tall.height),initial)
})

test('相关性表滚动前后的占位宽高与未渲染行列严格对应',()=>{
  for(const [left,top] of [[0,0],[4600,1100],[1e6,1e6]]){
    const {x,y}=correlationTableLayout(242,242,{...screen,left,top})
    for(const axis of [x,y]){
      assert.equal(axis.before+(axis.end-axis.start)*axis.step+axis.after,242*axis.step)
      assert.ok(axis.end>axis.start)
      assert.ok(axis.end-axis.start<32)
    }
  }
})

function setup(t,fields,initial){
  const calls=[],request=shallowRef(fields),layout=shallowRef(initial)
  const scope=effectScope()
  t.after(()=>scope.stop())
  const state=scope.run(()=>useCorrelationViewport(request,layout,async(path,{body})=>{
    const {rows,columns}=JSON.parse(body)
    calls.push({path,rows,columns})
    return {rows,columns,values:rows.map(a=>columns.map(b=>[a,b].sort().join('/')))}
  }))
  async function move(next){
    layout.value=next
    await nextTick()
    state.retry()
    await new Promise(resolve=>setImmediate(resolve))
    assert.equal(state.busy.value,false)
    return state.matrix.value
  }
  return {calls,move,request,...state}
}

test('242 字段矩阵连续跨过请求边界，可查看右下角，反向查看时复用对称系数',async t=>{
  const fields=names(242)
  const at=(r,c)=>heatmapLayout(242,242,{...screen,left:c*24,top:r*24})
  const {matrix,calls,move}=setup(t,{rows:fields,columns:fields,path:'sample?revision=3'},at(0,0))
  assert.equal(matrix.value.values[0][0],undefined)
  await nextTick()
  assert.equal(matrix.value.values[0][0],'字段0/字段0')
  assert.ok(calls.length<4)
  const middle=await move(at(28,31))
  assert.deepEqual(middle.columns.slice(0,3),fields.slice(31,34))
  assert.equal(middle.values[5][0],'字段31/字段33')
  assert.equal(middle.values[3][2],'字段31/字段33')
  const end=await move(at(242,242))
  assert.equal(end.values.at(-1).at(-1),'字段241/字段241')
  assert.equal(end.rows.at(-1),'字段241')
  assert.equal(end.columns.at(-1),'字段241')
  assert.ok(calls.every(c=>c.path==='sample?revision=3' && c.rows.length<=64 && c.columns.length<=64))
  // 对调同一片区域的行列。宽屏的可见列数大于行数，直接滚到另一角会额外露出新列。
  const corner=at(0,242)
  const upper=await move(corner)
  const count=calls.length
  const lower=await move({x:corner.y,y:corner.x})
  assert.equal(lower.values.at(-1)[0],upper.values[0].at(-1))
  assert.equal(calls.length,count)
  await move(at(242,0))
  assert.equal(new Set(calls.map(c=>c.rows[0]+'/'+c.columns[0])).size,calls.length)
})

test('切换列字段不沿用旧矩阵，独立选择的行列按实际顺序取数',async t=>{
  const rows=names(80)
  const layout=heatmapLayout(80,2,{...screen,top:1e6})
  const {request,matrix,calls}=setup(t,{rows,columns:['甲','乙'],path:'a'},layout)
  await nextTick()
  assert.equal(matrix.value.values.at(-1)[0],'字段79/甲')
  request.value={rows,columns:['乙','甲'],path:'a'}
  await nextTick()
  await nextTick()
  assert.deepEqual(calls.at(-1).columns,['乙','甲'])
  assert.equal(matrix.value.values.at(-1)[0],'乙/字段79')
  request.value=null
  await nextTick()
  assert.equal(matrix.value,null)
})
