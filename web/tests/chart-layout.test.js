import assert from 'node:assert/strict'
import test from 'node:test'
import * as echarts from 'echarts'
import {categoryLabels,chartLayout,restoreExploreLayout} from '../src/chart-layout.js'
import {correlationAxes,correlationScale,correlationToken} from '../src/correlation-chart.js'
import {heatmapLayout} from '../src/correlation-viewport.js'
import {fieldChart,pairChart} from '../src/explore-formats.js'

test('二变量旧默认列宽恢复为等宽，保留行高、窄屏和手动设置的列宽',()=>{
  const pair={widths:[64,36],heights:[462,268]}
  const sizes={'grid:two':{1:{widths:[100],heights:[420]},2:pair}}
  const restored=restoreExploreLayout({layout:{width:64,top:425},sizes})
  assert.deepEqual(restored.layout,{top:425})
  assert.deepEqual(restored.sizes['grid:two'][2],{widths:[50,50],heights:[462,268]})
  assert.deepEqual(restored.sizes['grid:two'][1],sizes['grid:two'][1])
  assert.deepEqual(restoreExploreLayout({layout:{width:64}}),{layout:{},sizes:{}})
  assert.deepEqual(restoreExploreLayout({layout:restored.layout,sizes}).sizes['grid:two'][2].widths,[64,36])
  const custom={'grid:two':{2:{...pair,widths:[42,58]}}}
  assert.deepEqual(restoreExploreLayout({layout:{width:64},sizes:custom}).sizes,custom)
})

const measure=text=>echarts.format.getTextRect(text,'12px sans-serif').width
const bins=step=>Array.from({length:20},(_,i)=>`(${((i||-.01)*step).toFixed(3)}, ${((i+1)*step).toFixed(3)}]`)
const axes=[{kind:'numeric',name:'First Instalment Overdue Days (original due date)'},{kind:'numeric',name:'放款金额'}]
function pair(xs,ys,pearson){
  return {indices:[0,1],order:[xs,ys],pearson,points:[{label:'甲',values:[1,2]},{label:'甲',values:[3,4]}],
    density:[{x:xs[0],y:ys[0],标签:'甲',样本数:32},{x:xs.at(-1),y:ys.at(-1),标签:'乙',样本数:4}]}
}

// 核对 ECharts 实际生成的文本边界，包含旋转、自动抽稀和图例占用的空间。
function texts(option,width,height){
  const chart=echarts.init(null,null,{renderer:'svg',ssr:true,width,height})
  try{
    chart.setOption({...option,animation:false})
    chart.setOption(chartLayout(option,width,height,measure))
    const rect=chart.getModel().getComponent('grid').coordinateSystem.getRect()
    assert.ok(rect.width>0&&rect.height>0)
    return chart.getZr().storage.getDisplayList().filter(el=>el.type==='tspan'&&!el.ignore&&!el.invisible).map(el=>{
      const box=el.getBoundingRect().clone()
      box.applyTransform(el.getComputedTransform())
      const text=el.style.text
      assert.ok(box.x>=0&&box.y>=0&&box.x+box.width<=width&&box.y+box.height<=height,
        `${width}×${height} 的「${text}」超出画布 ${JSON.stringify(box)}`)
      assert.ok(!text.includes('...'),text)
      return text
    })
  }finally{chart.dispose()}
}

test('密度热力图的长区间、左下角首刻度和底部色阶均在画布内',()=>{
  const xs=bins(.95),ys=bins(4.705)
  const option=pairChart(pair(xs,ys,-.116),axes,'density')
  const all=texts(option,876,600)
  for(const label of [...xs,...ys])assert.ok(all.includes(label),label)
  for(const width of [260,320,470]){
    const narrow=texts(pairChart(pair(xs,['甲','乙'],.2),axes,'density'),width,250)
    assert.ok(narrow.includes(xs[0]))
    assert.ok(narrow.includes('样本数 0'))
  }
  assert.deepEqual(option.xAxis.data,xs)
  assert.deepEqual(option.yAxis.data,ys)
})

test('长时间区间换行不丢端点，图表缩放后轴名与双纵轴仍留在画布内',()=>{
  const range='(2025-11-05 21:20:09.600000+00:00, 2025-11-11 13:12:00+00:00]'
  const labels=categoryLabels([range],130,measure)
  assert.ok(labels.lines>1)
  assert.equal(labels.formatter(range).replace(/\s/g,''),range.replace(/\s/g,''))
  const dates=Array.from({length:20},(_,i)=>range.replace('11-05','11-'+String(i+1).padStart(2,'0')))
  const drawn=texts(pairChart(pair(dates,bins(4.705)),axes,'density'),320,240)
  assert.ok(drawn.some(label=>label.includes('2025-11-01')))
  texts(pairChart(pair([],[],.5),axes,'scatter'),300,230)
  const option=fieldChart({kind:'numeric',distribution:bins(.95).map(区间=>({区间,样本数:120,坏样本:6}))},'bar')
  for(const width of [260,800]){
    const ticks=texts(option,width,260)
    assert.ok(ticks.includes('样本数')&&ticks.includes('坏样本率'))
  }
})

test('矩阵长字段可换行，保留正方形单元格和独立滚动布局',()=>{
  const names=['放款金额','近六个月非银多头机构数','First Instalment Overdue Days (original due date)']
  const labels={rows:categoryLabels(names,106,measure),columns:categoryLabels(names,180,measure)}
  const layout=heatmapLayout(3,3,{width:360,height:530,left:0,top:0},labels)
  const option=correlationAxes(layout,{rows:names,columns:names},name=>name)
  assert.deepEqual(chartLayout(option,360,530,measure),{})
  assert.equal(layout.grid.width,3*layout.side)
  assert.equal(layout.grid.height,3*layout.side)
  assert.ok(layout.side>=labels.rows.lines*14)
  for(const axis of [option.xAxis,option.yAxis])for(const name of names){
    assert.equal(axis.axisLabel.formatter(name).replaceAll('\n',''),name)
  }
})

test('正负系数分色，零值中性，热力格一直使用非负频数且不向单组套用全组方向',()=>{
  const colors=['#bd3067','#f8fafc','#2639e9']
  const scale=correlationScale(colors),middle=(scale.length-1)/2
  assert.deepEqual([scale[0],scale[middle],scale.at(-1)],colors)
  assert.notEqual(scale[middle-1],scale[middle+1])
  for(const r of [-.116,0,.116,null]){
    const data=pair(['低','高'],['小','大'],r)
    const chart=pairChart(data,axes,'density')
    assert.equal(chart.densityColor,r<0?'--chart-negative':r>0?'--chart-accent':'--muted')
    assert.equal(chart.densityColor,correlationToken(r))
    assert.deepEqual(chart.series[0].data,[[0,0,32],[1,1,4]])
    assert.equal(chart.visualMap.min,0)
    assert.equal(chart.visualMap.max,32)
    assert.equal(pairChart(data,axes,'density','甲').densityColor,'--muted')
  }
})
