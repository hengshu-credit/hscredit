import test from 'node:test'
import assert from 'node:assert/strict'
import {correlationCells,keepCorrelationFocus} from '../src/correlation-chart.js'
import {mix} from '../src/theme.js'

test('相关性高亮沿用当前色阶两端，零附近平滑过渡，原始坐标和系数保留',()=>{
  const values=[-1,-.25,-.0001,0,.0001,.25,1].map((n,i)=>[i,0,n])
  for(const colors of [['#c53761','#f8fafc','#5b3df5'],['#548fe8','#182238','#fa658e']]){
    const [negative,soft,positive]=colors
    const cells=correlationCells(values,colors)
    const fills=cells.map(cell=>cell.emphasis.itemStyle.color)
    assert.deepEqual(cells.map(cell=>cell.value),values)
    assert.equal(fills[0],negative)
    assert.equal(fills.at(-1),positive)
    assert.notEqual(fills[3],soft)
    assert.equal(fills[1],mix(fills[3],negative,.5))
    assert.equal(fills[5],mix(fills[3],positive,.5))
    assert.equal(fills[2],mix(fills[3],negative,.01))
    assert.equal(fills[4],mix(fills[3],positive,.01))
  }
  assert.deepEqual(correlationCells([],['#c53761','#f8fafc','#5b3df5']),[])
})

test('色阶缓慢移出一部分格子时维持聚焦，全部移出或销毁后清空联动',()=>{
  const events=new Map(),actions=[]
  const release=keepCorrelationFocus({
    on:(name,fn)=>events.set(name,fn),
    off(name,fn){assert.equal(events.get(name),fn);events.delete(name)},
    dispatchAction:(action,options)=>actions.push({action,options}),
  })
  const send=(type,indices,key='visualMap0')=>events.get(type)({type,batch:[{
    seriesId:'matrix',highlightKey:key,dataIndexInside:indices,
  }]})
  send('highlight',[1,2],'legend')
  send('highlight',[0,3])
  send('highlight',[5])
  send('downplay',[3,5])
  assert.deepEqual(actions,[{
    action:{type:'highlight',seriesId:'matrix',highlightKey:'visualMap0',dataIndexInside:0},
    options:{silent:true},
  }])
  send('downplay',[0])
  assert.equal(actions.length,1)
  release()
  assert.equal(events.size,0)
})
