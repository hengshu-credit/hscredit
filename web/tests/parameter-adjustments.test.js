import test from 'node:test'
import assert from 'node:assert/strict'
import {adjustedValues,adjustmentOrder,optionLabel} from '../src/parameter-adjustments.js'

const specs=[
  {key:'method',default:'tree'},{key:'max_n_bins',default:5},
  {key:'date',default:null},{key:'freq',default:'M',when:values=>!!values.date},
  {key:'features',default:[]},
]
const state=(values={},overrides={})=>adjustedValues(specs,{values,overrides})

test('调整表排除未启用、默认和清空后的项，但保留显式的布尔、零和 null 覆盖',()=>{
  assert.deepEqual([...state({method:'tree',max_n_bins:5,features:[],freq:'2W'})],[])
  const items=state({date:'放款时间',freq:'2W'},{binning:{monotonic:false,decimal:0,special_codes:null}})
  assert.deepEqual([...items],[['date','放款时间'],['freq','2W'],['binning.monotonic',false],['binning.decimal',0],['binning.special_codes',null]])
})

test('按最后一次实际修改的先后排列，跨作用域不混淆同名参数',()=>{
  const current=state({method:'quantile',max_n_bins:4},{binning:{monotonic:true},pair_binning:{monotonic:'ascending'}})
  const order=adjustmentOrder([],state(),current,['max_n_bins','binning.monotonic','pair_binning.monotonic','method','binning.monotonic'])
  assert.deepEqual(order,['max_n_bins','pair_binning.monotonic','method','binning.monotonic'])
  const next=state({method:'quantile',max_n_bins:7},{binning:{monotonic:true},pair_binning:{monotonic:'ascending'}})
  assert.deepEqual(adjustmentOrder(order,current,next,['max_n_bins','method']),['pair_binning.monotonic','method','binning.monotonic','max_n_bins'])
})

test('重置删除旧行，重新打开沿用保存顺序，旧版无顺序记录时也展示所有已调整项',()=>{
  const before=state({date:'放款时间',freq:'2W',max_n_bins:4})
  const current=state({date:null,freq:'2W',max_n_bins:4,features:['评分']})
  const order=adjustmentOrder(['date','max_n_bins','freq'],before,current,['date','features'])
  assert.deepEqual(order,['max_n_bins','features'])
  assert.deepEqual(adjustmentOrder([...order].reverse(),current,current),['features','max_n_bins'])
  assert.deepEqual(adjustmentOrder([],current,current),['max_n_bins','features'])
  assert.deepEqual(adjustmentOrder(order,current,state()),[])
})

test('布尔值、枚举和默认继承在弹窗与表内使用同一显示格式',()=>{
  assert.equal(optionLabel({key:'monotonic'},true),'True（自动判断）')
  assert.equal(optionLabel({key:'monotonic_x'},'ascending'),'ascending（递增）')
  assert.equal(optionLabel({key:'method_y',default:null},null),'沿用分箱方法')
})
