import test from 'node:test'
import assert from 'node:assert/strict'
import * as params from '../src/parameter-overrides.js'

const groups={
  feature_report:{label:'三方特征报告',custom:true,params:{sheet:{default:'报告'}}},
  binning:{label:'一维分箱',custom:true,params:{},methods:{tree:{max_depth:{}},quantile:{}}},
}
const specs=[
  {key:'method',formScope:'binning',choices:[{value:'tree'},{value:'quantile'}],default:'quantile'},
  {key:'long_format',formScope:'feature_report',default:false},
  {key:'max_n_bins',formScope:'binning',default:5,integer:true,min:2,max:50},
]
const values={method:'quantile',max_n_bins:9,long_format:true}
const overrides={feature_report:{sheet:'保留'}}
const plain=value=>JSON.parse(JSON.stringify(value))

test('优先展示置顶项，搜索优先精确参数名和中文名称，保持默认顺序不变',()=>{
  const entries=[{id:'title',key:'title',description:'包含 max_depth'}, {id:'model.max_depth',key:'max_depth',label:'最大树深',group:'模型构造'}, {id:'limit',key:'limit',label:'最大值'}]
  assert.deepEqual(params.findParameters(entries,'',['limit']).map(s=>s.id),['limit','title','model.max_depth'])
  assert.deepEqual(params.findParameters(entries,'max_depth',['title']).map(s=>s.id),['model.max_depth','title'])
  assert.deepEqual(params.findParameters(entries,'模型 树深',[]).map(s=>s.id),['model.max_depth'])
  assert.deepEqual(params.findParameters(entries,'max depth',[]).map(s=>s.id),['model.max_depth','title'])
  assert.equal(entries[0].id,'title')
})

test('参数预检区分构造、拟合和报告参数，省去数据集及特征内容',()=>{
  const spec=[{formScope:'model',apiName:'C',key:'model:C'},{key:'features'},{key:'method'}]
  const options={values:{'model:C':0.8,features:['评分'],method:'tree'},overrides:{model:{penalty:'l2'},fit:{sample_weight:'权重'},roc:{alpha:0.6}}}
  const req=params.parameterCheckRequest('model',spec,{model:{modelKey:'logistic'}},options)
  assert.deepEqual(req.model_params,{logistic:{C:0.8,penalty:'l2'}})
  assert.deepEqual(req.model_fit_params,{logistic:{sample_weight:'权重'}})
  assert.deepEqual(req.library_params,{roc:{alpha:0.6}})
  assert.equal(req.features,undefined)
  assert.equal(req.dataset_id,undefined)
})

test('按用途合并一批覆盖项，表单别名只写一次，参数不依赖输入顺序',()=>{
  const patch={max_depth:3,method:'tree',other:[0,null,{a:false}],explicit:null,literal:'false'}
  const changed=params.mergeParameterPatch('binning',patch,specs,groups,{values,overrides})
  assert.deepEqual(plain(changed),{values:{...values,method:'tree'},overrides:{...overrides,binning:{max_depth:3,other:patch.other,explicit:null,literal:'false'}}})
  const doc=params.parameterDocument(specs,changed.values,changed.overrides,groups)
  assert.equal(doc['binning.literal'],'false')
  assert.deepEqual(plain(params.readParameterDocument(JSON.stringify(doc),specs,groups)),plain(changed))
  assert.equal(values.method,'quantile')
  assert.deepEqual(overrides,{feature_report:{sheet:'保留'}})
})

test('合并时整批校验，保留原有值，切换方法不会静默接受原方法参数',()=>{
  for(const patch of [{max_n_bins:0},{max_depth:4},{'bad key':1},{constructor:1},JSON.parse('{"__proto__":true}'),{},[]]){
    assert.throws(()=>params.mergeParameterPatch('binning',patch,specs,groups,{values,overrides}))
  }
  assert.throws(()=>params.parseRows([{scope:'binning',name:'max_depth',text:'2'}],groups,'quantile'),/max_depth/)
  assert.equal(values.max_n_bins,9)
})

test('完整 JSON 支持分组写法和直接粘贴 library_params，拒绝二义性和重复值',()=>{
  const read=doc=>plain(params.readParameterDocument(JSON.stringify(doc),specs,groups))
  const expected={values,overrides:{feature_report:{sheet:'新名称',extra:false}}}
  assert.deepEqual(read({...values,feature_report:{sheet:'新名称',extra:false}}),expected)
  assert.deepEqual(read({...values,library_params:expected.overrides}),expected)
  assert.throws(()=>read({long_format:true,feature_report:{long_format:false}}),/重复/)
  assert.throws(()=>read({'feature_report.extra':false,library_params:{feature_report:{extra:2}}}),/重复/)
  assert.throws(()=>read({unknown:1}),/用途/)
  assert.throws(()=>read({library_params:{invalid:{name:1}}}),/不支持/)
  assert.throws(()=>read({library_params:{feature_report:[]}}),/对象/)
  assert.throws(()=>read({feature_report:{constructor:true}}),/参数/)
})

test('开区间边界统一校验，允许合法的高精度阈值',()=>{
  const spec={key:'threshold',label:'阈值',default:0.5,min:0,max:1,exclusiveMin:0,exclusiveMax:1}
  for(const v of [0,1])assert.throws(()=>params.formParameterValue(spec,String(v)),/阈值/)
  assert.equal(params.formParameterValue(spec,'0.0002'),0.0002)
})
