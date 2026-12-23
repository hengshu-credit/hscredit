import test from 'node:test'
import assert from 'node:assert/strict'
import {parameterRows, parseRows, parameterDocument, readParameterDocument, parameterSections, formParameterValue, scopeOptions, parseParameterValue, parseParameterJson} from '../src/parameter-overrides.js'
import {orderParameters, workflowSpecs, taskParameterSpecs, taskParameterContext} from '../src/workflow-parameters.js'
import {modelParameterSpecs} from '../src/model-options.js'

const groups={binning:{params:{monotonic:{},missing_separate:{},user_splits:{},special_codes:{},cat_cutoff:{}},methods:{tree:{max_depth:{}}}}}

test('手工分箱区分裸缺失标记、空文本、空白、引号与普通字符串',()=>{
  const input = "{'评分':[10, np.nan, 20], '渠道':[[None], [''], [\" \"], [\"'\", '\"'], ['O\\'Neil', 'a\"b', 'C:\\\\tmp'], ['np.nan','null','None','空']]}"
  const expected = {'评分':[10,null,20], '渠道':[[null],[''],[' '],["'",'"'],["O'Neil",'a"b','C:\\tmp'],['np.nan','null','None','空']]}
  const rows=[{scope:'binning',name:'user_splits',text:input}]
  const overrides=parseRows(rows,groups)
  assert.deepEqual(overrides.binning.user_splits,expected)
  const doc=parameterDocument([],{},overrides,groups)
  assert.deepEqual(JSON.parse(JSON.stringify(doc)),{user_splits:expected})
  for(const name of ['user_splits','binning.user_splits']){
    const edited=readParameterDocument("{'"+name+"':"+input+"}",[],groups)
    assert.deepEqual(edited.overrides,overrides)
    assert.deepEqual(parseRows(parameterRows(edited.overrides),groups),overrides)
  }
  const config=parseParameterJson("{'library_params':{'binning':{'user_splits':"+input+"}}}")
  assert.deepEqual(config.library_params.binning.user_splits,expected)
})

test('一维、二维和嵌套分箱配置保持空值位置，特殊值的空串不转为缺失',()=>{
  const literals = parseParameterValue(`{"渠道":[[np.nan],[""],['"'],['""'],["'"],['A\\\\B']]}`,'user_splits')
  assert.deepEqual(literals, {渠道:[[null],[''],['"'],['""'],["'"],['A\\B']]})
  assert.deepEqual(JSON.parse(JSON.stringify(literals)),literals)
  for(const token of ['np.nan','None','NaN','nan','pd.NA','null','空',"''",'""']){
    assert.deepEqual(parseParameterValue("{'分数':[0,"+token+",10]}",'user_splits'),{'分数':[0,null,10]})
    assert.deepEqual(parseParameterValue('[0,'+token+',10]','user_splits_y'),[0,null,10])
  }
  assert.deepEqual(parseParameterValue("[[''], [np.nan], ['a']]","user_splits_x"),[[''],[null],['a']])
  assert.deepEqual(parseParameterValue("['',np.nan,'np.nan']","special_codes"),['',null,'np.nan'])
  assert.deepEqual(parseParameterValue("{'user_splits':{'分数':[10,np.nan]}}","bin_params"),{user_splits:{分数:[10,null]}})
  assert.equal(parseParameterValue("O'Neil","title"),"O'Neil")
  assert.equal(parseParameterValue("np.nan","title"),'np.nan')
})

test('手工分箱拒绝重复键、重复缺失、错误转义、空组和表达式',()=>{
  for(const text of ["{'分数':[0],\"分数\":[1]}","{'分数':[np.nan,0,None]}","{'分数':[1,,3]}",
    "{'分数':[1,np.nan()]}","{'分数':[Infinity]}","{'分数':[1+2]}","{'渠道':[['a'],[]]}",
    "{'渠道':[['a\\q']]}","{'渠道':[['a]]}","{'渠道':[[null],[np.nan]]}","[1,2]"]){
    assert.throws(()=>parseParameterValue(text,'user_splits'),text)
  }
  assert.throws(()=>parseParameterJson('{"other":np.nan,"user_splits":{"a":[np.nan]}}'))
  assert.throws(()=>parseParameterValue("{'other':1}",'model_params'))
})

test('模型首屏优先当前模型的核心参数，同名报告参数保留在完整目录',()=>{
  const entries=[{id:'method',group:'评估报告'},{id:'cv'},{id:'model:C',group:'模型超参数'},{id:'features'},
    {id:'model:method',group:'模型超参数'},{id:'model_bins.method',scope:'model_bins'}]
  const ordered=orderParameters(entries,'model')
  assert.deepEqual(ordered.filter(s=>s.common).map(s=>s.id),['features','model:C','model:method','cv'])
  assert.deepEqual(ordered.filter(s=>!s.common).map(s=>s.id),['method','model_bins.method'])
})

test('树挖掘和二维分箱按各自的运行参数排序',()=>{
  const entries=['group','method','tree_depth','pair_binning.method_x'].map(id=>({id}))
  assert.deepEqual(orderParameters(entries,'binary').filter(s=>s.common).map(s=>s.id),['tree_depth','method'])
  assert.deepEqual(orderParameters(entries,'pair').filter(s=>s.common).map(s=>s.id),['pair_binning.method_x','method'])
})

test('参数按作用域和原始类型往返，删除后不再传值',()=>{
  const values={binning:{monotonic:'auto',missing_separate:false,user_splits:{x:[0,2]},special_codes:[],cat_cutoff:null,max_depth:2}}
  const rows=parameterRows(values)
  assert.deepEqual(JSON.parse(JSON.stringify(parseRows(rows,groups,'tree'))),values)
  assert.deepEqual(Object.keys(parseRows([],groups,'tree')),[])
})

test('切换算法、重复参数及无效 JSON 都不能静默提交',()=>{
  const rows=parameterRows({binning:{max_depth:2}})
  assert.throws(()=>parseRows(rows,groups,'quantile'),/max_depth/)
  assert.throws(()=>parseRows([...rows,...rows],groups,'tree'),/重复/)
  assert.throws(()=>parseRows([{...rows[0],text:'[1,'}],groups,'tree'),/JSON/)
})

const specs = [
  {key:'method', default:'quantile', choices:['quantile','tree'].map(value=>({value}))},
  {key:'max_n_bins', default:5, min:2, max:50},
]
const plain = obj => JSON.parse(JSON.stringify(obj))

test('表单直接输入文本和布尔值，JSON 改名、改值、删除后可继续用表单编辑',()=>{
  const rows = [
    {scope:'binning', name:'monotonic', text:'auto_asc_desc'},
    {scope:'binning', name:'missing_separate', text:'true'},
  ]
  const document = parameterDocument(specs, {method:'tree',max_n_bins:8}, parseRows(rows,groups,'tree'), groups)
  assert.deepEqual(document, {method:'tree',max_n_bins:8,monotonic:'auto_asc_desc',missing_separate:true})
  delete document.monotonic
  delete document.max_n_bins
  Object.assign(document, {missing_separate:false, max_depth:2, special_codes:[0], cat_cutoff:null})
  const {values,overrides} = readParameterDocument(JSON.stringify(document),specs,groups)
  assert.deepEqual(values, {method:'tree',max_n_bins:5})
  assert.deepEqual(plain(overrides), {binning:{missing_separate:false,max_depth:2,special_codes:[0],cat_cutoff:null}})
  assert.deepEqual(plain(parseRows(parameterRows(overrides),groups,values.method)),plain(overrides))
})

test('JSON 字符串中的保留字、结构和空白往返后保留原始类型',()=>{
  for(const value of ['auto', 'true', 'False', 'null', '12', '[]', '{', '', '  名称 ', '"标签"', false, 0, [], {x:[1,null]}]){
    const {overrides} = readParameterDocument(JSON.stringify({monotonic:value}),[],groups)
    const rows = parameterRows(overrides)
    assert.deepEqual(parseRows(rows,groups).binning.monotonic,value)
  }
})

test('模型参数、搜索空间对象和多个用途的同名值独立往返',()=>{
  const modelSpecs = [...specs, {key:'model:method',apiName:'method',default:'platt'},
    {key:'model:max_depth',apiName:'max_depth',default:3,jsonValue:true}, {key:'search_spaces',default:'{}',type:'json'}]
  const modelGroups = {roc:{params:{title:{}}}, ks:{params:{title:{}}}}
  const doc = {method:'tree','model.method':'beta',max_depth:null,search_spaces:{rf:{max_depth:[2,5]}},'roc.title':'ROC','ks.title':'KS'}
  const {values,overrides} = readParameterDocument(JSON.stringify(doc),modelSpecs,modelGroups)
  assert.equal(values['model:method'],'beta')
  assert.equal(values['model:max_depth'],null)
  assert.deepEqual(JSON.parse(values.search_spaces),doc.search_spaces)
  assert.deepEqual(parameterDocument(modelSpecs,values,overrides,modelGroups),{...doc,max_n_bins:5})
  assert.throws(()=>readParameterDocument('{"title":"?"}',modelSpecs,modelGroups),/roc.title.*ks.title/)
})

test('无效文档、重复键、错误类型和不适用于当前方法的参数被拒绝',()=>{
  for (const json of ['{', '[]', 'null','{"missing_separate":true,"missing_separate":false}',
    '{"monotonic":true,"binning.monotonic":false}', '{"missing_sep":true}', '{"max_depth":4}',
    '{"max_n_bins":"6"}', '{"max_n_bins":80}', '{"method":"unknown"}', '{"toString.title":42}']){
    assert.throws(()=>readParameterDocument(json,specs,groups))
  }
})
test('交叉验证 JSON 接受关闭和整数折数',()=>{
  const specs=[{key:'cv',label:'CV 交叉验证',type:'cv',default:null}]
  for(const cv of [null,2,3,10])assert.equal(readParameterDocument(JSON.stringify({cv}),specs,{}).values.cv,cv)
  assert.equal(readParameterDocument('{}',specs,{}).values.cv,null)
  for(const cv of [0,1,2.5,11,false,'3'])assert.throws(()=>readParameterDocument(JSON.stringify({cv}),specs,{}),/交叉验证折数/)
})

function formCatalog(forms, defaults={}) {
  const fields=Object.fromEntries(Object.values(forms).flat().map(key=>[key,{key,label:key,default:defaults[key]??null}]))
  return {forms:{binning:[],...forms},fields}
}

test('三方新建与重配共用完整表单，报告用途中的长表输出只更新顶层开关',()=>{
  const binning=['method','max_n_bins','min_n_bins','min_bin_size']
  const report=['date','amount','freq','pictures','corr','dropna','margins','long_format']
  const catalog=formCatalog({binning,third_party:[...binning,...report]},{
    method:'quantile',max_n_bins:5,min_n_bins:1,min_bin_size:1,freq:'M',pictures:['bin','ks'],corr:false,dropna:false,margins:true,long_format:false,
  })
  catalog.fields.pictures.choices=['ks','bin','hist'].map(value=>({value}))
  const columns=[{name:'放款时间',kind:'date'},{name:'放款金额',kind:'numeric'}]
  const specs=taskParameterSpecs(catalog,{kind:'third_party'},columns)
  assert.deepEqual(specs.map(s=>s.key),workflowSpecs(catalog,'third_party',columns).map(s=>s.key))
  const entries=orderParameters(specs.map(s=>({...s,id:s.key})),'third_party')
  assert.equal(entries.filter(s=>s.common).length,12)
  const groups={binning:{label:'一维分箱',methods:{tree:{max_depth:{}}}},feature_report:{label:'三方特征报告',params:{sheet:{}}}}
  const sections=parameterSections([...entries,{scope:'feature_report',key:'sheet'}],groups)
  const params=sections.get('feature_report').params
  assert.deepEqual(new Set(params.keys()),new Set([...report,'sheet']))
  assert.equal(formParameterValue(params.get('long_format'),'true'),true)
  assert.throws(()=>formParameterValue(params.get('long_format'),'1'),/类型/)
  assert.equal(formParameterValue(params.get('amount'),'放款金额'),'放款金额')
  assert.throws(()=>formParameterValue(params.get('amount'),'放款时间'),/可选/)
  assert.deepEqual(formParameterValue(params.get('pictures'),'["hist"]'),['hist'])
  assert.equal(params.get('freq').when({date:null}),false)
  assert.equal(params.get('freq').when({date:'放款时间'}),true)
  const text=JSON.stringify({'feature_report.long_format':true,'feature_report.sheet':'评估','binning.method':'tree',max_depth:2})
  const {values,overrides}=readParameterDocument(text,specs,groups)
  assert.equal(values.long_format,true)
  assert.deepEqual(plain(overrides),{feature_report:{sheet:'评估'},binning:{max_depth:2}})
  const doc=parameterDocument(specs,values,overrides,groups)
  assert.equal(doc.long_format,true)
  assert.ok(!Object.hasOwn(doc,'feature_report.long_format'))
  assert.throws(()=>readParameterDocument('{"long_format":true,"feature_report.long_format":false}',specs,groups),/重复/)
  assert.equal(readParameterDocument('{}',specs,groups).values.long_format,false)
})

test('按任务模式恢复参数，模型重配保留独立特征选择、搜索空间和正确的报告用途',()=>{
  const forms={single:['sample_key'],pair:['date'],binary:['tree_depth'],multiway:['tree_min_samples'],
    ruleset:['group'],legacy_strategy:['mining'],explore:['bins','freq'],interaction:['bins','freq'],
    model:['features','cv','search','search_spaces','scorecard','explain'],holdout:['use_holdout','test_size']}
  const catalog=formCatalog(forms,{search:false,scorecard:false,explain:false})
  for(const mode of ['single','pair','binary','multiway','legacy_strategy','ruleset','explore','interaction']){
    const config=['ruleset','explore','interaction'].includes(mode)?{kind:mode}:{kind:'strategy',strategy_mode:mode,workflow:mode!=='legacy_strategy'}
    assert.equal(taskParameterContext(config),mode)
    assert.deepEqual(taskParameterSpecs(catalog,config,[]).map(s=>s.key),forms[mode])
  }
  const experiment={kind:'model',workflow:true,model_mode:'experiment'}
  const specs=taskParameterSpecs(catalog,experiment,[])
  assert.deepEqual(specs.map(s=>s.key),['cv','search','search_spaces','scorecard','explain','use_holdout','test_size'])
  const saved={logistic:{C:[0.1,1]}}
  const doc=parameterDocument(specs,{cv:2,search:true,search_spaces:JSON.stringify(saved)}, {}, {})
  assert.deepEqual(doc.search_spaces,saved)
  assert.deepEqual(JSON.parse(readParameterDocument(JSON.stringify(doc),specs,{}).values.search_spaces),saved)
  assert.ok(!taskParameterSpecs(catalog,{...experiment,test_dataset:{id:'外部'}},[]).some(s=>s.key==='test_size'))
  const options={groups:{comparison:{},score_transform:{},importance:{}},scopes:{model:['comparison','score_transform','importance']}}
  assert.deepEqual(Object.keys(scopeOptions(options,'model',experiment)),['score_transform','importance'])
  assert.ok(scopeOptions(options,'model',{...experiment,model_mode:'compare'}).comparison)
  assert.deepEqual(Object.keys(scopeOptions(options,'model',{workflow:false})),['comparison'])
})

test('添加与 JSON 使用相同的类型检查和用途，模型、采样器和探索参数互不串用',()=>{
  const spec={key:'max_n_bins',default:5,integer:true,min:2,max:50}
  assert.throws(()=>formParameterValue(spec,'2.5'),/整数/)
  assert.throws(()=>readParameterDocument('{"max_n_bins":2.5}',[spec],{}),/整数/)
  assert.equal(formParameterValue({key:'selector',choices:[{value:'null'}]},'null'),'null')
  const entries=modelParameterSpecs({params:{C:1}}).map(s=>({...s,id:'model:C',key:'model:C',apiName:'C',group:'模型构造参数'}))
  const model={model:{label:'模型构造参数',params:{}},sampler:{label:'采样器',custom:true}}
  assert.ok(orderParameters(entries,'model')[0].common)
  const sections=parameterSections(entries,model)
  assert.equal(sections.get('model').params.get('C').key,'model:C')
  assert.equal(sections.get('sampler').custom,true)
  const catalog={groups:{trend_plot:{params:{shared_bins:{},title:{}}}},scopes:{explore:['trend_plot'],single:['trend_plot']},scope_fields:{explore:{trend_plot:['shared_bins']}}}
  assert.deepEqual(Object.keys(scopeOptions(catalog,'explore').trend_plot.params),['shared_bins'])
  assert.ok(scopeOptions(catalog,'single').trend_plot.params.title)
})
