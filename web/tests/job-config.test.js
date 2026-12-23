import test from 'node:test'
import assert from 'node:assert/strict'
import {matchesJob,featureConsent,rulePublication} from '../src/job-config.js'
import {workflowSpecs,workflowDefaults} from '../src/workflow-parameters.js'

test('已提交的训练结果只匹配相同字段、正类、阈值和样本版本',()=>{
  const dataset={id:'sample',revision:2,columns:[{name:'评分'},{name:'标签'},{name:'MOB1'}]}
  const config={kind:'model',features:[],target:'标签',positive_label:1,threshold:.1,test_dataset:{id:'test',revision:1}}
  const job={dataset_id:'sample',dataset_revision:2,config:{...config,features:['评分','MOB1']}}
  assert.ok(matchesJob(job,config,[dataset]))
  for(const changes of [{positive_label:0},{threshold:.5},{test_dataset:{id:'test',revision:2}},{features:['评分']}]){
    assert.ok(!matchesJob(job,{...config,...changes},[dataset]))
  }
  assert.ok(!matchesJob(job,config,[{...dataset,revision:3}]))
  assert.equal(featureConsent({...config,features:['评分','MOB1']}),false)
  assert.equal(featureConsent({...config,features:['标签']}),true)
  assert.equal(featureConsent({label_mode:'overdue',overdue:['MOB1'],features:['MOB1']}),true)
})

test('规则组合的顺序、表达式和逻辑改变时旧报告失效，文件中的逻辑优先',()=>{
  const rules=[{name:'甲',expression:'a>1'},{name:'乙',expression:'b>2'}]
  const config={kind:'ruleset',features:[],rule_logic:'and',selected_rules:rules}
  const job={dataset_id:'a',config:{...config,features:['a','b']}}
  assert.ok(matchesJob(job,config,[{id:'a'}]))
  for(const changes of [{rule_logic:'or'},{selected_rules:rules.slice().reverse()},{selected_rules:[rules[1]]}]){
    assert.ok(!matchesJob(job,{...config,...changes},[{id:'a'}]))
  }
  assert.deepEqual(rulePublication(JSON.stringify({name:'策略',logic:'and',rules}),'or'),{rules,logic:'and'})
  assert.deepEqual(rulePublication(JSON.stringify(rules),'or'),{rules,logic:'or'})
  assert.throws(()=>rulePublication('{"rules":[]}', 'or'),/logic/)
})

test('页面读取服务端参数目录并隔离不同表单实例',()=>{
  const catalog={forms:{model:['features','method'],binning:['method']},fields:{
    features:{key:'features',default:[],limit:35},method:{key:'method',default:'abc',choices:[{value:'abc',label:'新增算法'}]}}}
  const specs=workflowSpecs(catalog,'model',[{name:'评分'}])
  assert.equal(specs[0].limit,35)
  catalog.fields.features.workflow_limit=null
  assert.equal(workflowSpecs(catalog,'model')[0].limit,null)
  assert.equal(specs[1].choices[0].label,'新增算法')
  workflowDefaults(catalog,'model').features.push('评分')
  assert.deepEqual(workflowDefaults(catalog,'model'),{features:[],method:'abc'})
})
