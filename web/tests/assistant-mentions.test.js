import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {runInNewContext} from 'node:vm'
import {mentionCatalog,mentionResults} from '../src/assistant-mentions.js'

const secret='a1234567'.repeat(4)
const datasets=[
  {id:'virtual',name:'分组',isGroup:true},
  {id:'graph',name:'关系样本',kind:'graph'},
  {id:secret,name:'KM Loan',revision:3,columns:['客户明细']},
  {id:'group-child',name:'KM Loan / 老客',revision:2},
]
const menus=['datasets','explore','strategy','tasks','ai'].map((id,i)=>({id,name:['数据管理','数据探索','策略挖掘','任务管理','AI 工作台'][i]}))
const catalog=mentionCatalog({datasets,datasetLabel:d=>d.name,current:secret,menus,source:'#explore',recent:['#tasks/model/'+secret]})
const search=query=>mentionResults(catalog,query,'本次')

test('@ 优先展示当前数据集与业务页，候选列表不携带数据编号、明细或路由',()=>{
  const {items,choices}=search('')
  assert.deepEqual(items.map(x=>x.name),['KM Loan','关系样本','全部数据集','数据探索','任务管理','全部页面与页签'])
  assert.match(items[0].description,/当前.*版本 3/)
  assert.match(items[1].description,/图数据/)
  assert.doesNotMatch(JSON.stringify(items),new RegExp(secret+'|客户明细|#tasks|AI 工作台|分组'))
  assert.deepEqual(choices.get(items[0].value),{key:secret+':3'})
  assert.deepEqual(choices.get(items[4].value),{hash:'#tasks/model/'+secret})
  assert.equal(mentionResults(catalog,'','下次').choices.has(items[0].value),false)
})

test('@ 支持展开、中文和中英文混合搜索，并区分同名页面和页签',()=>{
  assert.equal(search('数据集').items.length,3)
  assert.deepEqual(search('数据集ｋＭloan老客').items,[])
  assert.deepEqual(search('数据集ｋＭloan').items.map(x=>x.name),['KM Loan','KM Loan / 老客'])
  assert.deepEqual(search('老客').items.map(x=>x.name),['KM Loan / 老客'])
  assert.deepEqual(search('数据探索').items.map(x=>x.section),['页面','页签'])
  assert.ok(search('页面').items.some(x=>x.name==='单变量规则挖掘'))
  for(const query of ['页签单变量','单变量','页面单变量','策略挖掘单变量']){
    const {items,choices}=search(query)
    assert.equal(items.length,1)
    assert.deepEqual(choices.get(items[0].value),{hash:'#strategy',tab:'single'})
  }
  assert.equal(search('AI 工作台').items.length,0)
  assert.ok(mentionResults({...catalog,data:[]},'','空').items.some(x=>x.section==='页面'))
})

test('长路径下的同级样本分别显示自身名称，按父级也可以找到对应版本',()=>{
  const rows=[{id:'a',name:'新客训练样本',revision:3},{id:'b',name:'老客验证样本',revision:1}]
  const parent='KM Loan / 首期账单'
  const source=mentionCatalog({datasets:rows,datasetLabel:row=>parent+'/'+row.name,menus,source:'#datasets',recent:[]})
  const {items,choices}=mentionResults(source,'首期账单','选取')
  assert.deepEqual(items.map(row=>row.name),['新客训练样本','老客验证样本'])
  assert.equal(items[0].path,parent+'/新客训练样本')
  assert.equal(items[0].description,'版本 3 · '+parent)
  assert.deepEqual(choices.get(items[1].value),{key:'b:1'})
})

function bridge(){
  const src=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')
  const channel='hscredit-context',origin='http://127.0.0.1:8765',sessionId='会话'
  const messages=[],edits=[],listeners=new Set()
  let source,slot,effect,rev=3
  const parent={postMessage(data,to){assert.equal(to,origin);messages.push(data)}}
  const react={createElement(){},useRef:()=>({current:{}}),useState:value=>[value,()=>{}],useEffect:fn=>{effect=fn}}
  const ctx={
    inject(keys,cb){if(keys.includes('inputTriggers'))cb(ctx)},
    effect(cb,name){if(name==='hscredit: mentions')cb()},
    inputTriggers:{registerSource(value){source=value}},
    slots:{inject(name,cb){if(name==='conversation.input.left')cb()},register(spec,fn){slot=fn}},
    sessions:{binding:()=>({ctx})},
    conversation:{input:{for:()=>({state:{getSnapshot:()=>({phase:'plain'})}})}},
  }
  const host={parent,__ModuleLoader__:{load:plugin=>plugin.factory(()=>react).apply(ctx)},
    addEventListener(name,fn){if(name==='message')listeners.add(fn)},removeEventListener(name,fn){listeners.delete(fn)}}
  runInNewContext(src,{window:host,document:{referrer:''},location:new URL('http://127.0.0.1:9100'),URL,crypto,setTimeout,clearTimeout})
  slot({sessionId,inputActions:{
    insertText(text,span){if(span.draftRev!==rev)return false;edits.push([text,span]);rev++;return true},
    insertQuote(text){edits.push(text);return true},persistDraft(){edits.push('保存')},
    submit(){assert.fail('选择引用不应自动提交')},
  }})
  effect()
  function receive(data,overrides={}){
    for(const fn of listeners)fn({source:parent,origin,data:{channel,sessionId,...data},...overrides})
  }
  receive({type:'init',hasMentions:true})
  return {source,receive,messages,edits,listeners,session:{sessionId}}
}

test('原生 @ 来源校验宿主、请求和会话，保留文件下钻，取消搜索时释放监听',async()=>{
  const {source,receive,messages,session,listeners}=bridge()
  assert.equal(source.trigger,'@')
  assert.ok(source.order<0)
  const control=new AbortController()
  const req={query:'风控',signal:control.signal}
  for(const flag of ['drilled','quoted'])assert.equal((await source.candidates(session,{...req,[flag]:true})).length,0)
  assert.equal((await source.candidates({sessionId:'其它'},req)).length,0)
  assert.equal(messages.length,1)
  const pending=source.candidates(session,req)
  const {requestId,type}=messages.at(-1)
  assert.equal(type,'mention-query')
  const result={type:'mention-results',requestId,items:[{name:'风控'}]}
  receive(result,{source:{}})
  receive(result,{origin:'http://127.0.0.1:8000'})
  receive({...result,requestId:'其它'})
  receive({...result,sessionId:'其它'})
  assert.equal(listeners.size,2)
  receive(result)
  assert.equal((await pending)[0].name,'风控')
  assert.equal(listeners.size,1)
  const canceled=source.candidates(session,req)
  control.abort()
  assert.equal((await canceled).length,0)
  assert.equal(listeners.size,1)
})

test('@ 只替换选中的触发词，重复回执不重复插入，慢请求不覆盖新草稿',()=>{
  const {source,receive,session,edits,messages}=bridge()
  const span={start:4,end:7,draftRev:3}
  assert.equal(source.onPick({session,span,candidate:{expand:'页面'}}).text,'@页面')
  const pick={session,span,candidate:{value:'请求:0'}}
  assert.equal(source.onPick(pick),'handled')
  assert.equal(messages.at(-1).type,'mention')
  assert.equal(edits.length,0)
  const reply={type:'quote',requestId:'投递',mentionId:'请求:0',text:'引用正文'}
  receive({...reply,mentionId:'其它'})
  assert.equal(messages.at(-1).type,'stale')
  receive(reply)
  receive(reply)
  assert.deepEqual(edits,[['',span],'引用正文','保存'])
  assert.equal(messages.at(-1).type,'consumed')
  source.onPick(pick)
  receive({...reply,requestId:'新投递'})
  assert.equal(messages.at(-1).type,'stale')
  assert.equal(edits.length,3)
})
