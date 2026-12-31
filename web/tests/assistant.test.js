import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {runInNewContext} from 'node:vm'
import {effectScope,ref} from 'vue'
import {ASSISTANT_STORAGE_KEY,assistantEvents,chatHistory,useAssistant} from '../src/assistant.js'

const bytes=text=>new TextEncoder().encode(text)
const stream=(...events)=>new Response([...events,{type:'done'}].map(e=>JSON.stringify(e)).join('\n')).body

test('按字节拆开的中文增量与连续多行事件均只读一次，支持无末尾换行',async()=>{
  const data=bytes('\n{"type":"delta","text":"坏样本率"}\r\n{"type":"delta","text":"12%"}\n{"type":"done"}')
  const body=new ReadableStream({start(controller){
    for(const byte of data)controller.enqueue(Uint8Array.of(byte))
    controller.close()
  }})
  const text=[]
  for await(const event of assistantEvents(body))text.push(event.text)
  assert.deepEqual(text,['坏样本率','12%'])
  assert.equal(body.locked,false)
})

test('中途断流、显式失败和无效事件不当作成功',async()=>{
  async function drain(body){for await(const event of assistantEvents(body))assert.equal(event.type,'delta')}
  await assert.rejects(drain(new Response('{"type":"delta","text":"处理中"}\n').body),/意外中断/)
  await assert.rejects(drain(stream({type:'error',message:'版本不存在'})),/版本不存在/)
  await assert.rejects(drain(new Response('未知格式').body),/格式不正确/)
})

test('对话保留完整问答对与任务引用，剔除本地操作、失败结果、调用参数和超限历史',()=>{
  const chat=Array.from({length:15},(_,i)=>({prompt:'提问'+i,reply:'答复'+i,calls:[]}))
  chat.push({prompt:'训练',reply:'已提交',calls:[{args:{key:'保密'},result:{job_id:'abc',例子:'原始值'}}]},
    {prompt:'快捷工具',local:true},{prompt:'未完成',error:'已取消'})
  const messages=chatHistory(chat,'进度')
  assert.equal(messages.length,21)
  assert.deepEqual(messages.slice(-3),[
    {role:'user',content:'训练'},{role:'assistant',content:'已提交\n平台任务编号 abc'},{role:'user',content:'进度'},
  ])
  assert.equal(messages[0].content,'提问6')
  const full=chatHistory(Array(4).fill({prompt:'问'.repeat(12000),reply:'答'.repeat(15000),calls:[]}), '问题')
  assert.equal(full.length,3)
  assert.ok(full.every(m=>m.content.length<=12000))
})

test('工具回执刷新任务，切换版本、数据集和会话时相互隔离',async t=>{
  const data=ref({id:'A',revision:1}),sent=[],scope=effectScope()
  t.after(()=>scope.stop())
  let refresh=0
  const state=scope.run(()=>useAssistant(()=>data.value,async payload=>{
    sent.push(payload)
    return stream({type:'tool_start',name:'hscredit_submit_job',arguments:{kind:'model'}},
      {type:'tool_result',name:'hscredit_submit_job',result:{job_id:'123'}},{type:'delta',text:'已提交'})
  },()=>refresh++))
  await state.send('训练')
  assert.equal(refresh,1)
  const first=state.current.value
  assert.equal(first.turns[0].calls.length,1)
  assert.equal(first.turns[0].calls[0].result.job_id,'123')
  state.create()
  assert.equal(state.choices.value.length,2)
  await state.send('另一个会话')
  assert.equal(sent[1].messages.length,1)
  state.remove()
  assert.equal(state.current.value,first)
  data.value.revision=2
  assert.equal(state.current.value.turns.length,0)
  await state.send('分箱',{name:'hscredit_binning',arguments:{feature:'x',target:'y'}})
  assert.deepEqual(sent[2],{dataset_id:'A',revision:2,tool:{name:'hscredit_binning',arguments:{feature:'x',target:'y'}}})
  data.value={id:'B',revision:2}
  await state.send('统计')
  assert.deepEqual(sent[3],{dataset_id:'B',revision:2,messages:[{role:'user',content:'统计'}]})
  data.value={id:'A',revision:1}
  assert.equal(state.current.value,first)
})

test('数据版本变化立即取消旧请求，迟到的事件不能污染新对话或重置新请求的状态',async t=>{
  const data=ref({id:'A',revision:1}),pending=[],scope=effectScope()
  t.after(()=>scope.stop())
  const state=scope.run(()=>useAssistant(()=>data.value,(_,signal)=>new Promise(resolve=>pending.push({signal,resolve})),()=>assert.fail()))
  const first=state.send('旧问题')
  await state.send('重复发送')
  assert.equal(pending.length,1)
  data.value.revision++
  assert.equal(pending[0].signal.aborted,true)
  const second=state.send('新问题')
  pending[0].resolve(stream({type:'tool_result',name:'hscredit_job',result:{job_id:'旧任务'}}))
  await first
  assert.equal(state.busy.value,true)
  pending[1].resolve(stream({type:'delta',text:'新的'},{type:'delta',text:'回答'}))
  await second
  assert.equal(state.busy.value,false)
  assert.deepEqual(state.current.value.turns.map(turn=>turn.reply),['新的回答'])
})

test('流式请求复用平台认证并转发取消信号，展示服务端错误',async t=>{
  const original=globalThis.fetch,controller=new AbortController()
  globalThis.location={hash:''}
  globalThis.sessionStorage={getItem:()=> '平台令牌'}
  t.after(()=>{globalThis.fetch=original;delete globalThis.location;delete globalThis.sessionStorage})
  globalThis.fetch=async(path,options)=>{
    assert.equal(path,'/api/assistant/chat')
    assert.equal(options.method,'POST')
    assert.equal(options.signal,controller.signal)
    assert.equal(options.headers.Authorization,'Bearer 平台令牌')
    assert.equal(options.headers['Content-Type'],'application/json')
    assert.deepEqual(JSON.parse(options.body),{revision:3})
    return Response.json({detail:'数据版本已变更'},{status:409})
  }
  const {assistantChat}=await import('../src/api.js')
  await assert.rejects(assistantChat({revision:3},controller.signal),/数据版本已变更/)
})

function tab(t){
  const entries=new Map()
  const storage={getItem:key=>entries.get(key)??null,setItem:(key,value)=>entries.set(key,value),removeItem:key=>entries.delete(key)}
  globalThis.window=Object.assign(new EventTarget(),{sessionStorage:storage})
  t.after(()=>{delete globalThis.window})
  return storage
}

test('同标签页刷新恢复每个版本的选中会话、草稿和任务编号，不接受其他版本的会话 ID',async t=>{
  const storage=tab(t),data=ref({id:'A',revision:1}),scope=effectScope()
  const make=()=>useAssistant(()=>data.value,async()=>stream({type:'tool_result',name:'hscredit_job',result:{job_id:'abc'}}),()=>{})
  const first=scope.run(make)
  await first.send('核对任务')
  const chosen=first.active.value
  first.create()
  first.active.value=chosen
  first.current.value.draft='待确认'
  data.value.revision=2
  const other=first.active.value
  first.current.value.draft='新版'
  data.value.revision=1
  first.active.value=other
  assert.equal(first.active.value,chosen)
  window.dispatchEvent(new Event('pagehide'))
  assert.ok(storage.getItem(ASSISTANT_STORAGE_KEY).includes('待确认'))
  scope.stop()
  const next=effectScope(),second=next.run(make)
  assert.equal(second.active.value,chosen)
  assert.equal(second.current.value.draft,'待确认')
  assert.equal(second.current.value.turns[0].calls[0].result.job_id,'abc')
  second.remove()
  assert.equal(second.choices.value.length,1)
  assert.ok(!storage.getItem(ASSISTANT_STORAGE_KEY).includes('待确认'))
  data.value.revision=2
  assert.equal(second.current.value.draft,'新版')
  assert.equal(second.active.value,other)
  next.stop()
})

test('刷新时标记中断并保留回执，不将半轮回复交给模型',async t=>{
  const storage=tab(t),scope=effectScope(),data=()=>({id:'A',revision:1})
  let resolve
  const first=scope.run(()=>useAssistant(data,()=>new Promise(done=>{resolve=done})))
  const pending=first.send('尚在执行')
  const turn=first.current.value.turns[0]
  turn.reply='不完整的回复'
  turn.calls.push({name:'hscredit_job',result:{job_id:'abcd'}})
  window.dispatchEvent(new Event('pagehide'))
  const snapshot=storage.getItem(ASSISTANT_STORAGE_KEY)
  scope.stop()
  resolve(stream())
  await pending
  storage.setItem(ASSISTANT_STORAGE_KEY,snapshot)
  const next=effectScope(),second=next.run(()=>useAssistant(data))
  assert.match(second.current.value.turns[0].error,/中断/)
  assert.equal(second.current.value.turns[0].calls[0].result.job_id,'abcd')
  assert.deepEqual(chatHistory(second.current.value.turns,'核对'),[{role:'user',content:'核对'}])
  next.stop()
})

test('缓存结构错误、存储空间不足时仍可本地对话，恢复空间后可以重新保存',async t=>{
  const storage=tab(t),scope=effectScope(),write=storage.setItem
  write(ASSISTANT_STORAGE_KEY,'[["损坏",{"sessions":[{"id":2}]}]]')
  const state=scope.run(()=>useAssistant(()=>({id:'A'}),async()=>stream({type:'delta',text:'本地回复'})))
  assert.match(state.storageError.value,/恢复/)
  storage.setItem=()=>{throw new Error('QuotaExceededError')}
  await state.send('你好')
  assert.match(state.storageError.value,/空间不足/)
  assert.equal(state.current.value.turns[0].reply,'本地回复')
  storage.setItem=write
  state.create()
  assert.equal(state.storageError.value,'')
  assert.ok(storage.getItem(ASSISTANT_STORAGE_KEY).includes('本地回复'))
  scope.stop()
})

test('登录令牌变更清空助手缓存，同一令牌刷新保留记录',async t=>{
  globalThis.sessionStorage=tab(t)
  globalThis.history={replaceState(){}}
  globalThis.location={hash:'#token=first',pathname:'/'}
  t.after(()=>{delete globalThis.sessionStorage;delete globalThis.history;delete globalThis.location})
  sessionStorage.setItem('hscredit-token','first')
  sessionStorage.setItem(ASSISTANT_STORAGE_KEY,'旧会话')
  await import('../src/api.js?same-user')
  assert.equal(sessionStorage.getItem(ASSISTANT_STORAGE_KEY),'旧会话')
  location.hash='#token=second'
  await import('../src/api.js?switch-user')
  assert.equal(sessionStorage.getItem(ASSISTANT_STORAGE_KEY),null)
  assert.equal(sessionStorage.getItem('hscredit-token'),'second')
})

test('原生工作台插件绑定父窗口、来源和会话，成功写入草稿才回执，重发不重复插入',()=>{
  const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')
  const channel='hscredit-context',origin='http://127.0.0.1:8765',sessionId='current',sent=[],inserted=[]
  let slot,listener,effect,accepted=false
  const parent={postMessage:(payload,target)=>sent.push({payload,target})}
  const react={
    createElement:(tag,props,...children)=>({tag,props,children}),
    useEffect:callback=>{effect=callback},
    useRef:()=>({current:{}}),
    useState:value=>[value,()=>{}],
  }
  const slots={inject:(name,register)=>{if(name==='conversation.input.left')register()},register:(spec,render)=>{
    assert.equal(spec.name,'conversation.input.left')
    slot=render
  }}
  const host={
    parent,addEventListener:(_,callback)=>{listener=callback},removeEventListener:()=>{listener=null},
    __ModuleLoader__:{load:plugin=>plugin.factory(()=>react).apply({slots,inject(){},effect(){}})},
  }
  runInNewContext(source,{window:host,document:{referrer:''},location:new URL('http://127.0.0.1:9100'),URL})
  const inputActions={
    insertQuote:(text,summary)=>{if(accepted)inserted.push([text,summary.body]);return accepted},
    captureInsertion:()=>({start:0,end:2,draftRev:3}),
    insertText:(text,span)=>{inserted.push([text,{...span}]);return true},
    persistDraft(){},
  }
  const actions=slot({sessionId,inputActions})
  const dispose=effect()
  const receive=(type,params={},overrides={})=>listener({source:parent,origin,data:{channel,type,sessionId,...params},...overrides})
  receive('init',{},{source:{}})
  receive('init',{},{origin:'https://example.org'})
  assert.equal(sent.length,0)
  receive('init')
  assert.equal(sent[0].payload.type,'ready')
  assert.equal(sent[0].payload.sessionId,sessionId)
  for(const button of actions.children.filter(node=>node.tag==='button'))button.props.onClick()
  assert.deepEqual(sent.slice(1).map(e=>e.payload.type),['pick','page'])
  const quote={text:'字段信息',summary:'分箱',requestId:'req1'}
  receive('quote',quote)
  assert.equal(sent.length,3)
  accepted=true
  receive('quote',quote,{origin:'http://127.0.0.1:8766'})
  receive('quote',quote,{source:{}})
  receive('quote',{...quote,sessionId:'other'})
  assert.equal(inserted.length,0)
  receive('quote',quote)
  receive('quote',quote)
  receive('suggest',{text:'分析字段',requestId:'req2'})
  assert.deepEqual(inserted,[['字段信息','分箱'],['\n分析字段',{start:2,end:2,draftRev:3}]])
  assert.deepEqual(sent.filter(e=>e.payload.type==='consumed').map(e=>e.payload.requestId),['req1','req1','req2'])
  receive('init',{hasPages:true})
  const controls=slot({sessionId,inputActions}).children.filter(node=>node.tag==='button')
  assert.deepEqual(controls.map(node=>node.props['aria-label']),['点选内容','点选内容页面列表','引用页面'])
  controls[1].props.onClick()
  assert.equal(sent.at(-1).payload.type,'pick-page')
  receive('init',{hasPages:true,hasTools:true})
  const legacy=slot({sessionId,inputActions}).children.filter(node=>node.tag==='button')
  assert.deepEqual(legacy.map(node=>node.props['aria-label']),['点选内容','点选内容页面列表','引用页面'])
  for(const node of legacy)node.props.onClick()
  assert.deepEqual(sent.slice(-3).map(event=>event.payload.type),['pick','pick-page','page'])
  assert.ok(sent.every(e=>e.target===origin))
  dispose()
  assert.equal(listener,null)
})

test('已发送问题只将完整的衡枢页面或控件快照显示为独立预览标签',()=>{
  const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')
  let rule,render
  const context={
    effect(){},
    inject:(_,register)=>register({
      slots:context.slots,
      effect:callback=>callback(),
      uiConversation:{userText:{register:value=>{rule=value}}},
    }),
    slots:{
      inject:(name,register)=>{if(name==='conversation.user.text.node')register()},
      register:(spec,component)=>{assert.equal(spec.key,rule.id);render=component},
    },
  }
  const react={createElement:(tag,props,...children)=>({tag,props,children})}
  const host={parent:{},__ModuleLoader__:{load:plugin=>plugin.factory(()=>react).apply(context)}}
  runInNewContext(source,{window:host,document:{referrer:''},location:new URL('http://127.0.0.1:9100'),URL})
  const quote=data=>['衡枢业务上下文','```json',JSON.stringify(data),'```'].map(line=>'> '+line).join('\n')
  const page={title:'模型构建',actualData:{html:'<main>模型构建</main>'}}
  const item={label:'比较模型',html:'<button>比较模型</button>'}
  const full=quote({application:'hscredit',page,selection:[]})
  const control=quote({application:'hscredit',page:{title:page.title},selection:[item]})
  for(const other of ['> 【数据引用：abc】',full.replace('hscredit','other'),full.slice(0,-1),quote({application:'hscredit',page:{title:'页面'},selection:[]})]){
    assert.equal(rule.match(other,0),undefined)
  }
  const text='原有文字\n\n'+full+'\n\n'+control+'\n\n我的问题'
  let from=0
  for(const [block,label] of [[full,page.title],[control,item.label]]){
    const node=rule.match(text,from)
    assert.equal(text.slice(node.start,node.end),block)
    const tag=render({node}).children[0]
    assert.equal(tag.props['aria-label'],'预览引用 '+label)
    assert.deepEqual(tag.children,[label])
    from=node.end
  }
  assert.equal(rule.match(text,from),undefined)
})

for(const notebook of [false,true])test('常用任务按本机笔记本能力展示，选项只写入草稿并保留选中文本，笔记本='+notebook,()=>{
  const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')
    .replace('/* hscredit:notebook */ false',String(notebook))
  const entries=new Map(),inserted=[]
  let saved=0,opened=false,phase='plain',accepted=true
  const react={
    createElement:(tag,props,...children)=>({tag,props,children}),
    useState:()=>[opened,value=>{opened=value}],
  }
  const slots={
    inject:(name,register)=>{register();assert.ok(entries.has(name))},
    register:(spec,render)=>entries.set(spec.name,{spec,render}),
  }
  const primitives={Menu:'原生菜单',IconChevronDownOutlineRegular:'下拉'}
  const host={parent:{},__ModuleLoader__:{load:plugin=>plugin.factory(name=>name==='react'?react:primitives).apply({slots,inject(){},effect(){}})}}
  runInNewContext(source,{window:host,document:{referrer:''},location:new URL('http://127.0.0.1:9100'),URL})
  assert.deepEqual([...entries.keys()].sort(),['conversation.chat.user-actions','conversation.hero.options','conversation.input.left','conversation.input.placeholder','conversation.user.text.node'])
  assert.equal(entries.get('conversation.chat.user-actions').spec.id,'hscredit-history-edit')
  const hint=entries.get('conversation.input.placeholder')
  assert.equal(hint.spec.select({}),null)
  assert.ok(hint.spec.select({sessionId:'新会话'}))
  assert.match(hint.render(),/查数据集.*分析风险.*配置并执行任务.*@.*页面/)
  const inputActions={
    captureInsertion:()=>({start:1,end:3,draftRev:7}),
    insertText:(text,span)=>{inserted.push([text,{...span}]);return accepted},
    persistDraft:()=>saved++,
    submit:()=>assert.fail('示例不能直接发送'),
  }
  const menu=()=>entries.get('conversation.hero.options').render({inputActions,useInput:select=>select({phase})})
  assert.equal(menu().tag,'原生菜单')
  assert.equal(menu().props.anchor.props['aria-label'],'常用任务')
  menu().props.anchor.props.onClick()
  assert.equal(menu().props.open,true)
  assert.equal(inserted.length,0)
  const rows=menu().props.items.filter(row=>!row.type)
  const lab=notebook?['jupyter-read','jupyter-run']:[]
  assert.deepEqual(Array.from(rows,row=>row.id),['datasets','profile','trend','plan','run','jobs','flow',...lab,'concept','web','python'])
  assert.match(rows[0].prompt,/平台有哪些数据集.*只查目录/)
  assert.match(rows[3].prompt,/预检配置.*先不提交/)
  assert.match(rows[4].prompt,/已确认.*数据版本.*预检通过后只提交一次.*编号和状态/)
  assert.match(rows[5].prompt,/最近的任务.*失败原因.*不要重跑/)
  assert.match(rows[6].prompt,/生成流程.*先不保存或运行/)
  if(notebook){
    assert.match(rows[7].prompt,/JupyterLab.*只读取.*不执行/)
    assert.match(rows[8].prompt,/JupyterLab.*代码并执行.*实际输出/)
  }
  assert.match(rows[8+lab.length].prompt,/演示.*不运行任务/)
  for(const row of rows){
    menu().props.onSelect(row.id)
    assert.equal(menu().props.open,false)
    assert.deepEqual(inserted.at(-1),['\n'+row.prompt,{start:3,end:3,draftRev:7}])
  }
  assert.equal(saved,10+lab.length)
  phase='sending'
  assert.equal(menu().props.anchor.props.disabled,true)
  menu().props.onSelect('run')
  phase='plain'
  menu().props.onSelect('未知选项')
  assert.equal(inserted.length,10+lab.length)
  accepted=false
  menu().props.onSelect('flow')
  assert.equal(inserted.length,11+lab.length)
  assert.equal(saved,10+lab.length)
})
