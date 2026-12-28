import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {runInNewContext} from 'node:vm'
import {historyFile} from '../../hscredit/resources/assistant/plugin/index.js'

const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')
const question=(seq,id,content)=>({seq,type:'user/message',data:{id,source:{kind:'user'},content}})
const text=value=>({type:'text',text:value})

test('附件只从指定会话中对应的问题和内容序号读取，不接受路径、其它消息或非用户内容',async()=>{
  const ref={name:'同名.txt',bytes:3,attachmentId:'文件二'}
  const event=question(7,'问题',[{type:'file',attachment:{...ref,attachmentId:'文件一'}},text('文字'),{type:'file',attachment:ref}])
  let reads=0
  const services={
    sessionQuery:{async readEvent({sessionId,seq}){
      if(sessionId!=='原会话'||seq!==7)throw Error('不可读')
      return {target:event}
    }},
    attachments:{async *readFileStream(item){
      assert.equal(item,ref)
      reads++
      yield new TextEncoder().encode('abc')
    }},
  }
  function request(extra={}){
    const body={sessionId:'原会话',seq:7,messageId:'问题',index:2,...extra}
    return historyFile({get:key=>services[key]},new Request('http://localhost/api/hscredit/history-file',{method:'POST',body:JSON.stringify(body)}))
  }
  for(const row of [{sessionId:'其它会话'},{messageId:'其它问题'},{seq:6},{index:1},{index:4},{index:-1},{index:'../../private'}]){
    assert.ok(!(await request(row)).ok)
  }
  event.data.source.kind='tool'
  assert.equal((await request()).status,404)
  event.data.source.kind='user'
  assert.equal(reads,0)
  const result=await request()
  assert.equal(result.headers.get('cache-control'),'no-store')
  assert.equal(await result.text(),'abc')
  assert.equal(reads,1)
})

// 用与其它助手测试相同的原生插槽入口，保留每个组件的 hook 状态，观察 fork 和发送的真实参数。
function fixture(events,{failure=false,more=false,inbox={},navigationError=false}={}){
  const slots=new Map(),storage=new Map(),forks=[],sent=[],opened=[],released=[],removed=[]
  const row={isConnected:true}
  let effect,receive,cursor,state
  const react={
    createElement:(tag,props,...children)=>({tag,props,children}),
    useRef:value=>state[cursor++]??={current:value},
    useEffect:callback=>{effect=callback},
    useLayoutEffect(){},
    useState:value=>{
      const values=state,i=cursor++
      if(!(i in values))values[i]=value
      return [values[i],next=>{values[i]=typeof next==='function'?next(values[i]):next}]
    },
  }
  function component(render,props){
    const values=[]
    return ()=>{state=values;cursor=0;return render(props)}
  }
  const parent={postMessage(){}},origin='http://127.0.0.1:8765'
  const eventSource=rows=>({getSnapshot:()=>({hasMore:more,entries:(more?rows.slice(-1):rows).map(event=>({type:'event',event}))})})
  const binding={sessionId:'原会话',eventSource:eventSource(events),session:{async loadThrough(seq){assert.equal(seq,0);more=false}}}
  const child={
    session:{
      id:'新会话',projections:{faceOf:name=>({getSnapshot:()=>name==='inbox'?inbox:undefined})},
      async updateQueue(id,action){removed.push([id,action.kind]);return {ok:true}},
    },
    eventSource:eventSource([question(20,'新消息',[])]),
  }
  const context={
    inject(){},effect(){},
    slots:{inject:(name,register)=>register(),register:(spec,render)=>slots.set(spec.name,render)},
    sessions:{
      binding:()=>binding,
      using:async(id,options,callback)=>{assert.equal(id,'新会话');return callback({binding:child})},
      list:{getSnapshot:()=>({byId:{原会话:{},新会话:{}}})},
    },
    uiWorkspace:{
      async forkSession(id,_,options){forks.push([id,options.atSeq]);return '新会话'},
      openSession(id){if(navigationError)throw Error('未打开');opened.push(id)},
    },
    conversation:{
      createDrafts:()=>[],
      releaseDraftAttachments:rows=>released.push(rows),
      async sendSession(session,body,_,mode){
        sent.push([session.id,body,mode])
        return {kind:failure?'error':'success'}
      },
    },
  }
  const window={parent,addEventListener(name,fn){if(name==='message')receive=fn},dispatchEvent(){},
    __ModuleLoader__:{load:plugin=>plugin.factory(name=>name==='react-dom'?{createPortal:node=>node}:react).apply(context)}}
  const localStorage={setItem:(key,value)=>storage.set(key,value),getItem:key=>storage.get(key)||null}
  runInNewContext(source,{window,document:{referrer:''},location:new URL('http://127.0.0.1:9000'),URL,
    AbortSignal,AbortController,Event,crypto,localStorage})
  const sessionId='原会话'
  const composer=component(slots.get('conversation.input.left'),{sessionId,inputActions:{}})()
  composer.props.ref.current={}
  effect()
  receive({source:parent,origin,data:{channel:'hscredit-context',type:'init'}})
  const actions=component(slots.get('conversation.chat.user-actions'),{sessionId,messageId:'旧消息'})
  async function edit(){
    const action=actions().children[0]
    action.props.ref.current={closest:()=>row}
    await action.props.onClick()
    const portal=actions().children.at(-1)
    assert.ok(portal)
    const render=component(portal.tag,portal.props)
    return {render,initial:portal.props.initial,submit:()=>render().children.at(-1).children.at(-1).props.onClick()}
  }
  return {actions,edit,forks,sent,opened,released,storage,removed}
}

test('修改旧问题只分支到上一轮结束，重发时不带入原回答、后续问答或旧的数据授权',async()=>{
  const block=['衡枢业务上下文','```json',JSON.stringify({application:'hscredit',selection:[],page:{title:'数据管理',actualData:{html:'<main>内容</main>'}}}),'```'].map(line=>'> '+line).join('\n')
  const data='> 表格数据 · 版本 1\n> 【数据引用：'+'a'.repeat(32)+'】'
  const ctx=fixture([
    {type:'turn/end',seq:3},{type:'agent/inbox/spliced',seq:4,data:{inserted:[{id:'旧消息'}]}},
    {type:'turn/start',seq:5},question(6,'旧消息',[text(['原问题',block,data].join('\n\n'))]),
    {type:'turn/end',seq:9},question(10,'后续',[text('不带入')]),
  ],{more:true})
  const {initial,render,submit}=await ctx.edit()
  assert.equal(initial.text,'原问题')
  assert.equal(initial.quotes[0].block.html,'<main>内容</main>')
  assert.equal(initial.data.length,1)
  const editor=render()
  assert.ok(!editor.children.find(node=>node?.tag==='label').children[0].props.checked)
  editor.children.find(node=>node?.tag==='textarea').props.onChange({target:{value:'修改后'}})
  await Promise.all([submit(),submit()])
  assert.deepEqual(ctx.forks,[['原会话',3]])
  assert.deepEqual(ctx.sent,[['新会话','修改后\n\n'+block,'queue']])
  assert.deepEqual(ctx.opened,['新会话'])
  assert.ok(JSON.stringify([...ctx.storage]).includes('新消息'))
  assert.doesNotMatch(JSON.stringify([...ctx.storage]),/修改后|数据管理|原问题/)
  ctx.actions().children[2].children[2].props.onClick()
  assert.deepEqual(ctx.opened,['新会话','新会话'])
})

test('编辑第一轮时排除原请求入队事件，发送被拒绝后保留编辑内容和原会话',async()=>{
  const ctx=fixture([
    {type:'agent/inbox/spliced',seq:1,data:{inserted:[{id:'旧消息'}]}},
    {type:'turn/start',seq:2},question(3,'旧消息',[text('原问题')]),
  ],{failure:true})
  const {render,submit}=await ctx.edit()
  render().children.find(node=>node?.tag==='textarea').props.onChange({target:{value:'新问题'}})
  await submit()
  assert.deepEqual(ctx.forks,[['原会话',0]])
  assert.deepEqual(ctx.opened,[])
  assert.equal(ctx.storage.size,0)
  assert.equal(ctx.released.length,1)
  assert.equal(render().children.find(node=>node?.tag==='textarea').props.value,'新问题')
  assert.match(render().children.find(node=>node?.props?.role==='alert').children[0],/发送失败/)
})

test('连续排队时保留前一轮完整回答，清除分支继承的排队项，原会话不变',async()=>{
  const inbox={'next-turn':[{id:'旧消息'},{id:'后续'}],'next-step':[{id:'引导'}]}
  const ctx=fixture([
    {type:'agent/inbox/spliced',seq:2,data:{inserted:inbox['next-turn']}},
    {type:'turn/end',seq:8},{type:'turn/start',seq:9},question(10,'旧消息',[text('原问题')]),
  ],{inbox})
  const {submit}=await ctx.edit()
  await submit()
  assert.deepEqual(ctx.forks,[['原会话',8]])
  assert.deepEqual(ctx.removed,[['旧消息','remove'],['后续','remove'],['引导','remove']])
  assert.equal(ctx.sent.length,1)
})

test('原生发送成功后切换失败不能再次提交，也不释放已交给会话的附件',async()=>{
  const ctx=fixture([{type:'turn/end',seq:5},question(10,'旧消息',[text('原问题')])],{navigationError:true})
  const {render,submit}=await ctx.edit()
  await submit()
  assert.match(render().children.find(node=>node?.props?.role==='alert').children[0],/已发送/)
  await submit()
  assert.equal(ctx.sent.length,1)
  assert.equal(ctx.released.length,0)
})
