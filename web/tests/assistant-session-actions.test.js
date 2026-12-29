import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import test from 'node:test'
import {runInNewContext} from 'node:vm'
import {sharePreview} from '../../hscredit/resources/assistant/plugin/index.js'

const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')

test('会话右键复用原生 Markdown 和日志导出，选择其它行时不依赖当前会话，也不重复注册 ID 和反馈',()=>{
  const selected=[],notices=[],slots=new Map()
  let provider,dispose,disabled=false,active=0
  const contextMenus={
    notify:message=>notices.push(message),
    register(input){provider=input;return ()=>{provider=null}},
    resolve({kind,value}){
      assert.equal(kind,'sessionHeader')
      active++
      const items=[
        {id:'session-log-download.export/copy',label:'复制会话为 Markdown'},
        {id:'session-log-download.export/download',label:'下载 Session 日志',disabled},
        {id:'session.id/copy',label:'复制 Session ID'},
        {id:'session-log-download.feedback/feedback',label:'反馈'},
      ]
      return {
        source:{getSnapshot:()=>items},
        select:id=>selected.push([value.sessionId,id]),
        dispose:()=>{active--},
      }
    },
  }
  const ctx={
    contextMenus,inject(keys,fn){if(keys.includes('contextMenus'))fn(ctx)},
    effect(fn,name){if(name==='hscredit: session actions')dispose=fn()},
    slots:{inject(name,fn){fn()},register({name},render){slots.set(name,render)}},
  }
  const host={parent:{},__ModuleLoader__:{load:entry=>entry.factory(()=>({})).apply(ctx)}}
  runInNewContext(source,{window:host,document:{referrer:''},URL,location:new URL('http://127.0.0.1:9123')})
  assert.equal(provider.target,'session')
  assert(slots.has('conversation.session.header.utilities'))
  const a=provider.resolve({sessionId:'甲'}),b=provider.resolve({sessionId:'乙'})
  assert.deepEqual(Array.from(a,row=>row.label),['复制会话为 Markdown','下载 Session 日志','分享给外部'])
  a[0].run()
  b[1].run()
  disabled=true
  a[1].run()
  assert.equal(provider.resolve({sessionId:'甲'})[1].disabled,true)
  assert.deepEqual(selected,[['甲','session-log-download.export/copy'],['乙','session-log-download.export/download']])
  assert.equal(notices.length,1)
  assert.equal(active,0)
  dispose()
  assert.equal(provider,null)
})

const text=value=>({type:'text',text:value})
const question=(content,kind='user')=>({type:'user/message',surfaceOp:'append',data:{source:{kind},content}})
const answer=content=>({type:'assistant/message',surfaceOp:'append',data:{message:{content}}})
function preview(events,id='指定会话'){
  const ctx={get:name=>{
    assert.equal(name,'sessionQuery')
    return {readSession:async sessionId=>{
      assert.equal(sessionId,'指定会话')
      if(!events)throw Error('不应显示的本机目录')
      return {events}
    }}
  }}
  return sharePreview(ctx,new Request('http://localhost/api/hscredit/share-preview?'+new URLSearchParams({sessionId:id})))
}

test('分享只取提问和每轮最终答复，排除页面、数据引用、附件、工具参数、推理和内部消息',async()=>{
  const ref='a'.repeat(32)
  const page=['> 衡枢业务上下文','> \`\`\`json','> {"html":"内部页面"}','> \`\`\`'].join('\n')
  const result=await preview([
    {type:'session/title',data:{title:'内部标题'}},{type:'turn/start'},
    question([text(page+'\n\n> 表格数据 · 版本 3\n> 【数据引用：'+ref+'】\n问题一'),{type:'file',attachment:{name:'合同'}}]),
    question([text('内部提示')],'hscredit-guide'),
    answer([text('处理中'),{type:'tool-call',arguments:'参数'}]),
    {type:'tool/result',data:{message:{content:[text('工具结果')]}}},
    answer([{type:'reasoning',text:'分析过程'},text('最终答复'),{type:'image',attachment:{name:'图像'}}]),
    {type:'turn/end'},{type:'turn/start'},
    question([text('问题二')]),answer([text('中间消息')]),answer([text('第二轮答复')]),{type:'turn/end'},
    {type:'turn/start'},answer([text('未完成的消息')]),
  ])
  assert.equal(result.headers.get('cache-control'),'no-store')
  assert.equal(await result.text(),'提问\n问题一\n\n回答\n最终答复\n\n提问\n问题二\n\n回答\n第二轮答复')
})

test('空会话、缺失或无法读取的会话不回退到其它会话，不暴露内部错误',async()=>{
  assert.equal(await (await preview([])).text(),'')
  assert.equal((await preview([], '')).status,400)
  const missing=await preview(null)
  assert.equal(missing.status,404)
  assert.doesNotMatch(await missing.text(),/本机目录/)
})
