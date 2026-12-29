import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {test} from 'node:test'
import {runInNewContext} from 'node:vm'

const source=readFileSync(new URL('../../hscredit/resources/assistant/plugin/client.js',import.meta.url),'utf8')

function setup(){
  let capture,dispose,applyDefaults
  const ctx={
    inject(){},slots:{inject(){}},
    effect(fn,name){if(name==='hscredit: imported model reasoning')dispose=fn()},
  }
  const host={
    parent:{},__ModuleLoader__:{load:plugin=>plugin.factory(()=>({})).apply(ctx)},
    addEventListener(type,fn,early){
      assert.equal(type,'click')
      assert.equal(early,true)
      capture=fn
    },
    removeEventListener(type,fn){assert.equal(fn,capture);capture=null},
  }
  runInNewContext(source,{
    window:host,document:{referrer:''},URL,location:new URL('http://127.0.0.1:9123'),
    setTimeout:fn=>{applyDefaults=fn;return 1},clearTimeout:()=>{applyDefaults=null},
  })
  const rows=[]
  const section={isConnected:true,querySelector:()=>true,querySelectorAll:()=>rows}
  function click(action){
    const button={
      closest:selector=>selector==='section'?section:action==='fetch'&&selector.includes('_foldActions'),
      matches:selector=>action==='confirm'&&selector.includes('_fetchDialog'),
    }
    capture?.({target:{closest:()=>button}})
  }
  return {rows,section,click,dispose,render:()=>applyDefaults?.()}
}

function model(key,{expanded=false,enabled=false,disabled=false}={}){
  const control={disabled,getAttribute:()=>String(enabled),click:()=>{enabled=!enabled}}
  const toggle={getAttribute:()=>String(expanded),click:()=>{expanded=!expanded}}
  return {
    isConnected:true,dataset:{rowKey:String(key)},state:()=>({expanded,enabled}),
    querySelector(selector){
      if(selector.includes('aria-expanded')||selector.includes('modelSummary'))return toggle
      if(selector.includes('modelReasoningHead')&&expanded)return control
    },
  }
}

test('更新模型列表时只初始化新导入的可用行，保留关闭状态、用户档位和展开状态',async()=>{
  const {rows,click,render,dispose}=setup()
  rows.push(model(0),model(1),model(2,{expanded:true,enabled:true}))
  click('fetch')
  click('confirm')
  rows.shift()
  rows.push(model(3),model(4,{expanded:true}),model(5,{disabled:true}))
  await render()
  assert.deepEqual(rows.map(row=>row.state()),[
    {expanded:false,enabled:false},{expanded:true,enabled:true},
    {expanded:false,enabled:true},{expanded:true,enabled:true},{expanded:false,enabled:false},
  ])
  dispose()
})

test('取消获取、手工添加和停用插件不触发推理开关，离开的编辑器不再写入',async()=>{
  const {rows,section,click,render,dispose}=setup()
  click('fetch')
  click('cancel')
  rows.push(model(0))
  await render()
  assert.equal(rows[0].state().enabled,false)
  click('fetch')
  click('confirm')
  rows.push(model(1))
  section.isConnected=false
  await render()
  assert.equal(rows[1].state().enabled,false)
  section.isConnected=true
  click('fetch')
  click('confirm')
  rows.push(model(2))
  dispose()
  await render()
  assert.equal(rows[2].state().enabled,false)
})
