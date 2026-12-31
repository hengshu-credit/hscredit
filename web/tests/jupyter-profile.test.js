import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {useSnippetProfile} from '../src/jupyter.js'

function setup(t){
  t.mock.timers.enable({apis:['setTimeout']})
  const dataset={id:'放款',revision:2,columns:[{name:'放款时间',kind:'date'},{name:'金额',kind:'numeric'}]}
  const profile=useSnippetProfile(()=>dataset)
  t.after(profile.close)
  const hover=name=>profile.hover(dataset.id,dataset.revision,name,{left:720,y:450})
  return {...profile,dataset,hover,tick:ms=>t.mock.timers.tick(ms)}
}

test('掠过字段不计算，只展示最后停留的字段，移入浮窗可继续操作',t=>{
  const {preview,hover,leave,enter,tick}=setup(t)
  hover('放款时间')
  tick(200)
  leave()
  tick(600)
  assert.equal(preview.value,null)
  hover('放款时间')
  tick(270)
  hover('金额')
  tick(299)
  assert.equal(preview.value,null)
  tick(1)
  assert.equal(preview.value.field.name,'金额')
  leave()
  tick(175)
  enter()
  tick(500)
  assert.equal(preview.value.field.kind,'numeric')
  leave()
  tick(250)
  assert.equal(preview.value,null)
})

test('固定时不因选字段或滚动而切换，关闭和清理时取消等待',t=>{
  const {preview,pinned,hover,leave,hide,close,tick}=setup(t)
  hover('金额')
  tick(300)
  pinned.value=true
  leave()
  hover('放款时间')
  hide()
  tick(300)
  assert.equal(preview.value.field.name,'金额')
  close()
  assert.equal(pinned.value,false)
  assert.equal(preview.value,null)
  for(const cancel of [close,hide]){
    hover('金额')
    cancel()
    tick(350)
    assert.equal(preview.value,null)
  }
})

test('等待期间切换数据集或版本，及字段已移除时不展示旧摘要',t=>{
  const {preview,hover,tick,dataset}=setup(t)
  hover('金额')
  dataset.revision++
  tick(350)
  assert.equal(preview.value,null)
  hover('金额')
  dataset.id='子集'
  tick(350)
  assert.equal(preview.value,null)
  hover('已移除')
  tick(350)
  assert.equal(preview.value,null)
})

test('字段选择和两代 CodeMirror 编辑器保留透明底色',()=>{
  const css=readFileSync(new URL('../../hscredit/resources/jupyter/labextensions/hscredit-snippets/static/panel.css',import.meta.url),'utf8')
  assert.match(css,/#hs-snippet-editor,\[data-id=choices\]\)\s*\{background:transparent/)
  assert.match(css,/\.CodeMirror-gutters[^{}]+\.cm-gutters[^{}]+\{\s*background:transparent/)
  assert.doesNotMatch(css,/\[data-id=choices\][^{}]*\{[^}]*background:var\(--hs-panel/)
})
