import assert from 'node:assert/strict'
import test from 'node:test'
import {h} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {parseShareText,ShareInline} from '../src/assistant-share-text.js'

test('段落、带对齐的表格和代码块顺序不变，表格末尾的普通文本继续显示',()=>{
  const source=[
    '结果如下','第二行','','| 变量 | 样本数 | 风险 |','| :--- | ---: | :---: |',
    '| 分数\\|等级 | 970 | **低** |','不完整 | 表格','说明','```python','print("**原文**")','```','结论',
  ].join('\r\n')
  assert.deepEqual(parseShareText(source),[
    {type:'paragraph',text:'结果如下\n第二行'},
    {type:'table',header:['变量','样本数','风险'],rows:[['分数|等级','970','**低**']],align:['left','right','center']},
    {type:'paragraph',text:'不完整 | 表格\n说明'},
    {type:'code',text:'print("**原文**")'},
    {type:'paragraph',text:'结论'},
  ])
})

test('JSON 保持精度，未闭合的代码围栏保留尾部，普通管道符不当表格处理',()=>{
  const text='  {"金额":1.0000,"编号":9007199254740993,"说明":"**保留**"}'
  assert.deepEqual(parseShareText(text),[{type:'code',text}])
  assert.deepEqual(parseShareText('甲 | 乙\n不是 | 分隔符\n~~~\n123\n  x '),[
    {type:'paragraph',text:'甲 | 乙\n不是 | 分隔符'},{type:'code',text:'123\n  x '},
  ])
  assert.deepEqual(parseShareText('  \n'),[])
})

test('只生成 Vue 行内代码和粗体节点，HTML、图片和链接保持可见纯文本',async()=>{
  const text='**金额** `<img src=x>` <script>alert(1)</script> ![图](https://example.org/x) [查看](javascript:alert(2))'
  const html=await renderToString(h(ShareInline,{text}))
  assert.match(html,/<strong>金额<\/strong> <code>&lt;img src=x&gt;<\/code>/)
  assert.match(html,/&lt;script&gt;alert\(1\)&lt;\/script&gt;/)
  assert.ok(html.includes('![图](https://example.org/x) [查看](javascript:alert(2))'))
  assert.doesNotMatch(html,/<(?:img|a|script|iframe|video)\b/i)
})
