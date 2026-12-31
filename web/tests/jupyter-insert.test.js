import test from 'node:test'
import assert from 'node:assert/strict'
import {insertSnippet, notebookProblem} from '../../hscredit/resources/jupyter/labextensions/hscredit-snippets/static/notebook.js'

const code = 'from hscredit.web import read_dataset\ndf = read_dataset("放款数据")'

function notebook(version) {
  const cells = [{cell_type:'markdown', source:'# 说明'}, {cell_type:'code', source:'x = 1', outputs:[1]}]
  const events = []
  const model = {
    cells,
    sharedModel:{
      undoManager:{stopCapturing:() => events.push('分隔撤销')},
      insertCell(index, cell) {
        assert.equal(version, 4)
        events.push('插入')
        cells.splice(index, 0, cell)
      },
    },
  }
  if (version === 3) {
    // 3.x 的共享模型同样有 insertCell，但参数类型与 4.x 不兼容。
    model.contentFactory = {createCodeCell:({cell}) => ({json:cell})}
    cells.insert = (index, cell) => {
      events.push('插入')
      cells.splice(index, 0, cell.json)
    }
  }
  const content = {
    model, activeCellIndex:0, activeCell:{node:{scrollIntoView:() => events.push('滚动')}},
    activate:() => events.push('激活'),
    deselectAll:() => events.push('清除多选'),
  }
  if (version === 4) content.scrollToItem = index => {
    events.push('滚动至' + index)
    return Promise.resolve()
  }
  const panel = {content, context:{contentsModel:{writable:true}}}
  return {app:{shell:{currentWidget:panel}}, content, cells, events, panel}
}

for (const version of [3, 4]) {
  test(`Lab ${version} 在当前单元下方新增独立代码单元，不覆盖多选内容或运行代码`, () => {
    const {app, content, cells, events} = notebook(version)
    const before = structuredClone(cells.slice())
    const active = content.activeCellIndex = version === 3 ? 0 : 1
    assert.equal(notebookProblem(app), '')
    assert.equal(insertSnippet(app, code), '')
    assert.equal(content.activeCellIndex, active + 1)
    assert.deepEqual(cells[active + 1], {cell_type:'code', source:code, metadata:{}, outputs:[], execution_count:null})
    assert.deepEqual(cells.filter((_, i) => i !== active + 1), before)
    assert.equal(content.mode, 'command')
    assert.deepEqual(events, ['分隔撤销', '插入', '分隔撤销', '清除多选', '激活', version === 3 ? '滚动' : '滚动至2'])
  })
}

test('切换至非笔记本、只读、加载中或无活动单元时，返回可见原因并拒绝插入', () => {
  const {app, content, panel, events} = notebook(4)
  function unavailable(reason) {
    assert.match(notebookProblem(app), reason)
    assert.throws(() => insertSnippet(app, code), reason)
    assert.deepEqual(events, [])
  }
  content.model.readOnly = true
  unavailable(/只读/)
  content.model.readOnly = false
  panel.context.contentsModel.writable = false
  unavailable(/只读/)
  panel.context.contentsModel.writable = true
  content.remainingCellToRenderCount = 3
  unavailable(/加载/)
  content.remainingCellToRenderCount = 0
  content.activeCellIndex = -1
  unavailable(/选择.*单元/)
  content.activeCellIndex = 0
  content.activeCell = null
  unavailable(/选择.*单元/)
  app.shell.currentWidget = {content:{model:{}}}
  unavailable(/笔记本/)
  app.shell.currentWidget = null
  unavailable(/笔记本/)
})
