// 首次打开代码输入框时加载。编辑器、语言服务和 worker 都随平台分发。
import * as monaco from 'monaco-editor/esm/vs/editor/editor.api.js'
import 'monaco-editor/esm/vs/editor/browser/coreCommands.js'
import 'monaco-editor/esm/vs/editor/contrib/bracketMatching/browser/bracketMatching.js'
import 'monaco-editor/esm/vs/editor/contrib/clipboard/browser/clipboard.js'
import 'monaco-editor/esm/vs/editor/contrib/format/browser/formatActions.js'
import 'monaco-editor/esm/vs/editor/contrib/hover/browser/hoverContribution.js'
import 'monaco-editor/esm/vs/editor/contrib/placeholderText/browser/placeholderText.contribution.js'
import 'monaco-editor/esm/vs/editor/contrib/suggest/browser/suggestController.js'
import 'monaco-editor/esm/vs/editor/contrib/snippet/browser/snippetController2.js'
import 'monaco-editor/esm/vs/language/json/monaco.contribution.js'
import 'monaco-editor/esm/vs/basic-languages/python/python.contribution.js'
import 'monaco-editor/esm/vs/basic-languages/sql/sql.contribution.js'
import 'monaco-editor/esm/vs/basic-languages/shell/shell.contribution.js'
import EditorWorker from 'monaco-editor/esm/vs/editor/editor.worker.js?worker'
import JsonWorker from 'monaco-editor/esm/vs/language/json/json.worker.js?worker'
import {api} from './api.js'
import {codeStyles,getCodeStyle,codeStyleEvent} from './code-editor-style.js'
import {pythonSuggestions} from './python-suggestions.js'
import {expressionSuggestions} from './expression-suggestions.js'

self.MonacoEnvironment = {
  getWorker: (_, language) => language === 'json' ? new JsonWorker() : new EditorWorker(),
}
const schemas = new Map()
function syncSchemas() {
  monaco.languages.json.jsonDefaults.setDiagnosticsOptions({
    validate: true, allowComments: false, trailingCommas: 'error', enableSchemaRequest: false,
    schemas: [...schemas.values()],
  })
}
syncSchemas()

monaco.languages.register({id: 'expression'})
monaco.languages.setMonarchTokensProvider('expression', {
  tokenizer: {
    root: [
      [/"(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?/, 'string'],
      [/`[^`]*`?/, 'identifier'],
      [/\b(?:and|or|not|in|is|True|False|None|nan)\b/, 'keyword'],
      [/[A-Za-z_]\w*(?=\s*\()/, 'function'],
      [/[A-Za-z_\u0080-\uFFFF][\w\u0080-\uFFFF]*/, 'identifier'],
      [/(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/, 'number'],
      [/[+*/%<>=!&|~^-]+/, 'operator'],
    ],
  },
})
monaco.languages.setLanguageConfiguration('expression', {
  brackets: [['(', ')'], ['[', ']']],
  autoClosingPairs: ['()', '[]', '""', "''"].map(([open, close]) => ({open, close})),
})

const contexts = new WeakMap()
monaco.languages.registerCompletionItemProvider(['expression', 'json'], {
  triggerCharacters: ['"', "'", '`', '.', '('],
  provideCompletionItems(model, position) {
    const context = contexts.get(model)
    if (!context) return
    const result = expressionSuggestions(model.getValue(), model.getOffsetAt(position), context)
    if (!result) return
    const range = monaco.Range.fromPositions(model.getPositionAt(result.start), model.getPositionAt(result.end))
    return {suggestions: result.items.map(({snippet, ...item}) => ({
      ...item, range, sortText: (snippet ? '1' : '0') + item.label,
      kind: snippet ? monaco.languages.CompletionItemKind.Function : monaco.languages.CompletionItemKind.Field,
      insertTextRules: snippet ? monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet : undefined,
    }))}
  },
})

export function setEditorSchema(editor, schema) {
  const resource = editor.getModel().uri.toString()
  // 模型目录中的候选数组可能是 Vue 代理，JSON worker 只接收可克隆的 Schema 数据。
  if (schema) schemas.set(resource, {uri: resource + '.schema.json', fileMatch: [resource], schema: JSON.parse(JSON.stringify(schema))})
  else if (!schemas.delete(resource)) return
  syncSchemas()
}

export function setExpressionContext(editor, context) {
  contexts.set(editor.getModel(), context)
}

const pythonContexts=new WeakMap()
const codeFormatters=new WeakMap()
export function setCodeFormatter(editor,formatter){
  const model=editor.getModel()
  if(formatter)codeFormatters.set(model,formatter)
  else codeFormatters.delete(model)
}
for(const language of ['python','sql']){
  monaco.languages.registerDocumentFormattingEditProvider(language,{
    displayName:language==='sql'?'SQL 格式化':'Python 格式化',
    provideDocumentFormattingEdits(model,options,token){
      return codeFormatters.get(model)?.(model,token)||[]
    },
  })
}

const queryKeywords=['SELECT','FROM','WHERE','WITH','AS','DISTINCT','GROUP BY','ORDER BY','HAVING','LIMIT','OFFSET','JOIN','LEFT JOIN','RIGHT JOIN','INNER JOIN','ON','AND','OR','NOT','IN','IS NULL','IS NOT NULL','LIKE','BETWEEN','UNION ALL','CASE','WHEN','THEN','ELSE','END','ASC','DESC','OVER','PARTITION BY']
monaco.languages.registerCompletionItemProvider('sql',{
  provideCompletionItems(model,position){
    const word=model.getWordUntilPosition(position)
    const range=new monaco.Range(position.lineNumber,word.startColumn,position.lineNumber,word.endColumn)
    const prefix=word.word.toUpperCase()
    return {suggestions:queryKeywords.filter(label=>label.startsWith(prefix)).map(label=>({
      label,insertText:label,range,kind:monaco.languages.CompletionItemKind.Keyword,detail:'SQL 关键字',
    }))}
  },
})
let pythonApi
function loadPythonApi(){
  if(!pythonApi)pythonApi=api('/flow/python-api').catch(()=>{pythonApi=null;return {}})
  return pythonApi
}
export function setPythonContext(editor,context){
  if(editor.getModel().getLanguageId()==='python')pythonContexts.set(editor.getModel(),context||{})
}

monaco.languages.registerCompletionItemProvider('python',{
  triggerCharacters:['.', '(', ',', '"', "'"],
  async provideCompletionItems(model,position,trigger,token){
    const catalog=await loadPythonApi()
    if(token.isCancellationRequested||model.isDisposed())return
    const offset=model.getOffsetAt(position),text=model.getValue()
    const result=pythonSuggestions(text,offset,catalog,pythonContexts.get(model))
    if(!result?.items.length)return
    if(trigger.triggerCharacter&&['(', ','].includes(trigger.triggerCharacter)&&!result.items.some(i=>i.detail==='函数参数'))return
    const range=monaco.Range.fromPositions(model.getPositionAt(result.start),model.getPositionAt(result.end))
    return {suggestions:result.items.map((i,index)=>{
      const call=i.kind==='Method'&&text[result.end]!=='('
      return {label:i.label,filterText:i.filterText,kind:monaco.languages.CompletionItemKind[i.kind],range,detail:i.detail,
        documentation:i.doc,sortText:String(index).padStart(5,'0'),
        insertText:call?i.insert+'($0)':i.insert,
        insertTextRules:call?monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet:undefined,
        command:call?{id:'editor.action.triggerSuggest',title:'显示函数参数'}:undefined}
    })}
  }
})

const themeName = 'hscredit'
const editorTheme=()=>codeStyles[getCodeStyle()].theme
function syncTheme() {
  const root = document.documentElement
  const style = getComputedStyle(root)
  const color = name => style.getPropertyValue(name).trim()
  const accent = color('--accent-text'), secondary = color('--chart-secondary')
  const surface = color('--surface'), muted = color('--muted'), text = color('--text')
  monaco.editor.defineTheme(themeName, {
    base: root.dataset.theme === 'dark' ? 'vs-dark' : 'vs',
    inherit: true,
    rules: [
      {token: 'string.key.json', foreground: accent.slice(1), fontStyle: 'bold'},
      {token: 'string.value.json', foreground: secondary.slice(1)},
      {token: 'keyword.json', foreground: accent.slice(1), fontStyle: 'bold'},
      {token: 'delimiter', foreground: muted.slice(1)},
      {token: 'string', foreground: secondary.slice(1)},
      {token: 'keyword', foreground: accent.slice(1), fontStyle: 'bold'},
      {token: 'function', foreground: accent.slice(1)},
      {token: 'number', foreground: color('--success').slice(1)},
      {token: 'operator', foreground: text.slice(1)},
      {token: 'keyword.python', foreground: root.dataset.theme==='dark'?'C4ABFF':'7134A0',fontStyle:'bold'},
      {token: 'string.python', foreground: root.dataset.theme==='dark'?'9DDDB6':'186746'},
      {token: 'number.python', foreground: root.dataset.theme==='dark'?'F5BD87':'934500'},
      {token: 'comment.python', foreground: muted.slice(1),fontStyle:'italic'},
    ],
    colors: {
      'editor.background': surface, 'editor.foreground': text,
      'editorGutter.background': surface, 'editorLineNumber.foreground': muted,
      'editorLineNumber.activeForeground': accent, 'editorCursor.foreground': accent,
      'editor.lineHighlightBackground': color('--soft'), 'editor.selectionBackground': accent + '40',
      'editor.inactiveSelectionBackground': accent + '26', 'editorBracketMatch.border': accent,
      'editorError.foreground': color('--danger'), 'editorWidget.background': surface,
      'editorWidget.foreground': text, 'editorWidget.border': color('--border'),
      'editorSuggestWidget.background': surface, 'editorSuggestWidget.foreground': text,
      'editorSuggestWidget.border': color('--border'), 'editorSuggestWidget.selectedBackground': color('--hover'),
      'editorSuggestWidget.selectedForeground': text, 'editorSuggestWidget.highlightForeground': accent,
      'editorSuggestWidget.focusHighlightForeground': accent,
    },
  })
  monaco.editor.setTheme(editorTheme())
}
syncTheme()
window.addEventListener('hscredit-theme-change', syncTheme)
window.addEventListener(codeStyleEvent, syncTheme)
if (import.meta.hot) import.meta.hot.dispose(() => {
  window.removeEventListener('hscredit-theme-change', syncTheme)
  window.removeEventListener(codeStyleEvent, syncTheme)
})

export function createCodeEditor(element, options) {
  const style=getComputedStyle(element)
  const editor = monaco.editor.create(element, {
    theme: editorTheme(), automaticLayout: true, minimap: {enabled: false},
    lineNumbers: 'on', lineNumbersMinChars: 2, lineDecorationsWidth: 8, folding: false, glyphMargin: false,
    fontFamily:style.getPropertyValue('--code-font').trim(),
    fontSize:parseFloat(style.getPropertyValue('--font-body')), lineHeight:parseFloat(style.getPropertyValue('--code-line-height')),
    padding: {top: 7, bottom: 7}, wordWrap: 'on', scrollBeyondLastLine: false,
    scrollbar: {alwaysConsumeMouseWheel: false, verticalScrollbarSize: 8, horizontalScrollbarSize: 8},
    overviewRulerBorder: false, overviewRulerLanes: 0, stickyScroll: {enabled: false},
    contextmenu: false, tabFocusMode: true,
    quickSuggestions: {other: true, strings: options.language!=='sql', comments: false}, wordBasedSuggestions: 'off',
    ...options,
  })
  editor.getModel().updateOptions({
    tabSize: options.language === 'python' ? 4 : 2, insertSpaces: true,
    bracketColorizationOptions: {enabled: false, independentColorPoolPerBracketType: false},
  })
  if(options.language==='python'){
    loadPythonApi()
    // 已有的空引号内没有新字符可触发补全，点击或方向键移入时也提供候选。
    editor.onDidChangeCursorPosition(({position,reason})=>{
      if(reason!==monaco.editor.CursorChangeReason.Explicit||!pythonContexts.get(editor.getModel())?.entryName)return
      const line=editor.getModel().getLineContent(position.lineNumber),index=position.column-1
      if((line[index]==='"'||line[index]==="'")&&line[index-1]===line[index]&&/\[\s*$/.test(line.slice(0,index-1))){
        editor.trigger('keyboard','editor.action.triggerSuggest',{})
      }
    })
  }
  if (options.language === 'json') {
    editor.onDidType(text => {
      if (['{', '[', ','].includes(text)) editor.trigger('keyboard', 'editor.action.triggerSuggest', {})
    })
  }
  return editor
}
