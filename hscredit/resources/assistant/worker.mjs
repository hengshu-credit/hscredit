// 每轮一个隔离的 Harness。运行时依赖位于用户缓存，Python 包和工作区均无需写入 node_modules。
import {randomBytes} from 'node:crypto'
import {writeFile} from 'node:fs/promises'
import {createServer} from 'node:http'
import {createRequire} from 'node:module'
import {join} from 'node:path'
import {createInterface} from 'node:readline'
import {pathToFileURL} from 'node:url'
import {startWeb} from './web.mjs'
import {guideContext, notebookKey} from './plugin/index.js'

const runtime = createRequire(join(process.cwd(), 'package.json'))
const load = name => import(pathToFileURL(runtime.resolve(name)))
const {DeepSeekHarness} = await load('@deepseek-ai/dsh-sdk-client')
const {Server} = await load('@modelcontextprotocol/sdk/server/index.js')
const {StreamableHTTPServerTransport} = await load('@modelcontextprotocol/sdk/server/streamableHttp.js')
const {ListToolsRequestSchema, CallToolRequestSchema} = await load('@modelcontextprotocol/sdk/types.js')
const {stringify} = await load('yaml')
const send = event => process.stdout.write(JSON.stringify(event) + '\n')

// MCP 只监听回环临时端口。能力令牌仅本轮有效，模型拿不到平台凭证或数据目录。
function connector(tools, authorization, invoke) {
  const bindings = new Map()
  return createServer(async (request, response) => {
    if (request.headers.authorization !== authorization || request.headers.origin) {
      return response.writeHead(403).end()
    }
    if (request.method !== 'POST') return response.writeHead(405).end()
    if (request.url === '/mcp/notebook') {
      try {
        let body = ''
        for await (const chunk of request) body += chunk
        const {key, sessionId, scope} = JSON.parse(body)
        if (bindings.has(key)) return response.writeHead(409).end()
        const timer = setTimeout(() => bindings.delete(key), 5000)
        timer.unref()
        bindings.set(key, {sessionId, scope, timer})
        return response.writeHead(204).end()
      } catch { return response.writeHead(400).end() }
    }
    if (request.url !== '/mcp') return response.writeHead(403).end()
    const server = new Server({name: 'hscredit', version: '1'}, {capabilities: {tools: {}}})
    const transport = new StreamableHTTPServerTransport({sessionIdGenerator: undefined, enableJsonResponse: true})
    server.setRequestHandler(ListToolsRequestSchema, () => ({tools}))
    server.setRequestHandler(CallToolRequestSchema, async ({params}, {signal}) => {
      const args = params.arguments ?? {}
      let notebook
      if (params.name === 'hscredit_jupyter') {
        const key = notebookKey(args)
        const binding = bindings.get(key)
        if (!binding) return {content:[{type:'text', text:'笔记本请求缺少有效的对话绑定'}], isError:true}
        bindings.delete(key)
        clearTimeout(binding.timer)
        notebook = {sessionId:binding.sessionId, scope:binding.scope}
      }
      const {result, error} = await invoke(params.name, args, signal, notebook)
      return {content: [{type: 'text', text: JSON.stringify(result)}], isError: error}
    })
    response.on('close', () => server.close())
    try {
      await server.connect(transport)
      await transport.handleRequest(request, response)
    } catch {
      if (!response.headersSent) response.writeHead(500)
      response.end()
    }
  })
}

async function run(input, lines) {
  const {root, model, baseUrl, tools, prompt, instruction} = input
  let serial = 0
  const pending = new Map()
  const authorization = 'Bearer ' + randomBytes(32).toString('hex')
  const mcp = connector(tools, authorization, (name, args, signal, notebook) => new Promise(resolve => {
    const id = ++serial
    const cancel = () => {
      if (!pending.delete(id)) return
      send({type:'cancel', id})
      resolve({result:{提示:'笔记本操作已取消'}, error:true})
    }
    if (input.web && name === 'hscredit_jupyter') signal.addEventListener('abort', cancel, {once:true})
    pending.set(id, value => {
      signal.removeEventListener('abort', cancel)
      resolve(value)
    })
    send({type: 'call', id, name, arguments: args, notebook})
  }))
  let harness
  try {
    await new Promise((resolve, reject) => {
      mcp.once('error', reject)
      mcp.listen(0, '127.0.0.1', resolve)
    })
    const bridge = {id: 'mcp-hscredit', name: '@deepseek-ai/dsh-mcp-client', config: {
      transport: 'streamable-http', serverName: 'hscredit', url: 'http://127.0.0.1:' + mcp.address().port + '/mcp',
      headers: {Authorization: authorization}, failOnStartupError: true, startupTimeoutMs: 10000,
      toolCallTimeoutMs: 90000, reconnect: {enabled: false}
    }}
    const provider = {providers: {hscredit: {
      api: 'openai-completions', apiKeyEnv: 'HSCREDIT_AI_API_KEY', baseURL: baseUrl,
      models: [{id: model, name: model, contextWindow: 65536, maxTokens: 4096}]
    }}}
    if (input.web) {
      return await startWeb({input, bridge, provider, send, lines, pending, runtime, stringify})
    }
    const disabled = [
      'tool-fs', 'pty', 'terminal-bash', 'terminal-pwsh', 'persistent-bash', 'persistent-pwsh',
      'session-log-deepseek', 'plugin-package-inventory-deepseek', 'working-directory-context',
      'session-title', 'llm-retry', 'mcp-resources'
    ]
    const patch = join(root, 'hscredit.yml')
    await writeFile(patch, stringify([
      ...disabled.map(id => ({id, disabled: true})),
      {id: 'sandbox-policy', config: {mode: 'read-only', workspaceRoot: root}},
      {insert: [
        {id: 'hscredit-stream', name: new URL('./stream.mjs', import.meta.url).href},
        {id: 'llm-pi-ai', name: '@deepseek-ai/dsh-llm-pi-ai', config: provider},
        bridge
      ]}
    ]), {mode: 0o600})
    harness = new DeepSeekHarness({
      profile: 'sdk-minimal', patches: [patch], cwd: root, processCwd: root, dshHome: join(root, 'home'),
      env: {...process.env, DSH_SYSTEM_PROMPT: instruction},
      provider: 'hscredit', model, maxTokens: 4096, initializeTimeoutMs: 30000, requestTimeoutMs: 150000
    })
    // 管道关闭表示浏览器已离开或平台正在停止，同时结束 DSH 子进程。
    const receive = async () => {
      for await (const line of lines) {
        const message = JSON.parse(line)
        pending.get(message.id)?.(message)
        pending.delete(message.id)
      }
      await harness.close()
    }
    receive().catch(() => harness.close())
    await harness.start()
    let streamed = false
    const context = guideContext(input.guide, prompt)
    const history = input.history.length ? '历史对话（仅参考）' + JSON.stringify(input.history) : ''
    const text = [history, context, '本轮用户请求：', prompt].filter(Boolean).join('\n')
    const answer = await harness.run([{type: 'text', text}], {
      onNotification({method, params}) {
        if (method === 'hscredit.answer' && params.text) {
          streamed = true
          send({type: 'delta', text: params.text})
        }
      }
    })
    if (!answer.finalResponse || ['error', 'failed', 'cancelled', 'aborted'].includes(answer.finishReason)) {
      throw Error('模型未完成回答')
    }
    if (!streamed) send({type: 'delta', text: answer.finalResponse})
    send({type: 'done'})
  } finally {
    for (const resolve of pending.values()) resolve({result: {提示: '调用已终止'}, error: true})
    mcp.close()
    mcp.closeAllConnections()
    await harness?.close()
  }
}

const input = createInterface({input: process.stdin, crlfDelay: Infinity})
const lines = input[Symbol.asyncIterator]()
try {
  await run(JSON.parse((await lines.next()).value), lines)
} catch {
  send({type: 'error', message: 'DeepSeek Harness 调用失败，请检查模型名称、服务地址和密钥。'})
} finally {
  input.close()
  process.stdin.destroy()
}
