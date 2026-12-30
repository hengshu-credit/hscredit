import assert from 'node:assert/strict'
import {spawnSync} from 'node:child_process'
import {mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {dirname, join} from 'node:path'
import test from 'node:test'
import {apply, savedDirectory} from '../../hscredit/resources/assistant/workspace-guard.mjs'

function host() {
  const handlers = new Map(), instances = new Map()
  let guard
  apply({
    on: (type, handler) => handlers.set(type, handler),
    tools: {guard: handler => { guard = handler }},
    get: name => name === 'mcpManager' ? {instances} : undefined,
    workingDirectory: {get: session => session.cwd},
  })
  return {
    instances,
    guard: (name, args = {}, options = {}) => guard({name, arguments: args, ...options}),
    async dispatch(exec, next = async () => ({kind: 'allow'})) {
      const decision = await handlers.get('tools/pre-execute')(exec, next)
      return decision.kind === 'allow' ? guard(exec) : decision.reason
    },
    config: (id, config, name, rawConfig) =>
      handlers.get('internal/config')({entry: {options: {id, name}}, rawConfig}, () => config),
  }
}

test('所有预设都执行工作区检查，完全权限和子代理不能启用宿主执行工具', () => {
  const {guard} = host()
  for (const name of ['read', 'read_image', 'write', 'edit', 'apply_patch', 'present', 'skill', 'grep', 'glob',
    'bash', 'pwsh', 'web_search', 'web_fetch', 'todo_write', 'ask_user_question', 'job_list']) {
    assert.equal(guard(name), undefined, name)
  }
  for (const name of ['run_code', 'workflow', 'cordis_inspect', 'terminal_open', 'terminal_send',
    'load_workspace_dependencies', 'change_host', 'list_host', 'plugin_install', 'exec_command', '未知工具']) {
    assert.match(guard(name, {sandbox_permissions: 'danger-full-access'}, {parent: {token: {}}}), /工作区/, name)
  }
  assert.match(guard('read', {}, {host: {id: 'test'}}), /工作区/)
  assert.match(guard('read', {}, {parent: {host: {id: 'test'}}}), /工作区/)
  assert.match(guard('skill', {}, {definition: {host: 'explicit'}}), /工作区/)
  assert.match(guard('bash', {workdir: '..'}), /工作区/)
  assert.match(guard('pwsh', {workdir: 'C:\\Windows'}), /工作区/)
  assert.equal(guard('bash', {workdir: '.', sandbox_permissions: 'workspace-write'}), undefined)
  assert.match(guard('pwsh', {}, {agent: {session: {cwd: dirname(process.cwd())}}}), /工作区/)
})

test('只允许当前连接器实际注册的工具，保持数据引用审批与重连卸载边界', async () => {
  const h = host()
  for (const [server, tool] of [['hscredit', 'hscredit_datasets'], ['demo', 'welcome']]) {
    const name = 'mcp__' + server + '__' + tool
    const definition = {name}
    const exec = {name, definition, token: Symbol()}
    const cell = {registers: item => item === definition, current: () => ({state: 'connected'})}
    const record = {entrySnapshot: {transport: 'streamable-http'}, instance: {ready: Promise.resolve(cell)}}
    h.instances.set(server, record)
    assert.equal(await h.dispatch(exec), undefined)
    assert.equal(await h.dispatch(exec, async () => ({kind: 'deny', reason: '本轮未引用'})), '本轮未引用')
    assert.match(await h.dispatch({...exec, token: Symbol(), definition: {name}}), /工作区/)
    record.entrySnapshot.transport = 'stdio'
    assert.match(await h.dispatch({...exec, token: Symbol()}), /工作区/)
    record.entrySnapshot.transport = 'streamable-http'
    assert.match(await h.dispatch({...exec, token: Symbol()}, async () => {
      record.retired = true
      return {kind: 'allow'}
    }), /工作区/)
  }
  assert.match(await h.dispatch({name: 'mcp__unknown__read', token: Symbol()}), /工作区/)
})

test('连接器配置仅接受 HTTP 服务，不能通过 stdio 指定本机程序', () => {
  const {config} = host()
  const blocked = {transport: 'stdio', command: 'missing-test-command'}
  const http = {transport: 'streamable-http', url: 'http://127.0.0.1:1234/mcp'}
  for (const name of ['@deepseek-ai/dsh-mcp-manager/server', '@deepseek-ai/dsh-mcp-client']) {
    assert.throws(() => config('mcp-server-test', blocked, name), /stdio/)
    assert.equal(config('mcp-server-test', http, name), http)
  }
  assert.throws(() => config('mcp-manager', {servers: {test: blocked}}), /stdio/)
  assert.doesNotThrow(() => config('mcp-manager', {servers: {test: http}}))
  const legacy = {servers: {test: blocked, service: http}}
  assert.deepEqual(config('mcp-manager', legacy, undefined, legacy), {servers: {service: http}})
  assert.equal(legacy.servers.test, blocked)
  assert.equal(config('other-plugin', blocked), blocked)
})

test('启动限制仅作用于 DSH 的 MCP 客户端，原生 SDK 的同名导入不变', t => {
  const root = mkdtempSync(join(tmpdir(), 'hscredit-mcp-'))
  t.after(() => rmSync(root, {recursive:true, force:true, maxRetries:3}))
  const client = join(root, 'node_modules', '@deepseek-ai', 'dsh-mcp-client', 'lib')
  const sdk = join(root, 'node_modules', '@modelcontextprotocol', 'client')
  for (const path of [client, sdk]) mkdirSync(path, {recursive:true})
  writeFileSync(join(sdk, 'package.json'), JSON.stringify({exports:{'./stdio':'./stdio.mjs'}}))
  writeFileSync(join(sdk, 'stdio.mjs'), 'export class StdioClientTransport {}')
  writeFileSync(join(client, 'index.mjs'), "export {StdioClientTransport} from '@modelcontextprotocol/client/stdio'")
  writeFileSync(join(root, 'check.mjs'), `
    import assert from 'node:assert/strict'
    import {StdioClientTransport as Native} from '@modelcontextprotocol/client/stdio'
    import {StdioClientTransport as DSH} from './node_modules/@deepseek-ai/dsh-mcp-client/lib/index.mjs'
    assert.doesNotThrow(() => new Native())
    assert.throws(() => new DSH(), /stdio/)
  `)
  const preload = new URL('../../hscredit/resources/assistant/workspace-mcp.mjs', import.meta.url)
  const run = spawnSync(process.execPath, ['--import', preload.href, 'check.mjs'], {
    cwd: root, windowsHide: true, timeout: 10000, encoding: 'utf8',
  })
  assert.ifError(run.error)
  assert.equal(run.status, 0, run.stderr)
})

test('旧会话的异常目录回落到平台工作区，原生 Shell 设置不能切换程序和根目录', t => {
  const root = realpathSync.native(mkdtempSync(join(tmpdir(), 'hscredit-guard-')))
  t.after(() => rmSync(root, {recursive:true, force:true, maxRetries:3}))
  const dir = join(root, '目录')
  mkdirSync(dir)
  writeFileSync(join(root, '普通文件'), '测试')
  assert.equal(savedDirectory(root, dir), dir)
  for (const cwd of [tmpdir(), '..', join(root, '普通文件'), join(root, '已删除'), '', null]) {
    assert.equal(savedDirectory(root, cwd), root)
  }
  const {config} = host()
  for (const id of ['bash-sandbox', 'pwsh-sandbox', 'hscredit-shell', 'hscredit-pwsh']) {
    const valid = {timeoutMs: 12345, maxOutputBytes: 64000}
    assert.equal(config(id, valid), valid)
    assert.throws(() => config(id, {cwd: '..'}), /工作区/)
    assert.throws(() => config(id, {pwshPath: 'other.exe'}), /工作区/)
  }
  assert.doesNotThrow(() => config('other-plugin', {cwd: '..'}))
})
