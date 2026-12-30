// DSH 的 grep、glob 和文件页搜索直接调用 rg，绕开 ctx.fs。
// 先列名字，逐项检查真实路径和链接数，再只把通过检查的普通文件交给内容检索。
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {lstatSync} from 'node:fs'
import {createRequire} from 'node:module'
import {basename, relative, sep} from 'node:path'
import {fileURLToPath} from 'node:url'
import {resolveWorkspacePath} from './workspace-path.mjs'

const flags = new Set(['--hidden', '--no-ignore', '--null', '--path-separator=/', '--sort=modified', '--sort=path'])

export function workspaceSearch(spec, root) {
  const [program, config, mode, ...args] = spec.argv
  if (!/^rg(?:\.exe)?$/i.test(basename(program))) return
  const cwd = resolveWorkspacePath(root, '.', spec.cwd)
  const index = args.indexOf('--')
  if (config !== '--no-config' || !['--files', '--json'].includes(mode) ||
      (index >= 0 && index !== args.length - 2)) throw Error('工作区搜索参数无效')
  const target = resolveWorkspacePath(root, index < 0 ? '.' : args.splice(index)[1], cwd)
  const regex = mode === '--json' ? args.shift() : undefined
  if ((mode === '--json' && !regex?.startsWith('--regexp=')) ||
      args.some(arg => !flags.has(arg) && !arg.startsWith('--glob='))) throw Error('工作区搜索参数无效')
  // 只把经过校验的查询参数交给固定入口，不转发调用方提供的可执行文件或环境变量。
  return {
    argv: [process.execPath, fileURLToPath(import.meta.url), process.argv[1], root, JSON.stringify({target, args, regex})],
    cwd, stdio: spec.stdio, signal: spec.signal, graceMs: spec.graceMs,
  }
}

function regular(root, name, cwd) {
  try {
    const path = resolveWorkspacePath(root, name, cwd)
    if (lstatSync(path).isFile()) return path
  } catch { /* 文件已被替换、移走或链接到其他位置。 */ }
}

async function* filenames(rg, root, target, args) {
  if (lstatSync(target).isFile()) {
    yield target
    return
  }
  // 不让 rg 自行探测父级、全局或链接指向的忽略文件。
  const options = ['--no-config', '--files', '--no-follow', '--no-ignore', '--null', '--path-separator=/']
  if (!args.includes('--no-ignore')) {
    for (const name of ['.gitignore', '.ignore', '.rgignore']) {
      const path = regular(root, name, target)
      if (path) options.push('--ignore-file=' + path)
    }
  }
  const child = spawn(rg, [...options, ...args], {cwd: target, windowsHide: true, stdio: ['ignore', 'pipe', 'inherit']})
  const done = once(child, 'close')
  child.stdout.setEncoding('utf8')
  let tail = ''
  for await (const chunk of child.stdout) {
    const lines = (tail + chunk).split('\0')
    tail = lines.pop()
    for (const name of lines) {
      const file = regular(root, name, target)
      if (file) yield file
    }
  }
  const [code] = await done
  if (code !== 0 && code !== 1) throw Error('工作区文件搜索失败')
}

async function run() {
  const [, , cli, root, payload] = process.argv
  const {target, args, regex} = JSON.parse(payload)
  const cwd = resolveWorkspacePath(root, '.', process.cwd())
  const binary = process.platform === 'win32' ? 'rg.exe' : 'rg'
  const rg = createRequire(cli).resolve('@vscode/ripgrep-' + process.platform + '-' + process.arch + '/bin/' + binary)
  const separator = args.includes('--null') ? '\0' : '\n'
  const batch = []
  let size = 0, found = false
  async function search() {
    const files = batch.splice(0).filter(path => regular(root, path, cwd))
    size = 0
    if (!files.length) return
    const child = spawn(rg, ['--no-config', '--no-follow', '--no-ignore', '--json', regex, '--', ...files],
      {cwd, windowsHide: true, stdio: ['ignore', 'inherit', 'inherit']})
    const [code] = await once(child, 'close')
    if (code === 0) found = true
    else if (code !== 1) throw Error('工作区内容搜索失败')
  }
  for await (const file of filenames(rg, root, resolveWorkspacePath(root, target), args)) {
    if (!regex) {
      const name = relative(cwd, file).split(sep).join('/')
      if (!process.stdout.write(name + separator)) await once(process.stdout, 'drain')
      found = true
      continue
    }
    // Windows 的命令行总长度有上限，按字节拆分完整文件名。
    const bytes = Buffer.byteLength(file) + 3
    if (size + bytes > 16384) await search()
    batch.push(file)
    size += bytes
  }
  if (batch.length) await search()
  process.exitCode = found ? 0 : 1
}

if (import.meta.main) {
  run().catch(() => {
    process.stderr.write('工作区搜索未能完成\n')
    process.exitCode = 2
  })
}
