// 用户终端与模型命令共用的工作区解释器。输入只作为数据交给下列固定操作，不传给系统 Shell。
import {closeSync, constants, copyFileSync, fstatSync, lstatSync, mkdirSync, openSync,
  readFileSync, readdirSync, renameSync, rmdirSync, unlinkSync, writeFileSync} from 'node:fs'
import {relative, sep} from 'node:path'
import {createInterface} from 'node:readline'
import {fileURLToPath} from 'node:url'
import {resolveWorkspacePath} from './workspace-path.mjs'

const script = fileURLToPath(import.meta.url)
const paths = fileURLToPath(new URL('./workspace-path.mjs', import.meta.url))
const help = name => [
  '工作区终端  仅可访问 ' + name + ' 内的目录和普通文件。',
  'pwd  查看路径    ls / dir  列出文件    cd  进入目录    cd ..  返回上级    cd ~  返回根目录',
  'cat / type  读取文本    mkdir  新建目录    touch  新建文件    echo 文本 > 文件  新建文本',
  'cp  复制    mv  移动    rm  删除文件    rmdir  删除空目录    clear  清屏    exit  退出',
  '路径含空格时请加引号。不支持运行程序、脚本或组合命令。',
].join('\n')

export function consoleArgv(root, cwd, writable, command) {
  const directory = resolveWorkspacePath(root, '.', cwd)
  return [
    process.execPath, '--permission', '--allow-fs-read=' + script, '--allow-fs-read=' + paths,
    '--allow-fs-read=' + root, ...(writable ? ['--allow-fs-write=' + root] : []),
    script, root, directory, writable ? 'write' : 'read', ...(command === undefined ? [] : [command]),
  ]
}

function tokens(line) {
  if (line.length > 16384 || /[\x00-\x1f\x7f]/.test(line)) throw Error('请输入单行工作区命令')
  const parts = []
  let value = '', quote = ''
  for (const char of line) {
    if (quote) {
      if (char === quote) quote = ''
      else value += char
    } else if (char === '"' || char === "'") quote = char
    else if (/\s/.test(char)) {
      if (value) parts.push(value)
      value = ''
    } else if (/[;&|$<\x60]/.test(char)) throw Error('工作区不支持脚本或组合命令')
    else value += char
  }
  if (quote) throw Error('文件名的引号未闭合')
  if (value) parts.push(value)
  return parts
}

function textFile(path) {
  const fd = openSync(path, constants.O_RDONLY | (constants.O_NOFOLLOW || 0))
  try {
    const info = fstatSync(fd)
    if (!info.isFile() || info.nlink !== 1 || info.size > 1024 * 1024) throw Error('仅支持读取 1 MiB 以内的普通文本文件')
    const text = readFileSync(fd, 'utf8')
    if (text.includes('\0')) throw Error('请使用文件浏览器预览二进制文件')
    return text.replace(/^\uFEFF/, '').replace(/[\x01-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]/g, '')
  } finally { closeSync(fd) }
}

export function createConsole(root, start, writable, rootName = 'hscredit-ai-workspace') {
  let cwd = resolveWorkspacePath(root, '.', start)
  const display = () => [rootName, relative(root, cwd).split(sep).join('/')].filter(Boolean).join('/')
  function target(value) {
    if (!value) throw Error('请指定工作区内的文件或目录')
    if (value === '~' || value === rootName) return resolveWorkspacePath(root, '.')
    const match = /^([^\\/]+)[\\/](.*)$/.exec(value)
    if (match && (match[1] === '~' || match[1] === rootName)) return resolveWorkspacePath(root, match[2] || '.')
    return resolveWorkspacePath(root, value, cwd)
  }
  function fresh(name) {
    const path = target(name)
    if (lstatSync(path, {throwIfNoEntry:false})) throw Error('目标已存在，请换一个名称')
    return path
  }
  function run(line) {
    const [verb, ...args] = tokens(line)
    if (!verb) return ''
    const op = verb.toLowerCase()
    const check = (min, max = min) => {
      if (args.length < min || args.length > max) throw Error('请核对命令参数，输入 help 查看支持的命令')
    }
    const requireWrite = () => { if (!writable) throw Error('当前会话为只读模式') }
    switch (op) {
      case 'help': case '?': return help(rootName)
      case 'pwd': case 'get-location': check(0); return display()
      case 'cd': case 'set-location': case 'chdir': {
        check(0, 1)
        const path = target(args[0] || '~')
        if (!lstatSync(path).isDirectory()) throw Error('请选择工作区内的目录')
        cwd = path
        return ''
      }
      case 'ls': case 'dir': case 'get-childitem': {
        if (/^(-[lah]+|-force|\/b)$/i.test(args[0])) args.shift()
        check(0, 1)
        const path = target(args[0] || '.')
        const items = []
        for (const name of readdirSync(path)) {
          try {
            const file = resolveWorkspacePath(root, name, path)
            items.push(name + (lstatSync(file).isDirectory() ? '/' : ''))
          } catch { /* 跳过链接和已失效的条目。 */ }
          if (items.length === 2000) { items.push('仅显示前 2000 项'); break }
        }
        return items.join('\n')
      }
      case 'cat': case 'type': case 'get-content': {
        if (op === 'get-content') {
          for (let i = 0; i < args.length;) {
            if (/^-(literal)?path$/i.test(args[i])) args.splice(i, 1)
            else if (/^-encoding$/i.test(args[i]) && /^utf-?8$/i.test(args[i+1])) args.splice(i, 2)
            else i++
          }
        }
        check(1)
        return textFile(target(args[0]))
      }
      case 'echo': case 'write-output': {
        const at = args.indexOf('>')
        if (at < 0) return args.join(' ')
        requireWrite()
        if (at !== args.length - 2) throw Error('请用 echo 文本 > 新文件')
        writeFileSync(fresh(args.at(-1)), args.slice(0, at).join(' ') + '\n', {flag:'wx'})
        return ''
      }
      case 'mkdir': case 'md': case 'touch': case 'new-item': {
        requireWrite()
        const folder = op === 'mkdir' || op === 'md'
        check(1)
        const path = fresh(args[0])
        if (folder) mkdirSync(path)
        else writeFileSync(path, '', {flag:'wx'})
        return ''
      }
      case 'cp': case 'copy': case 'copy-item': case 'mv': case 'move': case 'move-item': {
        requireWrite()
        check(2)
        const source = target(args[0]), dest = fresh(args[1])
        if (!lstatSync(source).isFile()) throw Error('仅可移动或复制普通文件')
        if (['cp','copy','copy-item'].includes(op)) copyFileSync(source, dest, constants.COPYFILE_EXCL)
        else renameSync(source, dest)
        return ''
      }
      case 'rm': case 'del': case 'remove-item': case 'rmdir': {
        requireWrite()
        check(1)
        const file = target(args[0])
        if (file === root || file === cwd) throw Error('不能删除根目录或当前目录')
        if (op === 'rmdir') rmdirSync(file)
        else unlinkSync(file)
        return ''
      }
      default: throw Error('工作区不支持此命令。输入 help 查看可用操作。')
    }
  }
  return {display, run(line) {
    try { return run(line) }
    catch (error) {
      if (!error.code) throw error
      throw Error(error.code === 'ENOENT' ? '工作区内未找到文件或目录' : '工作区操作失败，请检查路径、文件类型和权限')
    }
  }}
}

function start() {
  const [root, cwd, mode, command] = process.argv.slice(2)
  const session = mode === 'notebooks'
    ? createConsole(root, process.cwd(), true, 'notebooks')
    : createConsole(root, cwd, mode === 'write')
  if (command !== undefined) {
    const text = session.run(command)
    if (text) console.log(text)
    return
  }
  const input = createInterface({input:process.stdin, output:process.stdout, terminal:true, historySize:50})
  const prompt = () => { input.setPrompt(session.display() + '> '); input.prompt() }
  if (mode === 'notebooks') process.stdout.write('\x1b]0;笔记本终端\x07')
  console.log(session.run('help'))
  input.on('line', line => {
    if (/^exit$/i.test(line.trim())) return input.close()
    if (/^(clear|cls)$/i.test(line.trim())) console.clear()
    else {
      try {
        const text = session.run(line)
        if (text) console.log(text)
      } catch (error) { console.error(error.message) }
    }
    prompt()
  })
  input.on('SIGINT', () => { input.write(null,{ctrl:true,name:'u'}); console.log('^C'); prompt() })
  prompt()
}

if (import.meta.main) {
  try { start() }
  catch (error) { console.error(error.code ? '无法启动工作区终端' : error.message); process.exitCode = 1 }
}
