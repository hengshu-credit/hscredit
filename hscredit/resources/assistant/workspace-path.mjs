// 文件服务、搜索和受限终端共用同一条路径边界，不受当前会话权限等级影响。
import {lstatSync, realpathSync} from 'node:fs'
import {dirname, isAbsolute, join, relative, resolve, sep} from 'node:path'

const windows = process.platform === 'win32'
const reserved = /^(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³]|conin\$|conout\$)(?:\s*\.|$)/i
const invalid = /[<>:"|?*\\\x00-\x1f]|[. ]$/

function deny() {
  throw Error('仅可访问工作区内的普通文件和目录')
}

// 先拆分原始路径，逐层检查后再处理上一级。直接 resolve 会抹掉「链接/..」。
function walk(root, input, cwd, directory) {
  if (typeof input !== 'string' || !input.trim() || input.includes('\0') ||
      /^(?:~(?:[\\/]|$)|[\\/]{2}|[a-z]:(?![\\/]))/i.test(input)) deny()
  const parts = input.split(windows ? /[\\/]/ : '/').filter(part => part && part !== '.')
  let path = cwd
  if (isAbsolute(input)) {
    const base = root.split(sep).filter(Boolean)
    if (base.some((part, i) => windows ? part.toLowerCase() !== parts[i]?.toLowerCase() : part !== parts[i])) deny()
    parts.splice(0, base.length)
    path = root
  }
  let missing = false
  for (const [i, part] of parts.entries()) {
    if (part === '..') {
      if (missing || path === root) deny()
      path = dirname(path)
      continue
    }
    if (invalid.test(part) || reserved.test(part)) deny()
    path = join(path, part)
    if (missing) continue
    const info = lstatSync(path, {throwIfNoEntry: false})
    if (!info) {
      if (directory) deny()
      missing = true
      continue
    }
    if (info.isSymbolicLink() || (!info.isDirectory() &&
        (directory || i !== parts.length - 1 || !info.isFile() || info.nlink !== 1))) deny()
    // 拒绝 Windows 联接点以及任何解析后重定向到其他位置的文件系统入口。
    const physical = realpathSync.native(path)
    if (relative(path, physical)) deny()
    path = physical
  }
  return path
}

// 允许新建文件与尚不存在的子目录，工作区根和调用方的当前目录必须存在。
export function resolveWorkspacePath(root, input, cwd = root) {
  try {
    if (!isAbsolute(root) || !lstatSync(root).isDirectory()) deny()
    const canonical = realpathSync.native(root)
    if (relative(resolve(root), canonical)) deny()
    const base = cwd === root ? canonical : walk(canonical, cwd, canonical, true)
    return walk(canonical, input, base, false)
  } catch {
    // 不向调用者透露区外文件或系统目录是否存在。
    deny()
  }
}
