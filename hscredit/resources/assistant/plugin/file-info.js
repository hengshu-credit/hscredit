// DSH 原生 stat 只有普通文件的版本和大小。批量补齐当前工作区的时间与目录属性。
import {realpathSync} from 'node:fs'
import {lstat, realpath} from 'node:fs/promises'
import {isAbsolute, join, relative, sep} from 'node:path'

const headers = {'cache-control': 'no-store'}
const windows = process.platform === 'win32'

async function describe(root, path, signal) {
  if (typeof path !== 'string' || path.length > 32767 || !isAbsolute(path) || path.includes('\0')) return
  // Windows 的单个前导斜杠依赖当前盘符，不能用作工作区的绝对路径。
  if (windows && /^[\\/](?![\\/])/.test(path)) return
  if (path.split(windows ? /[\\/]/ : '/').includes('..')) return
  const suffix = relative(root, path)
  if (!suffix || suffix === '..' || suffix.startsWith('..' + sep) || isAbsolute(suffix)) return
  let target = root, info
  try {
    // 逐级检查父目录，不能先对包含链接的完整路径执行 stat。
    for (const part of suffix.split(sep)) {
      if (windows && (/[<>:"|?*\x00-\x1f]|[. ]$/.test(part) || /^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)/i.test(part))) return
      signal.throwIfAborted()
      target = join(target, part)
      info = await lstat(target)
      if (info.isSymbolicLink()) return
    }
    const folder = info.isDirectory()
    if (!folder && !(info.isFile() && info.nlink === 1)) return
    if (relative(target, await realpath(target)) !== '') return
    return {path, folder, size: folder ? null : info.size,
      created: info.birthtimeMs > 0 ? info.birthtime.toISOString() : null,
      modified: Number.isFinite(info.mtimeMs) ? info.mtime.toISOString() : null}
  } catch {
    // 列表加载后文件可能被移动或删除。单个失效项不影响其余文件。
    signal.throwIfAborted()
  }
}

export function fileInfoHandler() {
  const root = realpathSync.native(process.cwd())
  return async request => {
    const {signal} = request
    signal.throwIfAborted()
    const body = await request.json().catch(() => null)
    signal.throwIfAborted()
    if (!Array.isArray(body?.paths) || body.paths.length > 128) {
      return new Response('文件路径须为数组，每次最多 128 项', {status: 400, headers})
    }
    const items = []
    for (let i = 0; i < body.paths.length; i += 8) {
      const batch = body.paths.slice(i, i + 8)
      const rows = await Promise.all(batch.map(path => describe(root, path, signal)))
      signal.throwIfAborted()
      items.push(...rows.filter(Boolean))
    }
    return Response.json({items}, {headers})
  }
}
