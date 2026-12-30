// DSH 的权限等级只作用于写入。读、写和预览都必须保留平台工作区边界。
import {realpathSync, watch} from 'node:fs'
import {readdir} from 'node:fs/promises'
import {createRequire} from 'node:module'
import {basename, dirname, isAbsolute} from 'node:path'
import {pathToFileURL} from 'node:url'
import {resolveWorkspacePath} from './workspace-path.mjs'

const runtime = createRequire(process.argv[1])
const {SandboxedFileSystem} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-fs-sandbox')))
const {FsError} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-fs')))
const root = realpathSync.native(process.cwd())

function checked(path, cwd) {
  try { return resolveWorkspacePath(root, path, cwd) } catch {
    // 原生预设会探测祖先目录的 .git，越界路径按不存在处理。
    throw new FsError('工作区内未找到该文件', 'FS_NOT_FOUND')
  }
}

// 调用方可能保存了旧的文件句柄。使用前核对显示路径和真实路径，移动时核对两端。
function current(target) {
  if (!isAbsolute(target.targetKey) || checked(target.targetKey) !== target.targetKey ||
      (target.displayPath !== target.targetKey && checked(target.displayPath) !== target.targetKey)) {
    throw new FsError('工作区文件路径已变化', 'FS_NOT_FOUND')
  }
  return target
}

export default class CreditFiles extends SandboxedFileSystem {
  async resolve(path, options) {
    const absolute = checked(path, options?.cwd)
    return current(await super.resolve(absolute, options))
  }

  processPath(target) { return super.processPath(current(target)) }

  // 禁止 desktopFiles.open 借系统文件关联启动应用。浏览器预览仍使用工作区读取接口。
  processPathFromHostPath() { return undefined }

  async lstat(path, options, signal) {
    let absolute
    try { absolute = checked(path, options?.cwd) } catch { return undefined }
    return super.lstat(absolute, options, signal)
  }

  async stat(target, signal) { return super.stat(current(target), signal) }
  async readText(target, signal) { return super.readText(current(target), signal) }
  async readBytes(target, ...args) { return super.readBytes(current(target), ...args) }
  async readByteRange(target, ...args) { return super.readByteRange(current(target), ...args) }

  async streamText(target, signal) {
    const stream = await super.streamText(current(target), signal)
    return (async function* () {
      current(target)
      yield* stream
    })()
  }

  async listDir(target, signal) {
    // 原生 listDir 会跟随所有子链接查目标元数据。先逐项限制，再交给原生 stat 生成版本。
    const path = this.processPath(target)
    const names = await readdir(path)
    const entries = []
    for (const name of names.sort((a, b) => a.localeCompare(b))) {
      signal?.throwIfAborted()
      try {
        const child = await this.resolve(name, {cwd: path, signal})
        const info = await this.stat(child, signal)
        if (info) entries.push({name, target: child, ...info})
      } catch (error) {
        if (error.code !== 'FS_NOT_FOUND') throw error
      }
    }
    return entries
  }

  async watch(target, changed, signal) {
    // 只订阅这一层，避免递归观察链接指向的目录。
    const directory = (await this.stat(target, signal))?.type === 'directory'
    const path = this.processPath(target)
    signal.throwIfAborted()
    const watcher = watch(directory ? path : dirname(path), {signal}, (_, name) => {
      if (!name || directory || name === basename(path)) changed()
    })
    watcher.on('error', changed)
    return async () => watcher.close()
  }

  async writeText(target, ...args) { return super.writeText(current(target), ...args) }
  async writeBytes(target, ...args) { return super.writeBytes(current(target), ...args) }
  async editText(target, ...args) { return super.editText(current(target), ...args) }
  async patchText(target, ...args) { return super.patchText(current(target), ...args) }
  async deleteFile(target, ...args) { return super.deleteFile(current(target), ...args) }
  async moveFile(source, destination, ...args) {
    return super.moveFile(current(source), current(destination), ...args)
  }
}
