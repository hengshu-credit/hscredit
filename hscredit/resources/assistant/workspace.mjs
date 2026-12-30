// 在 DSH 自己的 Node 进程内加载，与其余原生服务使用同一份运行时。
import {lstatSync, realpathSync} from 'node:fs'
import {createRequire} from 'node:module'
import {isAbsolute} from 'node:path'
import {pathToFileURL} from 'node:url'
import {resolveWorkspacePath} from './workspace-path.mjs'

const runtime = createRequire(process.argv[1])
const {Service} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/cordis')))
const {WorkspaceRegistry} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-workspace')))
const root = realpathSync.native(process.cwd())

function directory(path) {
  if (typeof path === 'string' && isAbsolute(path)) {
    const canonical = resolveWorkspacePath(root, path)
    if (lstatSync(canonical, {throwIfNoEntry: false})?.isDirectory()) return canonical
  }
  throw Error('工作区必须位于衡枢专用文件夹内')
}

function visible(item) {
  try { return !!directory(item?.path) } catch { return false }
}

// 沿用 DSH 工作区的持久化和会话关联。旧目录保留在原处，不将配置目录注册为文件工作区。
export default class CreditWorkspaces extends WorkspaceRegistry {
  async [Service.init]() {
    await super[Service.init]()
    await this.initializeDefault()
  }

  initializeDefault() {
    return this.create(root, 'default-workspace')
  }

  async create(path, title) {
    return super.create(directory(path), title)
  }

  list() {
    return super.list().filter(visible)
  }

  get(id) {
    const item = super.get(id)
    return visible(item) ? item : undefined
  }

  async resolveByPath(path) {
    return super.resolveByPath(directory(path))
  }
}
