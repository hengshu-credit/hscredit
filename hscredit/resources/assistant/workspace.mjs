// 在 DSH 自己的 Node 进程内加载，与其余原生服务使用同一份运行时。
import {realpathSync} from 'node:fs'
import {createRequire} from 'node:module'
import {isAbsolute, relative, sep} from 'node:path'
import {pathToFileURL} from 'node:url'

const runtime = createRequire(process.argv[1])
const {Service} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/cordis')))
const {WorkspaceRegistry} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-workspace')))
const root = realpathSync.native(process.cwd())

export function inWorkspace(path) {
  if (!path || !isAbsolute(path)) return false
  const suffix = relative(root, path)
  return suffix !== '..' && !suffix.startsWith('..' + sep) && !isAbsolute(suffix)
}

function directory(path) {
  if (isAbsolute(path)) {
    const canonical = realpathSync.native(path)
    if (inWorkspace(canonical)) return canonical
  }
  throw Error('工作区必须位于衡枢专用文件夹内')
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
    return super.list().filter(item => inWorkspace(item.path))
  }

  get(id) {
    const item = super.get(id)
    return inWorkspace(item?.path) ? item : undefined
  }

  async resolveByPath(path) {
    return super.resolveByPath(directory(path))
  }
}
