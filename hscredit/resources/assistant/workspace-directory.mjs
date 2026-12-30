// 旧会话可保留原始轨迹，但其中的工作目录和远端主机不再决定文件访问范围。
import {realpathSync} from 'node:fs'
import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import {savedDirectory, workspaceDirectory} from './workspace-guard.mjs'

const runtime = createRequire(process.argv[1])
const {WorkingDirectoryService, WorkingDirectoryError} =
  await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-working-directory')))
const root = realpathSync.native(process.cwd())

export default class CreditWorkingDirectory extends WorkingDirectoryService {
  constructor(ctx) {
    super(ctx, {defaultDirectory: root})
  }

  get(session) {
    return savedDirectory(root, super.get(session))
  }

  host() {
    return undefined
  }

  async set(agent, path, signal) {
    signal?.throwIfAborted()
    let target
    try {
      target = workspaceDirectory(root, path, this.get(agent.session))
    } catch {
      throw new WorkingDirectoryError('请选择工作区内已有的目录。', 'WORKING_DIRECTORY_INVALID')
    }
    return super.set(agent, target, signal)
  }
}
