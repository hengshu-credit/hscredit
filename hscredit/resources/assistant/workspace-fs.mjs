// 原生文件预览默认允许绝对路径读取。校验 DSH 解析后的真实目标，阻止链接跳出服务文件夹。
import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import {inWorkspace} from './workspace.mjs'

const runtime = createRequire(process.argv[1])
const {SandboxedFileSystem} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-fs-sandbox')))
const {FsError} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-fs')))

export default class CreditFiles extends SandboxedFileSystem {
  async resolve(path, options) {
    const target = await super.resolve(path, options)
    if (!inWorkspace(this.processPath(target))) {
      throw new FsError('文件必须位于衡枢工作区内', 'FS_SANDBOX_DENIED')
    }
    return target
  }
}
